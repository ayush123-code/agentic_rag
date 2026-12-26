"""Fetch live job-hunt evidence from Gmail and Calendar MCP servers."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime
from typing import Any

from dotenv import load_dotenv
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from agentic_rag.state import EvidenceItem

load_dotenv()

MCP_SOURCES = ("gmail", "calendar")
MCP_URL_ENV = {
    "gmail": "GMAIL_MCP_URL",
    "calendar": "CALENDAR_MCP_URL",
}
SNIPPET_LIMIT = 1200
RECORD_KEYS = ("id", "snippet", "subject", "summary", "title", "messages", "description")
READ_TOOLS = {
    "gmail": ("search_threads", "get_thread", "get_message"),
    "calendar": ("list_events", "search_events", "get_event", "list_calendars"),
}


def mcp_url(source: str) -> str:
    """Return the configured MCP URL for one live source."""
    env_name = MCP_URL_ENV.get(source)
    if not env_name:
        raise ValueError(f"{source} is not an MCP source")
    url = (os.getenv(env_name) or "").strip()
    if not url:
        raise ValueError(f"{env_name} is not set")
    return url


def connection_config(source: str) -> dict[str, Any]:
    """Build a streamable HTTP MCP connection for one source."""
    url = mcp_url(source)
    config: dict[str, Any] = {"transport": "http", "url": url}
    if "googleapis.com" in url:
        from agentic_rag.google_oauth import get_access_token

        config["headers"] = {"Authorization": f"Bearer {get_access_token()}"}
    return config


def mcp_client(source: str) -> MultiServerMCPClient:
    """Create an MCP client for the worker's chosen source only."""
    return MultiServerMCPClient({source: connection_config(source)})


def tool_properties(tool: BaseTool) -> dict[str, Any]:
    """Return the MCP tool argument properties."""
    schema = tool.args_schema
    if isinstance(schema, dict):
        properties = schema.get("properties") or {}
        if isinstance(properties, dict):
            return properties
    args = getattr(tool, "args", None)
    return args if isinstance(args, dict) else {}


def tool_schema_summary(tool: BaseTool) -> dict[str, Any]:
    """Return a compact schema summary for the query planner."""
    properties = tool_properties(tool)
    return {
        "name": tool.name,
        "description": (tool.description or "").strip(),
        "arguments": {
            key: (value.get("type") if isinstance(value, dict) else "unknown")
            for key, value in properties.items()
        },
    }


def read_tools(tools: list[BaseTool], source: str) -> list[BaseTool]:
    """Keep the read/search tools the query planner is allowed to call."""
    allowed = set(READ_TOOLS.get(source, ()))
    selected = [tool for tool in tools if tool.name in allowed]
    return selected or tools


def sanitize_tool_args(tool: BaseTool, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only arguments that exist on the chosen MCP tool schema."""
    properties = tool_properties(tool)
    cleaned: dict[str, Any] = {}
    for key, value in (arguments or {}).items():
        if value is None:
            continue
        if not properties or key in properties:
            cleaned[key] = value
    return cleaned


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict | list):
        return json.dumps(value, default=str)
    return str(value)


def _content_blocks_to_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts: list[str] = []
        for item in result:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            else:
                parts.append(_as_text(item))
        return "\n".join(part for part in parts if part)
    if isinstance(result, dict) and "content" in result:
        return _content_blocks_to_text(result["content"])
    return _as_text(result)


def _parse_payload(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        return []
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return stripped


def _records_from_payload(payload: Any) -> list[Any]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        if not payload:
            return []
        for key in ("messages", "threads", "events", "items", "results", "documents", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        if any(key in payload for key in RECORD_KEYS):
            return [payload]
        return []
    return [payload]


def _record_field(record: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = record.get(key)
        if isinstance(value, dict):
            nested = value.get("dateTime") or value.get("date")
            if nested:
                return str(nested)
            continue
        if value:
            return str(value)
    return None


def evidence_from_result(
    result: Any,
    *,
    worker_id: str,
    source: str,
    fetched_at: str,
    top_k: int,
) -> list[EvidenceItem]:
    """Turn an MCP tool result into evidence rows."""
    payload = _parse_payload(_content_blocks_to_text(result))
    records = _records_from_payload(payload)[: max(top_k, 1)]
    evidence: list[EvidenceItem] = []
    for index, record in enumerate(records):
        if isinstance(record, dict):
            nested = record.get("messages")
            first_message = {}
            if isinstance(nested, list) and nested and isinstance(nested[0], dict):
                first_message = nested[0]
            snippet = (
                _record_field(
                    record, "snippet", "body", "text", "description", "summary", "content"
                )
                or _record_field(first_message, "snippet", "plaintextBody", "subject")
                or _as_text(record)
            )
            recipients = record.get("toRecipients") or first_message.get("toRecipients")
            if isinstance(recipients, list) and recipients:
                snippet = f"To: {', '.join(str(item) for item in recipients)}. {snippet}"
            evidence_id = _record_field(record, "id", "message_id", "event_id", "uid") or (
                f"{source}-{index + 1}"
            )
            title = _record_field(record, "title", "subject", "summary", "name") or _record_field(
                first_message, "subject", "title"
            )
            uri = _record_field(record, "uri", "url", "htmlLink", "link", "viewUrl") or _record_field(
                first_message, "viewUrl", "uri", "url"
            )
            updated = _record_field(
                record, "source_updated_at", "updated_at", "date", "start", "updated"
            ) or _record_field(first_message, "date", "updated")
        else:
            snippet = _as_text(record)
            evidence_id = f"{source}-{index + 1}"
            title = None
            uri = None
            updated = None
        snippet = snippet.strip()
        if not snippet or snippet in {"{}", "[]"}:
            continue
        evidence.append(
            {
                "evidence_id": f"{source}:{evidence_id}",
                "worker_id": worker_id,
                "source": source,
                "snippet": snippet[:SNIPPET_LIMIT],
                "title": title,
                "uri": uri,
                "source_updated_at": updated,
                "fetched_at": fetched_at,
            }
        )
    return evidence


async def list_mcp_tools_async(source: str) -> list[dict[str, Any]]:
    """Connect to one MCP source and return read-tool schema summaries."""
    client = mcp_client(source)
    async with client.session(source) as session:
        tools = read_tools(await load_mcp_tools(session, server_name=source), source)
        return [tool_schema_summary(tool) for tool in tools]


def list_mcp_tools(source: str) -> list[dict[str, Any]]:
    """Synchronously list read-tool schemas for the query planner."""
    return asyncio.run(list_mcp_tools_async(source))


async def fetch_mcp_async(
    source: str,
    *,
    worker_id: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    """Connect to one MCP source, call the planned tool, and map evidence."""
    fetched_at = datetime.now(UTC).isoformat()
    client = mcp_client(source)
    async with client.session(source) as session:
        tools = await load_mcp_tools(session, server_name=source)
        by_name = {tool.name: tool for tool in tools}
        tool = by_name.get(tool_name)
        if tool is None:
            raise ValueError(f"{source} MCP server has no tool named {tool_name}")
        args = sanitize_tool_args(tool, arguments)
        raw = await tool.ainvoke(args)
        evidence = evidence_from_result(
            raw,
            worker_id=worker_id,
            source=source,
            fetched_at=fetched_at,
            top_k=top_k,
        )
        return {
            "source": source,
            "url": mcp_url(source),
            "tool_name": tool.name,
            "tools": [item.name for item in tools],
            "args": args,
            "evidence": evidence,
            "status": "ok" if evidence else "empty",
            "fetched_at": fetched_at,
        }


def fetch_mcp(
    source: str,
    *,
    worker_id: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    """Synchronously fetch live MCP evidence for retrieval_node."""
    return asyncio.run(
        fetch_mcp_async(
            source,
            worker_id=worker_id,
            tool_name=tool_name,
            arguments=arguments,
            top_k=top_k,
        )
    )
