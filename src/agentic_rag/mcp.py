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
PREFERRED_TOOLS = {
    "gmail": (
        "search_threads",
        "search_mail",
        "search_emails",
        "gmail_search",
        "list_messages",
        "search",
        "list",
    ),
    "calendar": (
        "search_events",
        "list_events",
        "calendar_search",
        "search",
        "list",
    ),
}
SEARCH_HINTS = ("search", "list", "query", "find", "get")
QUERY_KEYS = ("query", "q", "search", "text", "keyword", "keywords")
LIMIT_KEYS = ("top_k", "limit", "max_results", "maxResults", "page_size", "pageSize")
SNIPPET_LIMIT = 1200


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


def choose_tool(tools: list[BaseTool], source: str) -> BaseTool:
    """Pick the search or list tool for this live source."""
    if not tools:
        raise ValueError(f"{source} MCP server exposed no tools")
    by_name = {tool.name: tool for tool in tools}
    for name in PREFERRED_TOOLS.get(source, ()):
        if name in by_name:
            return by_name[name]
    for tool in tools:
        lowered = tool.name.lower()
        if any(hint in lowered for hint in SEARCH_HINTS):
            return tool
    return tools[0]


def build_tool_args(
    tool: BaseTool,
    *,
    query: str,
    filters: dict[str, Any] | None,
    top_k: int,
) -> dict[str, Any]:
    """Map the worker query, filters, and top_k onto the tool schema."""
    properties = tool_properties(tool)
    args: dict[str, Any] = {}
    for key in QUERY_KEYS:
        if key in properties:
            args[key] = query
            break
    if "filters" in properties:
        args["filters"] = filters or {}
    else:
        for key, value in (filters or {}).items():
            if value is not None and key in properties:
                args[key] = value
    for key in LIMIT_KEYS:
        if key in properties:
            args[key] = top_k
            break
    if not args:
        args["query"] = query
    return args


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
        for key in ("messages", "threads", "events", "items", "results", "documents", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        return [payload]
    return [payload]


def _record_field(record: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = record.get(key)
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
        if not snippet:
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


async def fetch_mcp_async(
    source: str,
    *,
    worker_id: str,
    query: str,
    filters: dict[str, Any] | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    """Connect to one MCP source, call its search tool, and map evidence."""
    fetched_at = datetime.now(UTC).isoformat()
    client = mcp_client(source)
    async with client.session(source) as session:
        tools = await load_mcp_tools(session, server_name=source)
        tool = choose_tool(tools, source)
        args = build_tool_args(tool, query=query, filters=filters, top_k=top_k)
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
    query: str,
    filters: dict[str, Any] | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    """Synchronously fetch live MCP evidence for retrieval_node."""
    return asyncio.run(
        fetch_mcp_async(
            source,
            worker_id=worker_id,
            query=query,
            filters=filters,
            top_k=top_k,
        )
    )
