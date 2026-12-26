"""Tests for MCP connection helpers and result mapping."""

from types import SimpleNamespace

from agentic_rag.mcp import (
    build_tool_args,
    choose_tool,
    connection_config,
    evidence_from_result,
    mcp_url,
)


def test_mcp_url_requires_env(monkeypatch):
    monkeypatch.delenv("GMAIL_MCP_URL", raising=False)
    try:
        mcp_url("gmail")
    except ValueError as exc:
        assert "GMAIL_MCP_URL" in str(exc)
    else:
        raise AssertionError("expected missing GMAIL_MCP_URL to fail")


def test_connection_config_uses_http_transport(monkeypatch):
    monkeypatch.setenv("CALENDAR_MCP_URL", "http://localhost:8001/mcp")
    assert connection_config("calendar") == {
        "transport": "http",
        "url": "http://localhost:8001/mcp",
    }


def test_choose_tool_prefers_gmail_search():
    tools = [
        SimpleNamespace(name="send_mail"),
        SimpleNamespace(name="search_mail"),
    ]
    assert choose_tool(tools, "gmail").name == "search_mail"


def test_build_tool_args_maps_query_filters_and_limit():
    tool = SimpleNamespace(
        args_schema={
            "properties": {
                "query": {"type": "string"},
                "from": {"type": "string"},
                "limit": {"type": "integer"},
            }
        },
        args={},
    )
    args = build_tool_args(
        tool,
        query="Acme recruiter",
        filters={"from": "jobs@acme.com"},
        top_k=3,
    )
    assert args == {"query": "Acme recruiter", "from": "jobs@acme.com", "limit": 3}


def test_evidence_from_result_maps_messages():
    raw = [
        {
            "type": "text",
            "text": (
                '{"messages":[{"id":"m1","subject":"Interview",'
                '"snippet":"Can you talk Tuesday?","date":"2026-12-20"}]}'
            ),
        }
    ]
    evidence = evidence_from_result(
        raw,
        worker_id="q1",
        source="gmail",
        fetched_at="2026-12-25T00:00:00+00:00",
        top_k=4,
    )
    assert evidence[0]["evidence_id"] == "gmail:m1"
    assert evidence[0]["title"] == "Interview"
    assert "Tuesday" in evidence[0]["snippet"]
    assert evidence[0]["source"] == "gmail"
