"""Tests for MCP connection helpers and result mapping."""

from types import SimpleNamespace

from agentic_rag.mcp import (
    connection_config,
    evidence_from_result,
    mcp_url,
    sanitize_tool_args,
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


def test_connection_config_adds_google_bearer_header(monkeypatch):
    monkeypatch.setenv("GMAIL_MCP_URL", "https://gmailmcp.googleapis.com/mcp/v1")
    monkeypatch.setattr("agentic_rag.google_oauth.get_access_token", lambda: "token-123")
    assert connection_config("gmail") == {
        "transport": "http",
        "url": "https://gmailmcp.googleapis.com/mcp/v1",
        "headers": {"Authorization": "Bearer token-123"},
    }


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


def test_evidence_from_result_maps_gmail_threads():
    raw = [
        {
            "type": "text",
            "text": (
                '{"threads":[{"id":"t1","viewUrl":"https://mail.google.com/t1",'
                '"messages":[{"id":"m1","subject":"Interview","snippet":"Can you talk Tuesday?",'
                '"date":"2026-12-20T10:00:00Z"}]}]}'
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
    assert evidence[0]["evidence_id"] == "gmail:t1"
    assert evidence[0]["title"] == "Interview"
    assert "Tuesday" in evidence[0]["snippet"]
    assert evidence[0]["uri"] == "https://mail.google.com/t1"
    assert evidence[0]["source_updated_at"] == "2026-12-20T10:00:00Z"


def test_evidence_from_result_empty_object_is_empty():
    raw = [{"type": "text", "text": "{}"}]
    evidence = evidence_from_result(
        raw,
        worker_id="q1",
        source="gmail",
        fetched_at="2026-12-25T00:00:00+00:00",
        top_k=4,
    )
    assert evidence == []


def test_evidence_from_result_empty_threads_is_empty():
    raw = [{"type": "text", "text": '{"threads":[]}'}]
    evidence = evidence_from_result(
        raw,
        worker_id="q1",
        source="gmail",
        fetched_at="2026-12-25T00:00:00+00:00",
        top_k=4,
    )
    assert evidence == []


def test_sanitize_tool_args_keeps_schema_fields_only():
    tool = SimpleNamespace(
        args_schema={
            "properties": {
                "startTime": {"type": "string"},
                "endTime": {"type": "string"},
                "pageSize": {"type": "integer"},
            }
        },
        args={},
    )
    args = sanitize_tool_args(
        tool,
        {
            "startTime": "2026-12-27T00:00:00",
            "endTime": "2026-12-28T00:00:00",
            "pageSize": 10,
            "query": "tomorrow events",
            "unused": None,
        },
    )
    assert args == {
        "startTime": "2026-12-27T00:00:00",
        "endTime": "2026-12-28T00:00:00",
        "pageSize": 10,
    }
