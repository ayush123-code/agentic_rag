"""Tests for Chroma retrieval and the vector_index worker path."""

from pathlib import Path

from langchain_core.embeddings import DeterministicFakeEmbedding

from agentic_rag.ingest import ingest_corpus
from agentic_rag.nodes import draft_llm, retrieval_node
from agentic_rag.retrieve import chroma_filter, retrieve_vector_index

DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "docs"


def test_chroma_filter_builds_and_clause():
    where = chroma_filter(
        {
            "doc_type": "skills",
            "candidate_id": "candidate-alex-chen",
            "unused": None,
        }
    )
    assert where == {
        "$and": [
            {"doc_type": "skills"},
            {"candidate_id": "candidate-alex-chen"},
        ]
    }


def test_retrieve_vector_index_returns_filtered_evidence(tmp_path):
    persist = tmp_path / "chroma"
    embeddings = DeterministicFakeEmbedding(size=32)
    ingest_corpus(
        directory=DOCS_DIR,
        persist_directory=persist,
        collection="test_retrieve",
        embeddings=embeddings,
    )

    evidence, status = retrieve_vector_index(
        worker_id="q1",
        query="What are Alex Chen's backend skills?",
        top_k=3,
        filters={"doc_type": "skills"},
        embeddings=embeddings,
        persist_directory=str(persist),
        collection="test_retrieve",
    )

    assert status == "ok"
    assert evidence
    assert all(item["worker_id"] == "q1" for item in evidence)
    assert all(item["source"] == "vector_index" for item in evidence)
    assert all(item["evidence_id"].startswith("skills:") for item in evidence)
    assert all(item["snippet"] for item in evidence)
    assert all(item["score"] is not None for item in evidence)


def test_retrieve_vector_index_empty_when_filter_misses(tmp_path):
    persist = tmp_path / "chroma"
    embeddings = DeterministicFakeEmbedding(size=32)
    ingest_corpus(
        directory=DOCS_DIR,
        persist_directory=persist,
        collection="test_retrieve_empty",
        embeddings=embeddings,
    )

    evidence, status = retrieve_vector_index(
        worker_id="q1",
        query="salary floor",
        filters={"doc_type": "does-not-exist"},
        embeddings=embeddings,
        persist_directory=str(persist),
        collection="test_retrieve_empty",
    )

    assert evidence == []
    assert status == "empty"


def test_retrieval_node_searches_vector_index(monkeypatch):
    def fake_retrieve(**kwargs):
        assert kwargs["query"] == "Alex Chen skills"
        assert kwargs["filters"] == {"doc_type": "skills"}
        return (
            [
                {
                    "evidence_id": "skills:0:abc",
                    "worker_id": kwargs["worker_id"],
                    "source": "vector_index",
                    "snippet": "Python and FastAPI",
                    "title": "Skills inventory — Alex Chen",
                    "uri": "data/docs/skills.md",
                    "source_updated_at": "2026-11-01",
                    "fetched_at": "2026-12-25T00:00:00+00:00",
                    "score": 0.12,
                }
            ],
            "ok",
        )

    monkeypatch.setattr("agentic_rag.nodes.retrieve_vector_index", fake_retrieve)
    result = retrieval_node(
        {
            "worker_id": "q1",
            "sub_question": "What skills does Alex have?",
            "source_decision": {
                "worker_id": "q1",
                "source": "vector_index",
                "query": "Alex Chen skills",
                "filters": {"doc_type": "skills"},
                "top_k": 3,
            },
        }
    )

    assert result["status"] == "ok"
    assert result["evidence"][0]["evidence_id"] == "skills:0:abc"
    assert result["tool_call"]["name"] == "vector_index"
    assert result["tool_call"]["worked"] is True


def test_retrieval_node_fetches_gmail_evidence(monkeypatch):
    def fake_fetch(source: str, **kwargs):
        assert source == "gmail"
        assert kwargs["tool_name"] == "search_threads"
        assert kwargs["arguments"] == {"query": "from:acme", "pageSize": 3}
        return {
            "source": "gmail",
            "url": "http://localhost:8000/mcp",
            "tool_name": "search_threads",
            "tools": ["search_threads"],
            "args": {"query": "from:acme", "pageSize": 3},
            "evidence": [
                {
                    "evidence_id": "gmail:m1",
                    "worker_id": kwargs["worker_id"],
                    "source": "gmail",
                    "snippet": "Acme recruiter replied.",
                    "fetched_at": "2026-12-25T00:00:00+00:00",
                }
            ],
            "status": "ok",
            "fetched_at": "2026-12-25T00:00:00+00:00",
        }

    monkeypatch.setattr("agentic_rag.nodes.fetch_mcp", fake_fetch)
    result = retrieval_node(
        {
            "worker_id": "q1",
            "sub_question": "Did Acme reply?",
            "source_decision": {
                "worker_id": "q1",
                "source": "gmail",
                "query": "Acme reply",
                "filters": {},
                "top_k": 3,
            },
            "query_plan": {
                "tool_name": "search_threads",
                "arguments": {"query": "from:acme", "pageSize": 3},
            },
        }
    )
    assert result["status"] == "ok"
    assert result["evidence"][0]["evidence_id"] == "gmail:m1"
    assert result["tool_call"]["name"] == "search_threads"
    assert result["tool_call"]["worked"] is True


def test_retrieval_node_marks_missing_mcp_url(monkeypatch):
    monkeypatch.delenv("GMAIL_MCP_URL", raising=False)
    result = retrieval_node(
        {
            "worker_id": "q1",
            "sub_question": "Did Acme reply?",
            "source_decision": {
                "worker_id": "q1",
                "source": "gmail",
                "query": "Acme reply",
                "filters": {},
                "top_k": 3,
            },
            "query_plan": {
                "tool_name": "search_threads",
                "arguments": {"query": "from:acme", "pageSize": 3},
            },
        }
    )
    assert result["status"] == "error"
    assert result["tool_call"]["worked"] is False
    assert "GMAIL_MCP_URL" in result["tool_call"]["error"]


def test_retrieval_node_marks_vector_errors(monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("chroma unavailable")

    monkeypatch.setattr("agentic_rag.nodes.retrieve_vector_index", boom)
    result = retrieval_node(
        {
            "worker_id": "q1",
            "sub_question": "skills?",
            "source_decision": {
                "worker_id": "q1",
                "source": "vector_index",
                "query": "skills",
                "filters": {},
                "top_k": 3,
            },
        }
    )
    assert result["status"] == "error"
    assert result["evidence"] == []
    assert result["tool_call"]["worked"] is False
    assert "chroma unavailable" in result["tool_call"]["error"]


def test_draft_llm_keeps_retrieval_status(monkeypatch):
    monkeypatch.setattr(
        "agentic_rag.nodes.draft_model",
        lambda prompt: {
            "worker_id": "",
            "sub_question": "",
            "answer": "no hits",
            "claims": [],
            "insufficient_evidence": True,
        },
    )
    result = draft_llm(
        {
            "worker_id": "q1",
            "sub_question": "skills?",
            "status": "empty",
            "evidence": [],
            "source_decision": {
                "worker_id": "q1",
                "source": "vector_index",
                "query": "skills",
                "filters": {},
                "top_k": 3,
            },
            "tool_call": {"name": "vector_index", "args": {}, "worked": True},
        }
    )
    assert result["status"] == "empty"
    assert result["worker_results"]["q1"]["status"] == "empty"
