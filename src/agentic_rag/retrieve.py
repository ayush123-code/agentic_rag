"""Search the Chroma job-hunt index and map hits to evidence."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from agentic_rag.ingest import open_store
from agentic_rag.state import EvidenceItem

DEFAULT_TOP_K = 4


def chroma_filter(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert worker filters into a Chroma where clause."""
    clauses: list[dict[str, Any]] = []
    for key, value in (filters or {}).items():
        if value is None or value == "":
            continue
        if isinstance(value, list):
            cleaned = [item for item in value if item]
            if cleaned:
                clauses.append({key: {"$in": cleaned}})
            continue
        clauses.append({key: value})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def hit_to_evidence(
    document: Document,
    score: float,
    worker_id: str,
    fetched_at: str,
) -> EvidenceItem:
    """Map one Chroma hit onto the graph evidence shape."""
    metadata = document.metadata or {}
    evidence_id = str(
        metadata.get("evidence_id") or metadata.get("chunk_id") or document.id or ""
    )
    return {
        "evidence_id": evidence_id,
        "worker_id": worker_id,
        "source": "vector_index",
        "snippet": document.page_content,
        "title": metadata.get("title"),
        "uri": metadata.get("uri"),
        "source_updated_at": metadata.get("source_updated_at"),
        "fetched_at": fetched_at,
        "score": score,
    }


def search_index(
    query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    filters: dict[str, Any] | None = None,
    embeddings: Embeddings | None = None,
    persist_directory: str | None = None,
    collection: str | None = None,
) -> list[tuple[Document, float]]:
    """Embed the query and return the nearest Chroma chunks."""
    store = open_store(
        embeddings=embeddings,
        persist_directory=persist_directory,
        collection=collection,
    )
    k = top_k if top_k and top_k > 0 else DEFAULT_TOP_K
    return store.similarity_search_with_score(
        query,
        k=k,
        filter=chroma_filter(filters),
    )


def retrieve_vector_index(
    *,
    worker_id: str,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: dict[str, Any] | None = None,
    embeddings: Embeddings | None = None,
    persist_directory: str | None = None,
    collection: str | None = None,
) -> tuple[list[EvidenceItem], str]:
    """Search the index and return evidence plus ok/empty status."""
    fetched_at = datetime.now(UTC).isoformat()
    hits = search_index(
        query,
        top_k=top_k,
        filters=filters,
        embeddings=embeddings,
        persist_directory=persist_directory,
        collection=collection,
    )
    evidence = [
        hit_to_evidence(document, score, worker_id, fetched_at) for document, score in hits
    ]
    return evidence, "ok" if evidence else "empty"
