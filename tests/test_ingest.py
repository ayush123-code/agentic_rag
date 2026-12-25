"""Tests for markdown ingest into Chroma."""

from pathlib import Path

from langchain_core.embeddings import DeterministicFakeEmbedding

from agentic_rag.ingest import (
    chunk_id,
    documents_for_file,
    ingest_corpus,
    load_corpus,
    normalize_metadata,
    open_store,
    parse_markdown,
    split_markdown,
)

DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "docs"


def test_parse_markdown_reads_front_matter():
    metadata, body = parse_markdown(DOCS_DIR / "skills.md")
    assert metadata["doc_id"] == "skills"
    assert metadata["candidate_id"] == "candidate-alex-chen"
    assert metadata["doc_type"] == "skills"
    assert body.lstrip().startswith("# Skills")


def test_load_corpus_skips_readme():
    files = load_corpus(DOCS_DIR)
    names = [path.name for path, _, _ in files]
    assert "README.md" not in names
    assert "skills.md" in names
    assert "resume.md" in names
    assert len(files) == 8


def test_normalize_metadata_requires_candidate_fields(tmp_path):
    path = tmp_path / "broken.md"
    path.write_text("# Broken\n", encoding="utf-8")
    try:
        normalize_metadata({"doc_id": "broken"}, path)
    except ValueError as exc:
        assert "missing metadata" in str(exc)
    else:
        raise AssertionError("expected missing metadata to fail")


def test_split_markdown_keeps_headings_and_doc_metadata():
    metadata, body = parse_markdown(DOCS_DIR / "experience.md")
    metadata = normalize_metadata(metadata, DOCS_DIR / "experience.md")
    chunks = split_markdown(body, metadata)
    assert chunks
    assert all(chunk.metadata["doc_id"] == "experience" for chunk in chunks)
    assert any("LumenStack" in chunk.page_content for chunk in chunks)
    assert any(chunk.page_content.startswith("#") or "##" in chunk.page_content for chunk in chunks)


def test_chunk_ids_are_stable():
    first = chunk_id("skills", 0, "Python FastAPI")
    second = chunk_id("skills", 0, "Python FastAPI")
    other = chunk_id("skills", 1, "Python FastAPI")
    assert first == second
    assert first != other
    assert first.startswith("skills:0:")


def test_documents_for_file_stamp_evidence_ids():
    metadata, body = parse_markdown(DOCS_DIR / "preferences.md")
    metadata = normalize_metadata(metadata, DOCS_DIR / "preferences.md")
    documents = documents_for_file(DOCS_DIR / "preferences.md", metadata, body)
    assert documents
    assert documents[0].id == documents[0].metadata["evidence_id"]
    assert documents[0].metadata["source"] == "vector_index"


def test_ingest_corpus_upserts_and_replaces(tmp_path):
    persist = tmp_path / "chroma"
    embeddings = DeterministicFakeEmbedding(size=32)
    first = ingest_corpus(
        directory=DOCS_DIR,
        persist_directory=persist,
        collection="test_job_hunt",
        embeddings=embeddings,
    )
    assert first["files"] == 8
    assert first["chunks"] > 8
    assert first["stored"] == first["chunks"]

    store = open_store(
        embeddings=embeddings,
        persist_directory=persist,
        collection="test_job_hunt",
    )
    skills = store.get(where={"doc_id": "skills"})
    assert skills["ids"]
    assert all(meta["candidate_id"] == "candidate-alex-chen" for meta in skills["metadatas"])

    second = ingest_corpus(
        directory=DOCS_DIR,
        persist_directory=persist,
        collection="test_job_hunt",
        embeddings=embeddings,
    )
    assert second["replaced"] == first["chunks"]
    assert second["stored"] == first["chunks"]
    assert second["ids"] == first["ids"]
