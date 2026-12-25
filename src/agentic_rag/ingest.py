"""Load job-hunt markdown, chunk it, embed it, and upsert into Chroma."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS_DIR = REPO_ROOT / "data" / "docs"
DEFAULT_PERSIST_DIR = REPO_ROOT / "data" / "chroma"
DEFAULT_COLLECTION = "job_hunt_docs"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
SKIP_DOC_TYPES = {"readme"}
FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.DOTALL)
REQUIRED_METADATA = (
    "doc_id",
    "title",
    "uri",
    "candidate_id",
    "doc_type",
    "source_updated_at",
)
HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def docs_dir() -> Path:
    """Return the markdown corpus directory."""
    return Path(os.getenv("DOCS_DIR", DEFAULT_DOCS_DIR))


def persist_dir() -> Path:
    """Return the Chroma persist directory."""
    return Path(os.getenv("CHROMA_PERSIST_DIR", DEFAULT_PERSIST_DIR))


def collection_name() -> str:
    """Return the Chroma collection name."""
    return os.getenv("CHROMA_COLLECTION", DEFAULT_COLLECTION)


def embedding_model_name() -> str:
    """Return the embedding model name."""
    return os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def default_embeddings() -> OpenAIEmbeddings:
    """Build the OpenAI embedding client used for ingest and later retrieval."""
    return OpenAIEmbeddings(model=embedding_model_name())


def parse_markdown(path: Path) -> tuple[dict[str, Any], str]:
    """Split YAML front matter from the markdown body."""
    text = path.read_text(encoding="utf-8")
    match = FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    metadata = yaml.safe_load(match.group(1)) or {}
    if not isinstance(metadata, dict):
        raise TypeError(f"{path} front matter must be a mapping")
    return metadata, match.group(2)


def _chroma_value(value: Any) -> str | int | float | bool:
    """Convert a metadata value into a Chroma-safe scalar."""
    if isinstance(value, bool | int | float):
        return value
    if isinstance(value, datetime | date):
        return value.isoformat()
    if value is None:
        return ""
    return str(value)


def normalize_metadata(
    raw: dict[str, Any], path: Path
) -> dict[str, str | int | float | bool]:
    """Fill required ingest metadata and coerce values for Chroma."""
    metadata = {key: _chroma_value(value) for key, value in raw.items()}
    metadata.setdefault("doc_id", path.stem)
    metadata.setdefault("title", path.stem)
    metadata.setdefault("uri", f"data/docs/{path.name}")
    metadata.setdefault("candidate_id", "")
    metadata.setdefault("doc_type", path.stem)
    metadata.setdefault("source_updated_at", "")
    metadata["source"] = "vector_index"
    metadata["filename"] = path.name
    missing = [key for key in REQUIRED_METADATA if not str(metadata.get(key, "")).strip()]
    if missing:
        raise ValueError(f"{path} is missing metadata: {', '.join(missing)}")
    return metadata


def chunk_id(doc_id: str, chunk_index: int, content: str) -> str:
    """Build a stable evidence id for one chunk."""
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return f"{doc_id}:{chunk_index}:{digest}"


def split_markdown(body: str, metadata: dict[str, Any]) -> list[Document]:
    """Split markdown on headings, then on recursive character windows."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    sections = header_splitter.split_text(body) or [Document(page_content=body, metadata={})]
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Document] = []
    for section in sections:
        section_meta = {**metadata, **{k: _chroma_value(v) for k, v in section.metadata.items()}}
        pieces = recursive_splitter.split_text(section.page_content)
        for piece in pieces:
            text = piece.strip()
            if text:
                chunks.append(Document(page_content=text, metadata=section_meta))
    return chunks


def load_corpus(directory: Path | None = None) -> list[tuple[Path, dict[str, Any], str]]:
    """Load ingestible markdown files from the corpus directory."""
    root = directory or docs_dir()
    loaded: list[tuple[Path, dict[str, Any], str]] = []
    for path in sorted(root.glob("*.md")):
        raw_meta, body = parse_markdown(path)
        metadata = normalize_metadata(raw_meta, path)
        if metadata["doc_type"] in SKIP_DOC_TYPES:
            continue
        loaded.append((path, metadata, body))
    return loaded


def documents_for_file(path: Path, metadata: dict[str, Any], body: str) -> list[Document]:
    """Chunk one markdown file and stamp stable ids onto each chunk."""
    documents: list[Document] = []
    for index, chunk in enumerate(split_markdown(body, metadata)):
        evidence_id = chunk_id(str(metadata["doc_id"]), index, chunk.page_content)
        chunk.metadata = {
            **chunk.metadata,
            "chunk_index": index,
            "chunk_id": evidence_id,
            "evidence_id": evidence_id,
        }
        chunk.id = evidence_id
        documents.append(chunk)
    if not documents:
        raise ValueError(f"{path} produced no chunks")
    return documents


def open_store(
    *,
    embeddings: Embeddings | None = None,
    persist_directory: Path | str | None = None,
    collection: str | None = None,
) -> Chroma:
    """Open the persisted Chroma collection with cosine distance."""
    directory = Path(persist_directory or persist_dir())
    directory.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection or collection_name(),
        persist_directory=str(directory),
        embedding_function=embeddings or default_embeddings(),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def _delete_doc_chunks(store: Chroma, doc_id: str) -> int:
    """Remove previously ingested chunks for one document."""
    existing = store.get(where={"doc_id": doc_id})
    ids = existing.get("ids") or []
    if ids:
        store.delete(ids=ids)
    return len(ids)


def ingest_corpus(
    *,
    directory: Path | None = None,
    persist_directory: Path | str | None = None,
    collection: str | None = None,
    embeddings: Embeddings | None = None,
) -> dict[str, Any]:
    """Chunk, embed, and upsert the markdown corpus into Chroma."""
    store = open_store(
        embeddings=embeddings,
        persist_directory=persist_directory,
        collection=collection,
    )
    files = load_corpus(directory)
    ingested_ids: list[str] = []
    replaced = 0
    for path, metadata, body in files:
        replaced += _delete_doc_chunks(store, str(metadata["doc_id"]))
        documents = documents_for_file(path, metadata, body)
        store.add_documents(documents, ids=[doc.id for doc in documents if doc.id])
        ingested_ids.extend(doc.id for doc in documents if doc.id)
    stored = store.get()
    return {
        "files": len(files),
        "chunks": len(ingested_ids),
        "replaced": replaced,
        "collection": collection or collection_name(),
        "persist_directory": str(Path(persist_directory or persist_dir())),
        "ids": ingested_ids,
        "stored": len(stored.get("ids") or []),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ingest data/docs into Chroma."""
    parser = argparse.ArgumentParser(description="Ingest job-hunt markdown into Chroma.")
    parser.add_argument("--docs-dir", type=Path, default=None)
    parser.add_argument("--persist-dir", type=Path, default=None)
    parser.add_argument("--collection", default=None)
    args = parser.parse_args(argv)

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required to embed documents.")

    result = ingest_corpus(
        directory=args.docs_dir,
        persist_directory=args.persist_dir,
        collection=args.collection,
    )
    print(
        f"Ingested {result['chunks']} chunks from {result['files']} files "
        f"into {result['collection']} at {result['persist_directory']} "
        f"(replaced {result['replaced']} old chunks, stored {result['stored']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
