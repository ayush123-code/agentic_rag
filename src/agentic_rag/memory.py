"""In-process long-term memory store keyed by user_id."""

from __future__ import annotations

from agentic_rag.state import MemoryFact

_STORE: dict[str, list[MemoryFact]] = {}


def load_memory(user_id: str | None) -> list[MemoryFact]:
    """Return the stored facts for one user."""
    if not user_id:
        return []
    return [dict(fact) for fact in _STORE.get(user_id, [])]


def save_memory(user_id: str | None, facts: list[MemoryFact]) -> list[MemoryFact]:
    """Replace the stored facts for one user and return a copy."""
    stored = [dict(fact) for fact in facts]
    if user_id:
        _STORE[user_id] = stored
    return [dict(fact) for fact in stored]


def merge_memory(
    existing: list[MemoryFact] | None,
    incoming: list[MemoryFact] | None,
    user_id: str,
) -> list[MemoryFact]:
    """Merge facts by key and stamp each fact with user_id."""
    merged: dict[str, MemoryFact] = {}
    for fact in list(existing or []) + list(incoming or []):
        key = fact.get("key")
        if not key:
            continue
        stamped: MemoryFact = {
            "user_id": user_id,
            "key": key,
            "value": fact.get("value", ""),
            "source": fact.get("source", ""),
            "confidence": float(fact.get("confidence") or 0),
            "updated_at": fact.get("updated_at", ""),
        }
        merged[key] = stamped
    return list(merged.values())


def clear_memory_store() -> None:
    """Clear the in-process store. Used by tests."""
    _STORE.clear()
