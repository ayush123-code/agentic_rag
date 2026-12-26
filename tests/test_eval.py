"""Tests for evaluation dataset loading and code evaluators."""

from agentic_rag.eval import (
    citation_validity,
    fact_recall,
    hallucination_check,
    langsmith_examples,
    load_examples,
    retrieval_hit,
    source_accuracy,
    tool_accuracy,
)
from agentic_rag.nodes import DEFAULT_MAX_ATTEMPTS


def test_default_max_attempts_is_two():
    assert DEFAULT_MAX_ATTEMPTS == 2


def test_eval_dataset_includes_multi_source_questions():
    examples = load_examples()
    multi = [
        example
        for example in examples
        if len(example["reference_outputs"]["expected_sources"]) > 1
    ]
    assert examples
    assert len(multi) >= 3
    assert all(example["inputs"]["question"] for example in examples)
    uploaded = langsmith_examples()
    assert all("id" not in example for example in uploaded)
    assert uploaded[0]["metadata"]["example_id"] == examples[0]["id"]


def test_source_accuracy_requires_every_expected_source():
    result = source_accuracy(
        {},
        {"sources": ["gmail", "vector_index"]},
        {"expected_sources": ["gmail", "vector_index"]},
    )
    assert result["score"] is True
    missing = source_accuracy(
        {},
        {"sources": ["gmail"]},
        {"expected_sources": ["gmail", "calendar"]},
    )
    assert missing["score"] is False


def test_tool_accuracy_skips_when_no_tool_is_labeled():
    result = tool_accuracy({}, {"tools": ["search_threads"]}, {})
    assert result["score"] is True


def test_retrieval_hit_and_fact_recall():
    assert retrieval_hit({}, {"evidence_ids": ["gmail:1"]}, {"must_retrieve": True})["score"]
    recall = fact_recall(
        {},
        {"answer": "Sent the Cyfora application on 2026-12-21."},
        {"expected_facts": ["Cyfora", "2026-12-21", "TrueFoundry"]},
    )
    assert recall["score"] == 2 / 3


def test_hallucination_and_citation_checks():
    assert hallucination_check(
        {},
        {"answer": "No applications were found."},
        {"forbidden_facts": ["no applications"]},
    )["score"] is False
    assert citation_validity(
        {},
        {
            "evidence_ids": ["gmail:1"],
            "citations": [{"evidence_id": "gmail:1"}],
        },
        {},
    )["score"] is True
