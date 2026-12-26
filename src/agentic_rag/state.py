"""Parent and worker graph state for agentic RAG."""

from __future__ import annotations

from typing import Annotated, Literal, NotRequired

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from typing_extensions import TypedDict


class MemoryFact(TypedDict):
    user_id: str
    key: str
    value: str
    source: str
    confidence: float
    updated_at: str


class SubQuestion(TypedDict):
    id: str
    question: str
    priority: int
    preferred_sources: list[str]


class Plan(TypedDict):
    rationale: str
    sub_questions: list[SubQuestion]


class SourceDecision(TypedDict):
    worker_id: str
    source: Literal["gmail", "calendar", "vector_index", "general_knowledge"]
    query: str
    filters: dict[str, str | list[str] | None]
    top_k: int


class QueryPlan(TypedDict):
    tool_name: str
    arguments: dict[str, str | int | bool | list[str] | None]


class ToolCall(TypedDict):
    name: str
    args: dict
    worked: bool
    error: NotRequired[str | None]
    fetched_at: NotRequired[str]


class EvidenceItem(TypedDict):
    evidence_id: str
    worker_id: str
    source: str
    snippet: str
    title: NotRequired[str | None]
    uri: NotRequired[str | None]
    source_updated_at: NotRequired[str | None]
    fetched_at: str
    score: NotRequired[float | None]


class Claim(TypedDict):
    text: str
    evidence_ids: list[str]


class WorkerDraft(TypedDict):
    worker_id: str
    sub_question: str
    answer: str
    claims: list[Claim]
    insufficient_evidence: bool


class WorkerResult(TypedDict):
    id: str
    sub_question: str
    source: str
    status: Literal["ok", "empty", "error"]
    response: str
    tool_call: ToolCall
    evidence: list[EvidenceItem]
    draft: NotRequired[WorkerDraft | None]


class Citation(TypedDict):
    marker: str
    evidence_id: str
    source: str
    fetched_at: str


class CombinedDraft(TypedDict):
    summary: str
    claims: list[Claim]
    citations: list[Citation]
    missing_sub_questions: list[str]
    memory_facts: list[MemoryFact]


class JudgeResult(TypedDict):
    passed: bool
    freshness_ok: bool
    correctness_ok: bool
    citations_ok: bool
    completeness_ok: bool
    failed_checks: list[str]
    retry_target: Literal["none", "replan", "refetch", "regenerate"]
    retry_worker_ids: list[str]
    feedback: str


class EvalJudgeResult(TypedDict):
    score: float
    passed: bool
    feedback: str


class FinalAnswer(TypedDict):
    text: str
    citations: list[Citation]
    as_of: str
    unresolved: list[str]


WORKER_RESULTS_RESET = "__reset__"


def merge_worker_results(
    left: dict[str, WorkerResult] | None,
    right: dict[str, WorkerResult] | None,
) -> dict[str, WorkerResult]:
    """Merge parallel worker results, or replace them when a retry resets the run."""
    incoming = dict(right or {})
    if incoming.pop(WORKER_RESULTS_RESET, None):
        return incoming
    merged = dict(left or {})
    merged.update(incoming)
    return merged


class ParentState(TypedDict):
    """Short-term graph state for one thread."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    thread_id: NotRequired[str]
    user_id: NotRequired[str]
    long_term_memory: NotRequired[list[MemoryFact]]
    plan: NotRequired[Plan | None]
    worker_results: Annotated[dict[str, WorkerResult], merge_worker_results]
    combined_draft: NotRequired[CombinedDraft | None]
    judge_result: NotRequired[JudgeResult | None]
    judge_feedback: NotRequired[str]
    retry_target: NotRequired[Literal["none", "replan", "refetch", "regenerate"]]
    retry_worker_ids: NotRequired[list[str]]
    accepted: bool
    attempts: int
    max_attempts: NotRequired[int]
    final_answer: NotRequired[FinalAnswer | None]


class WorkerState(TypedDict):
    """Private state for one worker subgraph."""

    worker_id: str
    sub_question: str
    message_worker: Annotated[list[AnyMessage], add_messages]
    source_decision: NotRequired[SourceDecision | None]
    query_plan: NotRequired[QueryPlan | None]
    tool_call: NotRequired[ToolCall | None]
    evidence: NotRequired[list[EvidenceItem]]
    draft: NotRequired[WorkerDraft | None]
    status: Literal["pending", "ok", "empty", "error"]
    retry_feedback: NotRequired[str]
    worker_results: Annotated[dict[str, WorkerResult], merge_worker_results]
