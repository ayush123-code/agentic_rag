"""Chat model calls for the agentic RAG graph."""

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from agentic_rag.state import (
    CombinedDraft,
    EvalJudgeResult,
    JudgeResult,
    Plan,
    QueryPlan,
    SourceDecision,
    WorkerDraft,
)

load_dotenv()

LUNA_MODEL = "openai:gpt-6-luna"


def _luna():
    return init_chat_model(LUNA_MODEL, use_responses_api=True)


def planning_llm(prompt: str) -> Plan:
    """Invoke the planner and return a Plan."""
    return _luna().with_structured_output(Plan).invoke(prompt)


def worker_model(prompt: str) -> SourceDecision:
    """Invoke the worker and return a SourceDecision."""
    return _luna().with_structured_output(SourceDecision).invoke(prompt)


def query_planner_model(prompt: str) -> QueryPlan:
    """Invoke the query planner and return a QueryPlan."""
    return _luna().with_structured_output(QueryPlan).invoke(prompt)


def draft_model(prompt: str) -> WorkerDraft:
    """Invoke the draft model and return a WorkerDraft."""
    return _luna().with_structured_output(WorkerDraft).invoke(prompt)


def summarizer_model(prompt: str) -> CombinedDraft:
    """Invoke the summarizer and return a CombinedDraft."""
    return _luna().with_structured_output(CombinedDraft).invoke(prompt)


def judge_model(prompt: str) -> JudgeResult:
    """Invoke the judge and return a JudgeResult."""
    return _luna().with_structured_output(JudgeResult).invoke(prompt)


def eval_judge_model(prompt: str) -> EvalJudgeResult:
    """Invoke the offline evaluation judge and return an EvalJudgeResult."""
    return _luna().with_structured_output(EvalJudgeResult).invoke(prompt)
