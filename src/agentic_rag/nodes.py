"""Graph nodes for planning, routing, retrieval stubs, and drafting."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from langgraph.graph import END
from langgraph.types import Send

from agentic_rag.models import draft_model, planning_llm, worker_model
from agentic_rag.state import ParentState, WorkerDraft, WorkerResult, WorkerState

MAX_WORKERS = 5

PLANNING_SYSTEM_PROMPT = """You are the planning LLM for an agentic RAG system.
Read the user question and break it into independent sub-questions based on intent.
These sub-questions will be answered in parallel by worker LLMs.
Rules:
- Emit at most 5 sub-questions.
- Make each sub-question specific enough for one worker to answer.
- Prefer parallel sub-questions when the user asks for several facts.
"""

WORKER_SYSTEM_PROMPT = """You are a worker LLM.
For the given sub-question, decide where the answer should come from:
- gmail, notion, or jira for live MCP data
- vector_index for indexed documents
- general_knowledge when no retrieval is needed
Do not fetch data. Only choose the source and write the search query.
"""

DRAFT_SYSTEM_PROMPT = """You are the draft LLM for an agentic RAG system.
Write a short draft answer to the sub-question using only the relevant info provided.
Rules:
- Use the evidence snippets when they are present.
- If the worker chose general knowledge and there is no evidence, answer from general knowledge.
- Do not invent project facts that are not in the evidence.
- Keep the draft concise and specific to the sub-question.
"""


def _text(content: str | list) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict) and item.get("text"):
            parts.append(str(item["text"]))
    return "\n".join(parts) if parts else str(content)


def llm_planning_node(state: ParentState) -> dict:
    """Decompose the user question into parallel sub-questions."""
    query = state.get("user_query") or ""
    prompt = f"{PLANNING_SYSTEM_PROMPT}\n\nUser question:\n{query}"
    plan = planning_llm(prompt)
    sub_questions = list(plan.get("sub_questions") or [])[:MAX_WORKERS]
    plan["sub_questions"] = sub_questions
    return {"plan": plan}


def fan_out_workers(state: ParentState) -> list[Send] | str:
    """Send one worker branch per planned sub-question."""
    plan = state.get("plan") or {}
    sends: list[Send] = []
    for item in (plan.get("sub_questions") or [])[:MAX_WORKERS]:
        worker_id = item["id"]
        sends.append(
            Send(
                "worker",
                {
                    "worker_id": worker_id,
                    "sub_question": item["question"],
                    "message_worker": [{"role": "user", "content": item["question"]}],
                    "status": "pending",
                    "evidence": [],
                    "worker_results": {},
                },
            )
        )
    return sends or END


def worker_llm(state: WorkerState) -> dict:
    """Choose live MCP, indexed data, or general knowledge for this sub-question."""
    prompt = (
        f"{WORKER_SYSTEM_PROMPT}\n\n"
        f"Worker id: {state['worker_id']}\n"
        f"Sub-question: {state['sub_question']}"
    )
    decision = worker_model(prompt)
    decision["worker_id"] = state["worker_id"]
    return {"source_decision": decision}


def route_after_worker(
    state: WorkerState,
) -> Literal["retrieval_node", "draft_llm"]:
    """Skip retrieval when the worker chose general knowledge."""
    source = (state.get("source_decision") or {}).get("source")
    if source == "general_knowledge":
        return "draft_llm"
    return "retrieval_node"


def retrieval_node(state: WorkerState) -> dict:
    """Placeholder fetch. Real MCP and RAG retrieval come later."""
    decision = state.get("source_decision") or {}
    source = decision.get("source", "vector_index")
    fetched_at = datetime.now(UTC).isoformat()
    evidence = [
        {
            "evidence_id": f"{state['worker_id']}-stub-1",
            "worker_id": state["worker_id"],
            "source": source,
            "snippet": f"Placeholder evidence for: {state['sub_question']}",
            "fetched_at": fetched_at,
        }
    ]
    tool_call = {
        "name": source,
        "args": {"query": decision.get("query", state["sub_question"])},
        "worked": True,
        "fetched_at": fetched_at,
    }
    return {"evidence": evidence, "tool_call": tool_call, "status": "ok"}


def draft_llm(state: WorkerState) -> dict:
    """Write a draft from the sub-question and any retrieved evidence."""
    evidence = state.get("evidence") or []
    snippets = "\n".join(item["snippet"] for item in evidence) or "No retrieved evidence."
    decision = state.get("source_decision") or {}
    source = decision.get("source", "general_knowledge")
    prompt = (
        f"{DRAFT_SYSTEM_PROMPT}\n\n"
        f"Sub-question: {state['sub_question']}\n"
        f"Source: {source}\n"
        f"Evidence:\n{snippets}"
    )
    answer = _text(draft_model(prompt))
    draft: WorkerDraft = {
        "worker_id": state["worker_id"],
        "sub_question": state["sub_question"],
        "answer": answer,
        "claims": [
            {
                "text": answer,
                "evidence_ids": [item["evidence_id"] for item in evidence],
            }
        ],
        "insufficient_evidence": not evidence and source != "general_knowledge",
    }
    result: WorkerResult = {
        "id": state["worker_id"],
        "sub_question": state["sub_question"],
        "source": source,
        "status": "ok",
        "response": answer,
        "tool_call": state.get("tool_call")
        or {"name": source, "args": {}, "worked": source == "general_knowledge"},
        "evidence": evidence,
        "draft": draft,
    }
    return {
        "draft": draft,
        "status": "ok",
        "worker_results": {state["worker_id"]: result},
    }
