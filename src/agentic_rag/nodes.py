"""Graph nodes for planning, routing, retrieval, and drafting."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from langgraph.graph import END
from langgraph.types import Send

from agentic_rag.mcp import MCP_SOURCES, READ_TOOLS, fetch_mcp, list_mcp_tools
from agentic_rag.memory import load_memory, merge_memory, save_memory
from agentic_rag.models import (
    draft_model,
    judge_model,
    planning_llm,
    query_planner_model,
    summarizer_model,
    worker_model,
)
from agentic_rag.retrieve import retrieve_vector_index
from agentic_rag.state import (
    WORKER_RESULTS_RESET,
    CombinedDraft,
    EvidenceItem,
    FinalAnswer,
    JudgeResult,
    MemoryFact,
    ParentState,
    QueryPlan,
    WorkerDraft,
    WorkerResult,
    WorkerState,
)

MAX_WORKERS = 5
DEFAULT_MAX_ATTEMPTS = 2

PLANNING_SYSTEM_PROMPT = """You are the planning LLM for an agentic RAG system.
Read the user question and break it into independent sub-questions based on intent.
These sub-questions will be answered in parallel by worker LLMs.
Rules:
- Emit at most 5 sub-questions.
- Make each sub-question specific enough for one worker to answer.
- Prefer parallel sub-questions when the user asks for several facts.
- Use the thread messages as short-term memory for follow-up questions.
- If judge feedback is present, use it to fix the previous plan.
"""

WORKER_SYSTEM_PROMPT = """You are a worker LLM for a job-hunt assistant.
For the given sub-question, decide where the answer should come from:
- gmail for live recruiter email and sent job applications
- calendar for live interview times and deadlines
- vector_index for indexed skills, preferences, resume, and experience
- general_knowledge when no retrieval is needed
Choose exactly one source. Do not fetch data. Only choose the source and write the search query.
Query rules:
- gmail: write Gmail search syntax, not a sentence. Example: in:sent newer_than:21d application
- calendar: write 1-3 keywords only. Example: interview
- vector_index: write a short retrieval query
If judge feedback is present, use it to correct the previous source choice.
"""

DRAFT_SYSTEM_PROMPT = """You are the draft LLM for an agentic RAG system.
Write a short draft answer to the sub-question using only the relevant info provided.
Rules:
- Use the evidence snippets when they are present.
- If the worker chose general knowledge and there is no evidence, answer from general knowledge.
- Do not invent project facts that are not in the evidence.
- Keep the draft specific to the sub-question.
- If the question asks to list emails, applications, or events, include every matching item with its date, title, and recipient when those fields are in the evidence.
"""

SUMMARIZATION_SYSTEM_PROMPT = """You are the summarization LLM for an agentic RAG system.
Merge the worker drafts into one final draft that answers the original user question.
Rules:
- Use only the worker drafts, claims, and evidence provided.
- Cover every sub-question that has a usable draft.
- List any sub-question that is missing or unanswered.
- If the user asks to list emails, applications, or events, include every matching item with its date, title, and recipient when those fields are in the evidence.
- If a worker draft already lists those items, keep that list in the summary. Do not replace the list with only a count.
- Attach citations for claims that come from evidence.
- Do not invent project facts that are not in the worker results.
- Also emit memory_facts: durable facts worth keeping for this user.
- Each memory fact needs user_id, key, value, source, confidence, and updated_at.
- Keep only stable facts, such as project status, owners, or decisions.
- Skip one-off details that only answer the current question.
- If nothing is durable, return an empty memory_facts list.
- If judge feedback is present, use it to fix the previous draft.
"""

QUERY_PLANNER_SYSTEM_PROMPT = """You are the query planner for a job-hunt assistant.
Choose one read-only MCP tool and fill only that tool's arguments.
Rules:
- Use only the listed tools and argument names.
- Gmail search_threads.query must use Gmail search syntax, not a sentence.
- Gmail date filters must use day units such as newer_than:14d or newer_than:21d.
- Calendar list_events is for today, tomorrow, this week, or another time window.
- Calendar list_events startTime and endTime must be local ISO timestamps without Z.
- Calendar search_events is for topic or keyword search such as interview.
- Set pageSize from the requested result count when the tool supports it.
- If judge feedback is present, use it to fix the previous tool call.
"""

JUDGE_SYSTEM_PROMPT = """You are the judge LLM for an agentic RAG system.
Evaluate the final draft against the sub-questions, evidence, and citations.
Check freshness, correctness, citations, and completeness.
Set passed to true only when the draft is acceptable.
If it fails, set retry_target to replan, refetch, or regenerate, and list retry_worker_ids.
If it passes, set retry_target to none.
"""


def _facts_for_user(facts: list[MemoryFact] | None, user_id: str) -> list[MemoryFact]:
    if not user_id:
        return list(facts or [])
    return [
        fact
        for fact in facts or []
        if not fact.get("user_id") or fact.get("user_id") == user_id
    ]


def _load_user_memory(state: ParentState) -> list[MemoryFact]:
    user_id = state.get("user_id") or ""
    stored = load_memory(user_id)
    if stored:
        return stored
    return _facts_for_user(state.get("long_term_memory"), user_id)


def _format_memory(facts: list[MemoryFact] | None) -> str:
    if not facts:
        return "No long-term memory."
    lines = [
        (
            f"- [{fact.get('user_id', '')}] {fact['key']}: {fact['value']} "
            f"(source={fact['source']}, confidence={fact['confidence']})"
        )
        for fact in facts
    ]
    return "\n".join(lines)


def _format_messages(messages: list | None) -> str:
    if not messages:
        return "No prior thread messages."
    lines: list[str] = []
    for message in messages[-8:]:
        role = getattr(message, "type", None) or getattr(message, "role", None)
        content = getattr(message, "content", None)
        if role is None and isinstance(message, dict):
            role = message.get("role") or message.get("type") or "message"
            content = message.get("content", "")
        lines.append(f"- {role}: {content}")
    return "\n".join(lines)


def prepare_turn_node(state: ParentState) -> dict:
    """Start a new turn: keep thread memory, clear the previous run fields."""
    query = state.get("user_query") or ""
    update: dict = {
        "plan": None,
        "worker_results": {WORKER_RESULTS_RESET: True},
        "combined_draft": None,
        "judge_result": None,
        "judge_feedback": "",
        "retry_target": "none",
        "retry_worker_ids": [],
        "accepted": False,
        "attempts": 0,
        "final_answer": None,
    }
    if query:
        update["messages"] = [{"role": "user", "content": query}]
    return update


def llm_planning_node(state: ParentState) -> dict:
    """Load this user's long-term memory, then decompose the question."""
    query = state.get("user_query") or ""
    user_id = state.get("user_id") or ""
    memory_facts = _load_user_memory(state)
    memory = _format_memory(memory_facts)
    prompt = (
        f"{PLANNING_SYSTEM_PROMPT}\n\n"
        f"User id:\n{user_id or 'unknown'}\n\n"
        f"Thread messages:\n{_format_messages(state.get('messages'))}\n\n"
        f"Long-term memory:\n{memory}\n\n"
        f"User question:\n{query}\n\n"
        f"Judge feedback:\n{state.get('judge_feedback') or 'None'}"
    )
    plan = planning_llm(prompt)
    sub_questions = list(plan.get("sub_questions") or [])[:MAX_WORKERS]
    plan["sub_questions"] = sub_questions
    return {"plan": plan, "long_term_memory": memory_facts}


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
                    "retry_feedback": state.get("judge_feedback") or "",
                    "worker_results": {},
                },
            )
        )
    return sends or END


def fan_out_retry_workers(state: ParentState) -> list[Send] | str:
    """Resend only workers marked error after a refetch reject."""
    plan = state.get("plan") or {}
    questions = {
        item["id"]: item["question"]
        for item in (plan.get("sub_questions") or [])[:MAX_WORKERS]
    }
    results = state.get("worker_results") or {}
    retry_ids = [
        worker_id
        for worker_id, result in results.items()
        if result.get("status") == "error"
    ] or list(state.get("retry_worker_ids") or [])
    sends: list[Send] = []
    for worker_id in retry_ids:
        question = questions.get(worker_id) or (results.get(worker_id) or {}).get(
            "sub_question", ""
        )
        if not question:
            continue
        sends.append(
            Send(
                "worker",
                {
                    "worker_id": worker_id,
                    "sub_question": question,
                    "message_worker": [{"role": "user", "content": question}],
                    "status": "error",
                    "evidence": [],
                    "retry_feedback": state.get("judge_feedback") or "",
                    "worker_results": {},
                },
            )
        )
    return sends or "summarization_node"


def worker_llm(state: WorkerState) -> dict:
    """Choose live MCP, indexed data, or general knowledge for this sub-question."""
    prompt = (
        f"{WORKER_SYSTEM_PROMPT}\n\n"
        f"Worker id: {state['worker_id']}\n"
        f"Sub-question: {state['sub_question']}\n"
        f"Judge feedback:\n{state.get('retry_feedback') or 'None'}"
    )
    decision = worker_model(prompt)
    decision["worker_id"] = state["worker_id"]
    return {"source_decision": decision}


def route_after_worker(
    state: WorkerState,
) -> Literal["query_planner_llm", "retrieval_node", "draft_llm"]:
    """Send Gmail and Calendar through the query planner before retrieval."""
    source = (state.get("source_decision") or {}).get("source")
    if source == "general_knowledge":
        return "draft_llm"
    if source in MCP_SOURCES:
        return "query_planner_llm"
    return "retrieval_node"


def _format_tool_schemas(tools: list[dict]) -> str:
    if not tools:
        return "No MCP tools available."
    lines: list[str] = []
    for tool in tools:
        arguments = tool.get("arguments") or {}
        arg_text = ", ".join(f"{name}:{kind}" for name, kind in arguments.items()) or "none"
        description = tool.get("description") or ""
        lines.append(f"- {tool.get('name')}: {arg_text}. {description}".strip())
    return "\n".join(lines)


def query_planner_llm(state: WorkerState) -> dict:
    """Choose the MCP tool and structured arguments for Gmail or Calendar."""
    decision = state.get("source_decision") or {}
    source = decision.get("source", "")
    fetched_at = datetime.now(UTC).isoformat()
    try:
        tools = list_mcp_tools(source)
        prompt = (
            f"{QUERY_PLANNER_SYSTEM_PROMPT}\n\n"
            f"Current UTC time: {fetched_at}\n"
            f"Source: {source}\n"
            f"Sub-question: {state['sub_question']}\n"
            f"Worker query hint: {decision.get('query') or state['sub_question']}\n"
            f"Requested result count: {decision.get('top_k') or 10}\n"
            f"Allowed tools:\n{_format_tool_schemas(tools)}\n\n"
            f"Judge feedback:\n{state.get('retry_feedback') or 'None'}"
        )
        plan: QueryPlan = query_planner_model(prompt)
        tool_name = plan.get("tool_name") or ""
        allowed = READ_TOOLS.get(source, ())
        available = {tool.get("name") for tool in tools}
        if tool_name not in available or (allowed and tool_name not in allowed):
            raise ValueError(f"{tool_name} is not an allowed {source} read tool")
        return {"query_plan": plan}
    except Exception as exc:  # noqa: BLE001
        return {
            "query_plan": None,
            "status": "error",
            "tool_call": {
                "name": source or "mcp",
                "args": {},
                "worked": False,
                "error": str(exc),
                "fetched_at": fetched_at,
            },
        }


def retrieval_node(state: WorkerState) -> dict:
    """Fetch vector-index evidence, or live MCP evidence for gmail and calendar."""
    decision = state.get("source_decision") or {}
    source = decision.get("source", "vector_index")
    query = decision.get("query") or state["sub_question"]
    fetched_at = datetime.now(UTC).isoformat()
    tool_args = {
        "query": query,
        "filters": decision.get("filters") or {},
        "top_k": decision.get("top_k") or 10,
    }

    if source == "vector_index":
        try:
            evidence, status = retrieve_vector_index(
                worker_id=state["worker_id"],
                query=query,
                top_k=int(tool_args["top_k"]),
                filters=decision.get("filters") or {},
            )
            tool_call = {
                "name": source,
                "args": tool_args,
                "worked": status != "error",
                "fetched_at": fetched_at,
            }
            return {"evidence": evidence, "tool_call": tool_call, "status": status}
        except Exception as exc:  # noqa: BLE001
            tool_call = {
                "name": source,
                "args": tool_args,
                "worked": False,
                "error": str(exc),
                "fetched_at": fetched_at,
            }
            return {"evidence": [], "tool_call": tool_call, "status": "error"}

    if source in MCP_SOURCES:
        try:
            plan = state.get("query_plan") or {}
            tool_name = plan.get("tool_name")
            if not tool_name:
                raise RuntimeError(
                    (state.get("tool_call") or {}).get("error") or "query planner did not return a tool"
                )
            fetched = fetch_mcp(
                source,
                worker_id=state["worker_id"],
                tool_name=tool_name,
                arguments=plan.get("arguments"),
                top_k=int(tool_args["top_k"]),
            )
            tool_call = {
                "name": fetched["tool_name"],
                "args": {
                    **tool_args,
                    "url": fetched["url"],
                    "tools": fetched["tools"],
                    "mcp_args": fetched["args"],
                },
                "worked": True,
                "fetched_at": fetched["fetched_at"],
            }
            return {
                "evidence": fetched["evidence"],
                "tool_call": tool_call,
                "status": fetched["status"],
            }
        except Exception as exc:  # noqa: BLE001
            tool_call = {
                "name": source,
                "args": tool_args,
                "worked": False,
                "error": str(exc),
                "fetched_at": fetched_at,
            }
            return {"evidence": [], "tool_call": tool_call, "status": "error"}

    evidence: list[EvidenceItem] = [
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
        "args": tool_args,
        "worked": True,
        "fetched_at": fetched_at,
    }
    return {"evidence": evidence, "tool_call": tool_call, "status": "ok"}


def _format_evidence_item(item: EvidenceItem) -> str:
    """Format one evidence row with title, date, and snippet."""
    parts = [
        item.get("evidence_id") or "",
        item.get("source") or "",
        item.get("title") or "",
        item.get("source_updated_at") or "",
        item.get("snippet") or "",
    ]
    return " | ".join(part for part in parts if part)


def draft_llm(state: WorkerState) -> dict:
    """Write a draft from the sub-question and any retrieved evidence."""
    evidence = state.get("evidence") or []
    snippets = "\n".join(_format_evidence_item(item) for item in evidence) or "No retrieved evidence."
    decision = state.get("source_decision") or {}
    source = decision.get("source", "general_knowledge")
    prompt = (
        f"{DRAFT_SYSTEM_PROMPT}\n\n"
        f"Sub-question: {state['sub_question']}\n"
        f"Source: {source}\n"
        f"Evidence:\n{snippets}"
    )
    draft: WorkerDraft = draft_model(prompt)
    draft["worker_id"] = state["worker_id"]
    draft["sub_question"] = state["sub_question"]
    answer = draft["answer"]
    status = state.get("status") or "ok"
    if status not in {"ok", "empty", "error"}:
        status = "ok"
    result: WorkerResult = {
        "id": state["worker_id"],
        "sub_question": state["sub_question"],
        "source": source,
        "status": status,
        "response": answer,
        "tool_call": state.get("tool_call")
        or {"name": source, "args": {}, "worked": source == "general_knowledge"},
        "evidence": evidence,
        "draft": draft,
    }
    return {
        "draft": draft,
        "status": status,
        "worker_results": {state["worker_id"]: result},
    }


def _format_worker_results(results: dict[str, WorkerResult] | None) -> str:
    if not results:
        return "No worker results."
    blocks: list[str] = []
    for worker_id, result in results.items():
        draft = result.get("draft") or {}
        evidence_lines = [
            (
                f"  - {_format_evidence_item(item)} | fetched_at={item['fetched_at']}"
            )
            for item in result.get("evidence") or []
        ] or ["  - none"]
        blocks.append(
            "\n".join(
                [
                    f"Worker {worker_id}",
                    f"Sub-question: {result.get('sub_question', '')}",
                    f"Source: {result.get('source', '')}",
                    f"Draft: {draft.get('answer') or result.get('response', '')}",
                    "Evidence:",
                    *evidence_lines,
                ]
            )
        )
    return "\n\n".join(blocks)


def summarization_node(state: ParentState) -> dict:
    """Merge worker drafts into one cited combined draft."""
    plan = state.get("plan") or {}
    sub_questions = plan.get("sub_questions") or []
    question_lines = [
        f"- {item['id']}: {item['question']}" for item in sub_questions
    ] or ["- none"]
    prompt = (
        f"{SUMMARIZATION_SYSTEM_PROMPT}\n\n"
        f"User id:\n{state.get('user_id') or 'unknown'}\n\n"
        f"User question:\n{state.get('user_query', '')}\n\n"
        f"Sub-questions:\n" + "\n".join(question_lines) + "\n\n"
        f"Worker results:\n{_format_worker_results(state.get('worker_results'))}\n\n"
        f"Judge feedback:\n{state.get('judge_feedback') or 'None'}"
    )
    combined_draft: CombinedDraft = summarizer_model(prompt)
    user_id = state.get("user_id") or ""
    combined_draft["memory_facts"] = merge_memory(
        [],
        combined_draft.get("memory_facts"),
        user_id,
    )
    return {"combined_draft": combined_draft}


def judge_node(state: ParentState) -> dict:
    """Evaluate the combined draft against evidence, citations, and sub-questions."""
    plan = state.get("plan") or {}
    combined = state.get("combined_draft") or {}
    sub_questions = plan.get("sub_questions") or []
    question_lines = [
        f"- {item['id']}: {item['question']}" for item in sub_questions
    ] or ["- none"]
    citations = combined.get("citations") or []
    citation_lines = [
        f"- {item['marker']} -> {item['evidence_id']} ({item['source']}, {item['fetched_at']})"
        for item in citations
    ] or ["- none"]
    prompt = (
        f"{JUDGE_SYSTEM_PROMPT}\n\n"
        f"User question:\n{state.get('user_query', '')}\n\n"
        f"Sub-questions:\n" + "\n".join(question_lines) + "\n\n"
        f"Final draft:\n{combined.get('summary', '')}\n\n"
        f"Citations:\n" + "\n".join(citation_lines) + "\n\n"
        f"Evidence:\n{_format_worker_results(state.get('worker_results'))}"
    )
    judge_result: JudgeResult = judge_model(prompt)
    return {
        "judge_result": judge_result,
        "accepted": bool(judge_result.get("passed")),
    }


def _max_attempts(state: ParentState) -> int:
    return int(state.get("max_attempts") or DEFAULT_MAX_ATTEMPTS)


def route_after_judge(state: ParentState) -> Literal["accept_node", "reject_node"]:
    """Accept a passing draft; otherwise prepare a retry or stop."""
    if (state.get("judge_result") or {}).get("passed"):
        return "accept_node"
    return "reject_node"


def accept_node(state: ParentState) -> dict:
    """Write the final cited answer and keep accepted memory facts for this user."""
    combined = state.get("combined_draft") or {}
    user_id = state.get("user_id") or ""
    final_answer: FinalAnswer = {
        "text": combined.get("summary", ""),
        "citations": list(combined.get("citations") or []),
        "as_of": datetime.now(UTC).isoformat(),
        "unresolved": list(combined.get("missing_sub_questions") or []),
    }
    memory_facts = merge_memory(
        _load_user_memory(state),
        combined.get("memory_facts"),
        user_id,
    )
    save_memory(user_id, memory_facts)
    return {
        "final_answer": final_answer,
        "accepted": True,
        "long_term_memory": memory_facts,
        "messages": [{"role": "assistant", "content": final_answer["text"]}],
    }


def reject_node(state: ParentState) -> dict:
    """Record the failed judge result and clear only the state that retry needs."""
    judge = state.get("judge_result") or {}
    attempts = int(state.get("attempts") or 0) + 1
    target = judge.get("retry_target") or "replan"
    retry_worker_ids = list(judge.get("retry_worker_ids") or [])
    update: dict = {
        "accepted": False,
        "attempts": attempts,
        "judge_feedback": judge.get("feedback") or "",
        "retry_target": target,
        "retry_worker_ids": retry_worker_ids,
        "final_answer": None,
    }
    if attempts >= _max_attempts(state):
        return update
    if target == "replan":
        update.update(
            {
                "plan": None,
                "worker_results": {WORKER_RESULTS_RESET: True},
                "combined_draft": None,
                "judge_result": None,
            }
        )
    elif target == "refetch":
        results = dict(state.get("worker_results") or {})
        failed_ids = retry_worker_ids or [
            worker_id
            for worker_id, result in results.items()
            if result.get("status") == "error"
        ]
        for worker_id in failed_ids:
            if worker_id in results:
                results[worker_id] = {**results[worker_id], "status": "error"}
        update["worker_results"] = results
        update["combined_draft"] = None
        update["retry_worker_ids"] = failed_ids
    else:
        update["combined_draft"] = None
        update["retry_target"] = "regenerate"
    return update


def route_after_reject(
    state: ParentState,
) -> Literal["llm_planning_node", "summarization_node", "__end__"] | list[Send]:
    """Loop back to planning, failed workers, or summarization until attempts run out."""
    if int(state.get("attempts") or 0) >= _max_attempts(state):
        return END
    target = state.get("retry_target") or "replan"
    if target == "replan":
        return "llm_planning_node"
    if target == "refetch":
        return fan_out_retry_workers(state)
    return "summarization_node"
