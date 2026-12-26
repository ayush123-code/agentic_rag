"""Structure tests for planning, fan-out, retrieval skip, and draft nodes."""

from agentic_rag.graph import build_graph, thread_config
from agentic_rag.memory import clear_memory_store, load_memory, save_memory
from agentic_rag.nodes import fan_out_retry_workers, fan_out_workers, route_after_worker


def setup_function():
    clear_memory_store()


def test_fan_out_caps_workers_at_five():
    plan = {
        "rationale": "split",
        "sub_questions": [
            {"id": f"q{i}", "question": f"Question {i}?", "priority": i, "preferred_sources": []}
            for i in range(1, 8)
        ],
    }
    sends = fan_out_workers({"plan": plan})
    assert len(sends) == 5
    assert [send.node for send in sends] == ["worker"] * 5


def test_general_knowledge_skips_retrieval():
    route = route_after_worker({"source_decision": {"source": "general_knowledge"}})
    assert route == "draft_llm"


def test_indexed_source_goes_to_retrieval():
    route = route_after_worker({"source_decision": {"source": "vector_index"}})
    assert route == "retrieval_node"


def test_gmail_source_goes_to_query_planner():
    route = route_after_worker({"source_decision": {"source": "gmail"}})
    assert route == "query_planner_llm"


def test_calendar_source_goes_to_query_planner():
    route = route_after_worker({"source_decision": {"source": "calendar"}})
    assert route == "query_planner_llm"


def test_graph_runs_parallel_workers_with_stubs(monkeypatch):
    def fake_planning(state):
        return {
            "plan": {
                "rationale": "project summary",
                "sub_questions": [
                    {
                        "id": "q1",
                        "question": "What are the project goals?",
                        "priority": 1,
                        "preferred_sources": ["gmail"],
                    },
                    {
                        "id": "q2",
                        "question": "What is 2 + 2?",
                        "priority": 2,
                        "preferred_sources": ["general_knowledge"],
                    },
                ],
            }
        }

    def fake_worker(state):
        source = "general_knowledge" if "2 + 2" in state["sub_question"] else "gmail"
        return {
            "source_decision": {
                "worker_id": state["worker_id"],
                "source": source,
                "query": state["sub_question"],
                "filters": {},
                "top_k": 3,
            }
        }

    def fake_draft(prompt: str) -> dict:
        question = prompt.split("Sub-question: ", 1)[1].splitlines()[0]
        return {
            "worker_id": "",
            "sub_question": question,
            "answer": f"draft::{question}",
            "claims": [{"text": f"draft::{question}", "evidence_ids": []}],
            "insufficient_evidence": False,
        }

    def fake_summarizer(prompt: str) -> dict:
        return {
            "summary": "Project X summary from worker drafts.",
            "claims": [{"text": "Project X summary from worker drafts.", "evidence_ids": ["q1-stub-1"]}],
            "citations": [
                {
                    "marker": "[1]",
                    "evidence_id": "q1-stub-1",
                    "source": "gmail",
                    "fetched_at": "2026-12-24T00:00:00+00:00",
                }
            ],
            "missing_sub_questions": [],
            "memory_facts": [
                {
                    "user_id": "",
                    "key": "Project X",
                    "value": "summary drafted from worker results",
                    "source": "gmail",
                    "confidence": 0.8,
                    "updated_at": "2026-12-24T00:00:00+00:00",
                }
            ],
        }

    def fake_judge(prompt: str) -> dict:
        return {
            "passed": True,
            "freshness_ok": True,
            "correctness_ok": True,
            "citations_ok": True,
            "completeness_ok": True,
            "failed_checks": [],
            "retry_target": "none",
            "retry_worker_ids": [],
            "feedback": "ok",
        }

    def fake_fetch(source: str, **kwargs):
        return {
            "source": source,
            "url": "http://localhost:8000/mcp",
            "tool_name": "search_mail",
            "tools": ["search_mail"],
            "args": {"query": kwargs.get("query", "")},
            "evidence": [
                {
                    "evidence_id": "gmail:msg-1",
                    "worker_id": kwargs["worker_id"],
                    "source": source,
                    "snippet": "Acme recruiter replied.",
                    "fetched_at": "2026-12-25T00:00:00+00:00",
                }
            ],
            "status": "ok",
            "fetched_at": "2026-12-25T00:00:00+00:00",
        }

    def fake_query_planner(state):
        return {
            "query_plan": {
                "tool_name": "search_threads",
                "arguments": {"query": "Acme recruiter", "pageSize": 3},
            }
        }

    monkeypatch.setattr("agentic_rag.nodes.llm_planning_node", fake_planning)
    monkeypatch.setattr("agentic_rag.nodes.worker_llm", fake_worker)
    monkeypatch.setattr("agentic_rag.nodes.query_planner_llm", fake_query_planner)
    monkeypatch.setattr("agentic_rag.nodes.draft_model", fake_draft)
    monkeypatch.setattr("agentic_rag.nodes.summarizer_model", fake_summarizer)
    monkeypatch.setattr("agentic_rag.nodes.judge_model", fake_judge)
    monkeypatch.setattr("agentic_rag.nodes.fetch_mcp", fake_fetch)

    app = build_graph()
    result = app.invoke(
        {
            "messages": [],
            "user_query": "Summarize Project X",
            "user_id": "user-1",
            "accepted": False,
            "attempts": 0,
            "worker_results": {},
        },
        thread_config("thread-1"),
    )

    assert set(result["worker_results"]) == {"q1", "q2"}
    assert result["worker_results"]["q1"]["source"] == "gmail"
    assert result["worker_results"]["q1"]["tool_call"]["worked"] is True
    assert result["worker_results"]["q1"]["evidence"]
    assert result["worker_results"]["q2"]["source"] == "general_knowledge"
    assert result["worker_results"]["q2"]["evidence"] == []
    assert result["worker_results"]["q1"]["draft"]["answer"].startswith("draft::")
    assert result["worker_results"]["q2"]["draft"]["answer"].startswith("draft::")
    assert result["combined_draft"]["summary"] == "Project X summary from worker drafts."
    assert result["combined_draft"]["memory_facts"][0]["key"] == "Project X"
    assert result["combined_draft"]["memory_facts"][0]["user_id"] == "user-1"
    assert result["judge_result"]["passed"] is True
    assert result["accepted"] is True
    assert result["final_answer"]["text"] == "Project X summary from worker drafts."
    assert result["long_term_memory"][0]["key"] == "Project X"
    assert result["long_term_memory"][0]["user_id"] == "user-1"
    assert load_memory("user-1")[0]["key"] == "Project X"


def test_planning_prompt_includes_long_term_memory(monkeypatch):
    captured = {}

    def fake_planning(prompt: str) -> dict:
        captured["prompt"] = prompt
        return {
            "rationale": "use memory",
            "sub_questions": [
                {
                    "id": "q1",
                    "question": "What is the status of Project X?",
                    "priority": 1,
                    "preferred_sources": ["calendar"],
                }
            ],
        }

    monkeypatch.setattr("agentic_rag.nodes.planning_llm", fake_planning)
    from agentic_rag.nodes import llm_planning_node

    llm_planning_node(
        {
            "user_query": "Summarize Project X",
            "user_id": "user-1",
            "long_term_memory": [
                {
                    "user_id": "user-1",
                    "key": "Project X",
                    "value": "high priority",
                    "source": "memory",
                    "confidence": 0.9,
                    "updated_at": "2026-12-24",
                },
                {
                    "user_id": "user-2",
                    "key": "Other user fact",
                    "value": "should not load",
                    "source": "memory",
                    "confidence": 0.9,
                    "updated_at": "2026-12-24",
                },
            ],
        }
    )

    assert "Project X: high priority" in captured["prompt"]
    assert "Other user fact" not in captured["prompt"]
    assert "user-1" in captured["prompt"]
    assert "Summarize Project X" in captured["prompt"]


def test_planning_prompt_includes_thread_messages(monkeypatch):
    captured = {}

    def fake_planning(prompt: str) -> dict:
        captured["prompt"] = prompt
        return {"rationale": "follow up", "sub_questions": []}

    monkeypatch.setattr("agentic_rag.nodes.planning_llm", fake_planning)
    from agentic_rag.nodes import llm_planning_node

    llm_planning_node(
        {
            "user_query": "Who owns it?",
            "user_id": "user-1",
            "messages": [
                {"role": "user", "content": "What is Project X?"},
                {"role": "assistant", "content": "Project X is the migration."},
            ],
        }
    )

    assert "What is Project X?" in captured["prompt"]
    assert "Project X is the migration." in captured["prompt"]
    assert "Who owns it?" in captured["prompt"]


def test_summarization_prompt_asks_for_memory_facts(monkeypatch):
    captured = {}

    def fake_summarizer(prompt: str) -> dict:
        captured["prompt"] = prompt
        return {
            "summary": "Project X is high priority.",
            "claims": [],
            "citations": [],
            "missing_sub_questions": [],
            "memory_facts": [],
        }

    monkeypatch.setattr("agentic_rag.nodes.summarizer_model", fake_summarizer)
    from agentic_rag.nodes import summarization_node

    summarization_node(
        {
            "user_query": "Summarize Project X",
            "plan": {
                "rationale": "split",
                "sub_questions": [
                    {
                        "id": "q1",
                        "question": "What is the status of Project X?",
                        "priority": 1,
                        "preferred_sources": ["calendar"],
                    }
                ],
            },
            "worker_results": {},
        }
    )

    assert "memory_facts" in captured["prompt"]
    assert "durable facts" in captured["prompt"]


def test_reject_path_ends_without_final_answer(monkeypatch):
    from agentic_rag.nodes import judge_node, reject_node, route_after_judge, route_after_reject

    def fake_judge(prompt: str) -> dict:
        return {
            "passed": False,
            "freshness_ok": False,
            "correctness_ok": True,
            "citations_ok": True,
            "completeness_ok": True,
            "failed_checks": ["freshness"],
            "retry_target": "refetch",
            "retry_worker_ids": ["q1"],
            "feedback": "stale evidence",
        }

    monkeypatch.setattr("agentic_rag.nodes.judge_model", fake_judge)
    judged = judge_node(
        {
            "user_query": "Summarize Project X",
            "plan": {"rationale": "split", "sub_questions": []},
            "combined_draft": {
                "summary": "draft",
                "claims": [],
                "citations": [],
                "missing_sub_questions": [],
                "memory_facts": [],
            },
            "worker_results": {},
        }
    )
    assert judged["accepted"] is False
    assert route_after_judge(judged) == "reject_node"
    rejected = reject_node(
        {
            **judged,
            "attempts": 0,
            "max_attempts": 3,
            "worker_results": {
                "q1": {
                    "id": "q1",
                    "sub_question": "What are the project goals?",
                    "source": "gmail",
                    "status": "ok",
                    "response": "old",
                    "tool_call": {"name": "gmail", "args": {}, "worked": True},
                    "evidence": [],
                }
            },
        }
    )
    assert rejected["accepted"] is False
    assert rejected["attempts"] == 1
    assert rejected["judge_feedback"] == "stale evidence"
    assert rejected["worker_results"]["q1"]["status"] == "error"
    assert rejected["combined_draft"] is None
    assert "long_term_memory" not in rejected
    assert route_after_reject({**judged, **rejected, "plan": {"sub_questions": []}}) != "accept_node"


def test_planning_loads_memory_for_user_id(monkeypatch):
    captured = {}
    save_memory(
        "user-1",
        [
            {
                "user_id": "user-1",
                "key": "Project X",
                "value": "owned by user 1",
                "source": "memory",
                "confidence": 0.9,
                "updated_at": "2026-12-24",
            }
        ],
    )
    save_memory(
        "user-2",
        [
            {
                "user_id": "user-2",
                "key": "Project Y",
                "value": "owned by user 2",
                "source": "memory",
                "confidence": 0.9,
                "updated_at": "2026-12-24",
            }
        ],
    )

    def fake_planning(prompt: str) -> dict:
        captured["prompt"] = prompt
        return {"rationale": "use memory", "sub_questions": []}

    monkeypatch.setattr("agentic_rag.nodes.planning_llm", fake_planning)
    from agentic_rag.nodes import llm_planning_node

    result = llm_planning_node({"user_query": "Summarize Project X", "user_id": "user-1"})

    assert "owned by user 1" in captured["prompt"]
    assert "owned by user 2" not in captured["prompt"]
    assert result["long_term_memory"][0]["user_id"] == "user-1"


def test_replan_clears_run_state_and_keeps_feedback():
    from agentic_rag.nodes import reject_node, route_after_reject
    from agentic_rag.state import merge_worker_results

    rejected = reject_node(
        {
            "attempts": 0,
            "max_attempts": 3,
            "judge_result": {
                "passed": False,
                "freshness_ok": True,
                "correctness_ok": False,
                "citations_ok": True,
                "completeness_ok": False,
                "failed_checks": ["correctness"],
                "retry_target": "replan",
                "retry_worker_ids": [],
                "feedback": "wrong split",
            },
            "worker_results": {"q1": {"id": "q1"}},
            "combined_draft": {"summary": "old"},
        }
    )
    cleared = merge_worker_results({"q1": {"id": "q1"}}, rejected["worker_results"])
    assert rejected["plan"] is None
    assert rejected["combined_draft"] is None
    assert rejected["judge_result"] is None
    assert rejected["judge_feedback"] == "wrong split"
    assert cleared == {}
    assert route_after_reject(rejected) == "llm_planning_node"


def test_refetch_fans_out_only_error_workers():
    sends = fan_out_retry_workers(
        {
            "judge_feedback": "stale evidence",
            "retry_worker_ids": ["q1"],
            "plan": {
                "rationale": "split",
                "sub_questions": [
                    {
                        "id": "q1",
                        "question": "What are the project goals?",
                        "priority": 1,
                        "preferred_sources": ["gmail"],
                    },
                    {
                        "id": "q2",
                        "question": "What is 2 + 2?",
                        "priority": 2,
                        "preferred_sources": ["general_knowledge"],
                    },
                ],
            },
            "worker_results": {
                "q1": {
                    "id": "q1",
                    "sub_question": "What are the project goals?",
                    "source": "gmail",
                    "status": "error",
                    "response": "old",
                    "tool_call": {"name": "gmail", "args": {}, "worked": False},
                    "evidence": [],
                },
                "q2": {
                    "id": "q2",
                    "sub_question": "What is 2 + 2?",
                    "source": "general_knowledge",
                    "status": "ok",
                    "response": "4",
                    "tool_call": {"name": "general_knowledge", "args": {}, "worked": True},
                    "evidence": [],
                },
            },
        }
    )
    assert len(sends) == 1
    assert sends[0].node == "worker"
    assert sends[0].arg["worker_id"] == "q1"
    assert sends[0].arg["status"] == "error"


def test_regenerate_clears_combined_draft_and_returns_to_summarization():
    from agentic_rag.nodes import reject_node, route_after_reject

    rejected = reject_node(
        {
            "attempts": 0,
            "max_attempts": 3,
            "judge_result": {
                "passed": False,
                "freshness_ok": True,
                "correctness_ok": True,
                "citations_ok": False,
                "completeness_ok": True,
                "failed_checks": ["citations"],
                "retry_target": "regenerate",
                "retry_worker_ids": [],
                "feedback": "missing citation",
            },
            "combined_draft": {"summary": "old"},
            "worker_results": {"q1": {"id": "q1", "status": "ok"}},
        }
    )
    assert rejected["combined_draft"] is None
    assert rejected["judge_feedback"] == "missing citation"
    assert route_after_reject(rejected) == "summarization_node"


def test_retry_stops_at_max_attempts():
    from langgraph.graph import END

    from agentic_rag.nodes import reject_node, route_after_reject

    rejected = reject_node(
        {
            "attempts": 2,
            "max_attempts": 3,
            "judge_result": {
                "passed": False,
                "freshness_ok": False,
                "correctness_ok": True,
                "citations_ok": True,
                "completeness_ok": True,
                "failed_checks": ["freshness"],
                "retry_target": "refetch",
                "retry_worker_ids": ["q1"],
                "feedback": "still stale",
            },
        }
    )
    assert rejected["attempts"] == 3
    assert route_after_reject(rejected) == END


def test_checkpointer_keeps_thread_messages(monkeypatch):
    def fake_planning(state):
        return {
            "plan": {
                "rationale": "follow up",
                "sub_questions": [
                    {
                        "id": "q1",
                        "question": state.get("user_query") or "Question?",
                        "priority": 1,
                        "preferred_sources": ["general_knowledge"],
                    }
                ],
            }
        }

    def fake_worker(state):
        return {
            "source_decision": {
                "worker_id": state["worker_id"],
                "source": "general_knowledge",
                "query": state["sub_question"],
                "filters": {},
                "top_k": 3,
            }
        }

    def fake_draft(prompt: str) -> dict:
        question = prompt.split("Sub-question: ", 1)[1].splitlines()[0]
        return {
            "worker_id": "",
            "sub_question": question,
            "answer": f"draft::{question}",
            "claims": [],
            "insufficient_evidence": False,
        }

    def fake_summarizer(prompt: str) -> dict:
        return {
            "summary": "thread answer",
            "claims": [],
            "citations": [],
            "missing_sub_questions": [],
            "memory_facts": [],
        }

    def fake_judge(prompt: str) -> dict:
        return {
            "passed": True,
            "freshness_ok": True,
            "correctness_ok": True,
            "citations_ok": True,
            "completeness_ok": True,
            "failed_checks": [],
            "retry_target": "none",
            "retry_worker_ids": [],
            "feedback": "ok",
        }

    monkeypatch.setattr("agentic_rag.nodes.llm_planning_node", fake_planning)
    monkeypatch.setattr("agentic_rag.nodes.worker_llm", fake_worker)
    monkeypatch.setattr("agentic_rag.nodes.draft_model", fake_draft)
    monkeypatch.setattr("agentic_rag.nodes.summarizer_model", fake_summarizer)
    monkeypatch.setattr("agentic_rag.nodes.judge_model", fake_judge)

    app = build_graph()
    first = {
        "messages": [],
        "user_query": "What is Project X?",
        "user_id": "user-1",
        "thread_id": "thread-keep",
        "accepted": False,
        "attempts": 0,
        "worker_results": {},
    }
    app.invoke(first, thread_config("thread-keep"))
    app.invoke(
        {**first, "user_query": "Who owns it?"},
        thread_config("thread-keep"),
    )
    saved = app.get_state(thread_config("thread-keep")).values
    contents = [
        message["content"] if isinstance(message, dict) else message.content
        for message in saved["messages"]
    ]
    assert "What is Project X?" in contents
    assert "Who owns it?" in contents
    assert saved["attempts"] == 0
    assert saved["accepted"] is True

    other = app.get_state(thread_config("thread-other")).values
    assert not other


def test_invoke_graph_runs_with_thread_config(monkeypatch):
    from agentic_rag.run import invoke_graph

    def fake_planning(state):
        return {
            "plan": {
                "rationale": "invoke",
                "sub_questions": [
                    {
                        "id": "q1",
                        "question": state.get("user_query") or "Question?",
                        "priority": 1,
                        "preferred_sources": ["general_knowledge"],
                    }
                ],
            }
        }

    def fake_worker(state):
        return {
            "source_decision": {
                "worker_id": state["worker_id"],
                "source": "general_knowledge",
                "query": state["sub_question"],
                "filters": {},
                "top_k": 3,
            }
        }

    def fake_draft(prompt: str) -> dict:
        question = prompt.split("Sub-question: ", 1)[1].splitlines()[0]
        return {
            "worker_id": "",
            "sub_question": question,
            "answer": f"draft::{question}",
            "claims": [],
            "insufficient_evidence": False,
        }

    def fake_summarizer(prompt: str) -> dict:
        return {
            "summary": "invoked answer",
            "claims": [],
            "citations": [],
            "missing_sub_questions": [],
            "memory_facts": [],
        }

    def fake_judge(prompt: str) -> dict:
        return {
            "passed": True,
            "freshness_ok": True,
            "correctness_ok": True,
            "citations_ok": True,
            "completeness_ok": True,
            "failed_checks": [],
            "retry_target": "none",
            "retry_worker_ids": [],
            "feedback": "ok",
        }

    monkeypatch.setattr("agentic_rag.nodes.llm_planning_node", fake_planning)
    monkeypatch.setattr("agentic_rag.nodes.worker_llm", fake_worker)
    monkeypatch.setattr("agentic_rag.nodes.draft_model", fake_draft)
    monkeypatch.setattr("agentic_rag.nodes.summarizer_model", fake_summarizer)
    monkeypatch.setattr("agentic_rag.nodes.judge_model", fake_judge)

    app = build_graph()
    result = invoke_graph(
        "What is 2 + 2?",
        user_id="user-1",
        thread_id="thread-invoke",
        app=app,
    )

    assert result["accepted"] is True
    assert result["final_answer"]["text"] == "invoked answer"
    saved = app.get_state(thread_config("thread-invoke")).values
    assert saved["user_query"] == "What is 2 + 2?"
    assert saved["thread_id"] == "thread-invoke"
