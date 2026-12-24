"""Structure tests for planning, fan-out, retrieval skip, and draft nodes."""

from agentic_rag.graph import build_graph
from agentic_rag.memory import clear_memory_store, load_memory, save_memory
from agentic_rag.nodes import fan_out_workers, route_after_worker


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
                        "preferred_sources": ["notion"],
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
        source = "general_knowledge" if "2 + 2" in state["sub_question"] else "notion"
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
                    "source": "notion",
                    "fetched_at": "2026-12-24T00:00:00+00:00",
                }
            ],
            "missing_sub_questions": [],
            "memory_facts": [
                {
                    "user_id": "",
                    "key": "Project X",
                    "value": "summary drafted from worker results",
                    "source": "notion",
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

    monkeypatch.setattr("agentic_rag.nodes.llm_planning_node", fake_planning)
    monkeypatch.setattr("agentic_rag.nodes.worker_llm", fake_worker)
    monkeypatch.setattr("agentic_rag.nodes.draft_model", fake_draft)
    monkeypatch.setattr("agentic_rag.nodes.summarizer_model", fake_summarizer)
    monkeypatch.setattr("agentic_rag.nodes.judge_model", fake_judge)

    app = build_graph()
    result = app.invoke(
        {
            "messages": [],
            "user_query": "Summarize Project X",
            "user_id": "user-1",
            "accepted": False,
            "attempts": 0,
            "worker_results": {},
        }
    )

    assert set(result["worker_results"]) == {"q1", "q2"}
    assert result["worker_results"]["q1"]["source"] == "notion"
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
                    "preferred_sources": ["jira"],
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
                        "preferred_sources": ["jira"],
                    }
                ],
            },
            "worker_results": {},
        }
    )

    assert "memory_facts" in captured["prompt"]
    assert "durable facts" in captured["prompt"]


def test_reject_path_ends_without_final_answer(monkeypatch):
    from agentic_rag.nodes import judge_node, reject_node, route_after_judge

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
    rejected = reject_node(judged)
    assert rejected["accepted"] is False
    assert "final_answer" not in rejected
    assert "long_term_memory" not in rejected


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
