"""Structure tests for planning, fan-out, retrieval skip, and draft nodes."""

from agentic_rag.graph import build_graph
from agentic_rag.nodes import fan_out_workers, route_after_worker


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

    monkeypatch.setattr("agentic_rag.nodes.llm_planning_node", fake_planning)
    monkeypatch.setattr("agentic_rag.nodes.worker_llm", fake_worker)
    monkeypatch.setattr("agentic_rag.nodes.draft_model", fake_draft)

    app = build_graph()
    result = app.invoke(
        {
            "messages": [],
            "user_query": "Summarize Project X",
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
            "long_term_memory": [
                {
                    "key": "Project X",
                    "value": "high priority",
                    "source": "memory",
                    "confidence": 0.9,
                    "updated_at": "2026-12-24",
                }
            ],
        }
    )

    assert "Project X: high priority" in captured["prompt"]
    assert "Summarize Project X" in captured["prompt"]
