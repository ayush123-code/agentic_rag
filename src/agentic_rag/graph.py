"""Parent and worker LangGraph structure through judge and final answer."""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agentic_rag import nodes
from agentic_rag.state import ParentState, WorkerState


def thread_config(thread_id: str) -> dict:
    """Build the invoke config that keys short-term memory by thread."""
    return {"configurable": {"thread_id": thread_id}}


def build_worker_graph():
    """Build one worker branch: choose source, maybe retrieve, then draft."""
    worker = StateGraph(WorkerState)
    worker.add_node("worker_llm", nodes.worker_llm)
    worker.add_node("query_planner_llm", nodes.query_planner_llm)
    worker.add_node("retrieval_node", nodes.retrieval_node)
    worker.add_node("draft_llm", nodes.draft_llm)
    worker.add_edge(START, "worker_llm")
    worker.add_conditional_edges("worker_llm", nodes.route_after_worker)
    worker.add_edge("query_planner_llm", "retrieval_node")
    worker.add_edge("retrieval_node", "draft_llm")
    worker.add_edge("draft_llm", END)
    return worker.compile()


def build_graph(checkpointer=None):
    """Build the parent graph through summarization, judging, and accept/reject."""
    worker_graph = build_worker_graph()

    parent = StateGraph(ParentState)
    parent.add_node("prepare_turn_node", nodes.prepare_turn_node)
    parent.add_node("llm_planning_node", nodes.llm_planning_node)
    parent.add_node("worker", worker_graph)
    parent.add_node("summarization_node", nodes.summarization_node)
    parent.add_node("judge_node", nodes.judge_node)
    parent.add_node("accept_node", nodes.accept_node)
    parent.add_node("reject_node", nodes.reject_node)
    parent.add_edge(START, "prepare_turn_node")
    parent.add_edge("prepare_turn_node", "llm_planning_node")
    parent.add_conditional_edges("llm_planning_node", nodes.fan_out_workers)
    parent.add_edge("worker", "summarization_node")
    parent.add_edge("summarization_node", "judge_node")
    parent.add_conditional_edges("judge_node", nodes.route_after_judge)
    parent.add_conditional_edges("reject_node", nodes.route_after_reject)
    parent.add_edge("accept_node", END)
    return parent.compile(checkpointer=checkpointer or InMemorySaver())


graph = build_graph()
