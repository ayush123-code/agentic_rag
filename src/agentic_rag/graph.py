"""Parent and worker LangGraph structure through draft generation."""

from langgraph.graph import END, START, StateGraph

from agentic_rag import nodes
from agentic_rag.state import ParentState, WorkerState


def build_worker_graph():
    """Build one worker branch: choose source, maybe retrieve, then draft."""
    worker = StateGraph(WorkerState)
    worker.add_node("worker_llm", nodes.worker_llm)
    worker.add_node("retrieval_node", nodes.retrieval_node)
    worker.add_node("draft_llm", nodes.draft_llm)
    worker.add_edge(START, "worker_llm")
    worker.add_conditional_edges("worker_llm", nodes.route_after_worker)
    worker.add_edge("retrieval_node", "draft_llm")
    worker.add_edge("draft_llm", END)
    return worker.compile()


def build_graph():
    """Build the parent graph through parallel worker drafts."""
    worker_graph = build_worker_graph()

    parent = StateGraph(ParentState)
    parent.add_node("llm_planning_node", nodes.llm_planning_node)
    parent.add_node("worker", worker_graph)
    parent.add_edge(START, "llm_planning_node")
    parent.add_conditional_edges("llm_planning_node", nodes.fan_out_workers)
    parent.add_edge("worker", END)
    return parent.compile()


graph = build_graph()
