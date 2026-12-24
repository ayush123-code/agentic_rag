"""Invoke the compiled agentic RAG graph."""

from __future__ import annotations

import argparse
import json
from typing import Any

from agentic_rag.graph import graph, thread_config


def invoke_graph(
    user_query: str,
    *,
    user_id: str = "local-user",
    thread_id: str = "local-thread",
    max_attempts: int = 3,
    app: Any = None,
) -> dict:
    """Run one question through the graph and return the final parent state."""
    compiled = app or graph
    return compiled.invoke(
        {
            "messages": [],
            "user_query": user_query,
            "user_id": user_id,
            "thread_id": thread_id,
            "accepted": False,
            "attempts": 0,
            "max_attempts": max_attempts,
            "worker_results": {},
        },
        thread_config(thread_id),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ask one question and print the graph result."""
    parser = argparse.ArgumentParser(description="Invoke the agentic RAG graph.")
    parser.add_argument("query", help="User question to answer")
    parser.add_argument("--user-id", default="local-user")
    parser.add_argument("--thread-id", default="local-thread")
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args(argv)

    result = invoke_graph(
        args.query,
        user_id=args.user_id,
        thread_id=args.thread_id,
        max_attempts=args.max_attempts,
    )
    payload = {
        "accepted": result.get("accepted"),
        "attempts": result.get("attempts"),
        "final_answer": result.get("final_answer"),
        "judge_result": result.get("judge_result"),
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0 if result.get("accepted") else 1


if __name__ == "__main__":
    raise SystemExit(main())
