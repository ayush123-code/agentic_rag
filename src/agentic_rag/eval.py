"""LangSmith evaluation helpers for the job-hunt graph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from langsmith import Client

from agentic_rag.models import eval_judge_model
from agentic_rag.run import invoke_graph

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = REPO_ROOT / "evals" / "job_hunt.jsonl"
DEFAULT_DATASET_NAME = "job-hunt-eval"
EVAL_JUDGE_PROMPT = """You are an offline evaluation judge for a job-hunt assistant.
Score the answer against the question, retrieved evidence, and expected facts.
Rules:
- Use only the provided answer, evidence, and expected facts.
- Pass only when the answer covers the expected facts and does not invent unsupported claims.
- Give a score from 0 to 1.
- Write short feedback that names any missing or unsupported facts.
"""


def load_examples(path: Path | None = None) -> list[dict[str, Any]]:
    """Load evaluation examples from a JSONL file."""
    dataset_path = path or DEFAULT_DATASET_PATH
    examples: list[dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            examples.append(json.loads(stripped))
    return examples


def langsmith_examples(path: Path | None = None) -> list[dict[str, Any]]:
    """Convert local examples into LangSmith uploads with UUID-safe fields."""
    uploaded: list[dict[str, Any]] = []
    for example in load_examples(path):
        metadata = dict(example.get("metadata") or {})
        example_id = example.get("id")
        if example_id:
            metadata["example_id"] = example_id
        uploaded.append(
            {
                "inputs": example.get("inputs") or {},
                "reference_outputs": example.get("reference_outputs") or {},
                "metadata": metadata,
            }
        )
    return uploaded


def run_job_hunt(inputs: dict[str, Any]) -> dict[str, Any]:
    """Run one evaluation question through the graph and return scored fields."""
    question = str(inputs.get("question") or "")
    thread_id = str(inputs.get("thread_id") or f"eval-{abs(hash(question))}")
    result = invoke_graph(
        question,
        user_id=str(inputs.get("user_id") or "eval-user"),
        thread_id=thread_id,
        max_attempts=2,
    )
    workers = result.get("worker_results") or {}
    evidence_ids: list[str] = []
    evidence_text: list[str] = []
    sources: list[str] = []
    tools: list[str] = []
    for item in workers.values():
        sources.append(str(item.get("source") or ""))
        tools.append(str((item.get("tool_call") or {}).get("name") or ""))
        for evidence in item.get("evidence") or []:
            evidence_ids.append(str(evidence.get("evidence_id") or ""))
            evidence_text.append(
                " | ".join(
                    part
                    for part in (
                        evidence.get("title") or "",
                        evidence.get("source_updated_at") or "",
                        evidence.get("snippet") or "",
                    )
                    if part
                )
            )
    final_answer = result.get("final_answer") or {}
    return {
        "answer": final_answer.get("text") or "",
        "accepted": bool(result.get("accepted")),
        "attempts": result.get("attempts"),
        "sources": sources,
        "tools": tools,
        "evidence_ids": evidence_ids,
        "evidence_text": evidence_text,
        "citations": final_answer.get("citations") or [],
    }


def source_accuracy(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Score whether the graph used every expected source."""
    expected = set(reference_outputs.get("expected_sources") or [])
    actual = {source for source in (outputs.get("sources") or []) if source}
    return {"key": "source_accuracy", "score": expected.issubset(actual)}


def tool_accuracy(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Score whether the expected MCP tool was used when one is labeled."""
    expected = reference_outputs.get("expected_tool")
    if not expected:
        return {"key": "tool_accuracy", "score": True}
    return {"key": "tool_accuracy", "score": expected in (outputs.get("tools") or [])}


def retrieval_hit(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Score whether evidence was retrieved when the example requires it."""
    must_retrieve = bool(reference_outputs.get("must_retrieve"))
    has_evidence = bool(outputs.get("evidence_ids"))
    return {"key": "retrieval_hit", "score": (not must_retrieve) or has_evidence}


def fact_recall(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Score the fraction of expected facts present in the answer."""
    answer = str(outputs.get("answer") or "").lower()
    facts = list(reference_outputs.get("expected_facts") or [])
    if not facts:
        return {"key": "fact_recall", "score": 1.0}
    hits = sum(1 for fact in facts if str(fact).lower() in answer)
    return {"key": "fact_recall", "score": hits / len(facts)}


def hallucination_check(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Score whether forbidden claims are absent from the answer."""
    answer = str(outputs.get("answer") or "").lower()
    forbidden = list(reference_outputs.get("forbidden_facts") or [])
    found = [fact for fact in forbidden if str(fact).lower() in answer]
    return {"key": "no_hallucination", "score": not found}


def citation_validity(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Score whether citations point at retrieved evidence."""
    evidence_ids = set(outputs.get("evidence_ids") or [])
    citations = list(outputs.get("citations") or [])
    if not citations:
        return {"key": "citation_validity", "score": not evidence_ids}
    ok = all(item.get("evidence_id") in evidence_ids for item in citations)
    return {"key": "citation_validity", "score": ok}


CODE_EVALUATORS = [
    source_accuracy,
    tool_accuracy,
    retrieval_hit,
    fact_recall,
    hallucination_check,
    citation_validity,
]


def llm_answer_quality(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Score answer quality with a separate structured LLM judge."""
    prompt = (
        f"{EVAL_JUDGE_PROMPT}\n\n"
        f"Question:\n{inputs.get('question') or ''}\n\n"
        f"Answer:\n{outputs.get('answer') or ''}\n\n"
        f"Evidence:\n{chr(10).join(outputs.get('evidence_text') or []) or 'None'}\n\n"
        f"Expected facts:\n{reference_outputs.get('expected_facts') or []}\n\n"
        f"Forbidden facts:\n{reference_outputs.get('forbidden_facts') or []}"
    )
    judged = eval_judge_model(prompt)
    return {
        "key": "llm_answer_quality",
        "score": float(judged.get("score") or 0),
        "comment": judged.get("feedback") or "",
    }


LLM_EVALUATORS = [llm_answer_quality]


def upload_dataset(
    *,
    path: Path | None = None,
    dataset_name: str = DEFAULT_DATASET_NAME,
) -> str:
    """Create or reuse the LangSmith dataset and upload local examples."""
    client = Client()
    if client.has_dataset(dataset_name=dataset_name):
        dataset = client.read_dataset(dataset_name=dataset_name)
    else:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Job-hunt assistant questions with expected sources and facts.",
        )
    client.create_examples(dataset_id=dataset.id, examples=langsmith_examples(path))
    return dataset.name


def run_evaluation(
    *,
    dataset_name: str = DEFAULT_DATASET_NAME,
    experiment_prefix: str = "job-hunt-baseline",
) -> Any:
    """Run the LangSmith experiment with code evaluators and the LLM judge."""
    client = Client()
    return client.evaluate(
        run_job_hunt,
        data=dataset_name,
        evaluators=[*CODE_EVALUATORS, *LLM_EVALUATORS],
        experiment_prefix=experiment_prefix,
        max_concurrency=1,
        metadata={"models": ["openai:gpt-6-luna"]},
    )


def main(argv: list[str] | None = None) -> int:
    """Upload the eval dataset or run the LangSmith experiment."""
    parser = argparse.ArgumentParser(description="Evaluate the job-hunt graph with LangSmith.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--experiment-prefix", default="job-hunt-baseline")
    args = parser.parse_args(argv)

    if args.upload:
        name = upload_dataset(path=args.path, dataset_name=args.dataset)
        print(f"Uploaded dataset {name}")
    if args.run:
        run_evaluation(dataset_name=args.dataset, experiment_prefix=args.experiment_prefix)
        print(f"Started experiment on {args.dataset}")
    if not args.upload and not args.run:
        parser.error("pass --upload, --run, or both")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
