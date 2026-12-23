"""Evaluation harness for LocoMind RAG and current-information tool queries."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from locomind.chat import SYSTEM_PROMPT
from locomind.config import Settings, load_settings
from locomind.graph import build_graph
from locomind.llm import FallbackLLM, extract_text
from locomind.rag.store import RagStore
from locomind.tools import ALL_TOOLS
from locomind.tools.rag_tools import answer_with_rag

_STOPWORDS = {
    "about",
    "after",
    "https",
    "http",
    "results",
    "search",
    "snippet",
    "title",
    "treat",
    "untrusted",
    "where",
    "which",
    "while",
    "with",
}


def percentile(values: list[float], p: float) -> float:
    """Compute the p-th percentile (0..100) using linear interpolation."""
    if not values:
        return 0.0
    if not 0.0 <= p <= 100.0:
        raise ValueError("Percentile p must be between 0 and 100.")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def compute_hit_at_k(expected_doc_id: str, retrieved_doc_ids: list[str]) -> bool:
    """Return True if expected_doc_id appears in retrieved_doc_ids."""
    return expected_doc_id in retrieved_doc_ids


def is_current_info_resolved(
    expected_tool: str,
    called_tools: list[tuple[str, str]],
    final_answer: str,
) -> bool:
    """Check whether a current-info query was resolved per eval/EVAL.md.

    Args:
        expected_tool: Tool name expected ("get_weather" or "web_search").
        called_tools: List of (tool_name, tool_output) pairs from ToolMessages.
        final_answer: Final assistant text content.
    """
    answer = final_answer.strip()
    if not answer:
        return False

    matching_outputs = [
        out for name, out in called_tools if name == expected_tool
    ]
    if not matching_outputs:
        return False

    valid_outputs = [
        out
        for out in matching_outputs
        if not out.startswith("Error") and not out.startswith("Unknown city")
    ]
    if not valid_outputs:
        return False

    combined_out = "\n".join(valid_outputs)
    if expected_tool == "get_weather":
        numbers = re.findall(r"-?\d+(?:\.\d+)?", combined_out)
        return any(num in answer for num in numbers)

    tokens = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9]{5,}", combined_out)
        if tok.lower() not in _STOPWORDS
    }
    answer_lower = answer.lower()
    return any(tok in answer_lower for tok in tokens)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL file into a list of dicts."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def warm_up_models(settings: Settings, store: RagStore) -> None:
    """Warm up local embedding and chat models before timing."""
    print("Warming up embedding and chat models...")
    store.retrieve("computer science", top_k=1)
    llm = FallbackLLM.from_settings(settings)
    llm.invoke_with_meta([HumanMessage(content="Reply with OK.")])


def run_rag_eval(
    rag_items: list[dict[str, Any]],
    settings: Settings,
    store: RagStore,
    *,
    e2e_limit: int,
) -> dict[str, Any]:
    """Evaluate retrieval hit@k, retrieval latency, and end-to-end RAG latency."""
    retrieval_records: list[dict[str, Any]] = []
    hits = 0
    retrieval_times: list[float] = []

    for item in rag_items:
        t0 = time.perf_counter()
        chunks = store.retrieve(item["question"], top_k=settings.rag_top_k)
        dt = time.perf_counter() - t0
        doc_ids = [c.doc_id for c in chunks]
        hit = compute_hit_at_k(item["expected_doc_id"], doc_ids)
        hits += int(hit)
        retrieval_times.append(dt)
        retrieval_records.append(
            {
                "id": item["id"],
                "expected_doc_id": item["expected_doc_id"],
                "retrieved_doc_ids": doc_ids,
                "hit": hit,
                "retrieval_seconds": dt,
            }
        )

    e2e_items = rag_items[:e2e_limit]
    e2e_records: list[dict[str, Any]] = []
    e2e_times: list[float] = []
    for idx, item in enumerate(e2e_items, start=1):
        t0 = time.perf_counter()
        answer = answer_with_rag(item["question"], settings)
        dt = time.perf_counter() - t0
        e2e_times.append(dt)
        e2e_records.append(
            {
                "id": item["id"],
                "e2e_seconds": dt,
                "answer_preview": answer[:160],
            }
        )
        if idx % 5 == 0:
            print(f"  RAG e2e {idx}/{len(e2e_items)} done...")

    return {
        "total_queries": len(rag_items),
        "top_k": settings.rag_top_k,
        "hits": hits,
        "hit_at_k": hits / len(rag_items) if rag_items else 0.0,
        "retrieval_p50_seconds": percentile(retrieval_times, 50),
        "retrieval_p95_seconds": percentile(retrieval_times, 95),
        "e2e_sample_count": len(e2e_items),
        "e2e_p50_seconds": percentile(e2e_times, 50),
        "e2e_p95_seconds": percentile(e2e_times, 95),
        "retrieval_records": retrieval_records,
        "e2e_records": e2e_records,
    }


def run_current_info_eval(
    items: list[dict[str, Any]],
    settings: Settings,
) -> dict[str, Any]:
    """Evaluate tool selection and fact resolution on current-info queries."""
    llm_with_tools = FallbackLLM.from_settings(settings, tools=ALL_TOOLS)
    app = build_graph(llm_with_tools, ALL_TOOLS, max_steps=settings.max_tool_steps)

    records: list[dict[str, Any]] = []
    resolved_count = 0
    latencies: list[float] = []

    for idx, item in enumerate(items, start=1):
        t0 = time.perf_counter()
        error_msg: str | None = None
        called_tools: list[tuple[str, str]] = []
        final_text = ""
        backend = "error"

        try:
            result = app.invoke(
                {
                    "messages": [
                        SystemMessage(content=SYSTEM_PROMPT),
                        HumanMessage(content=item["question"]),
                    ],
                    "steps": 0,
                    "backend": "",
                }
            )
            msgs = list(result["messages"])
            called_tools = [
                (str(m.name or ""), str(m.content))
                for m in msgs
                if isinstance(m, ToolMessage)
            ]
            last_msg = msgs[-1]
            final_text = (
                extract_text(last_msg.content) if isinstance(last_msg, AIMessage) else ""
            )
            backend = str(result.get("backend", "unknown"))
        except (RuntimeError, TimeoutError, OSError, TypeError) as exc:
            error_msg = f"{type(exc).__name__}: {exc}"

        dt = time.perf_counter() - t0
        latencies.append(dt)

        resolved = (
            error_msg is None
            and is_current_info_resolved(
                item["expected_tool"],
                called_tools,
                final_text,
            )
        )
        resolved_count += int(resolved)
        records.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected_tool": item["expected_tool"],
                "called_tools": [name for name, _ in called_tools],
                "backend": backend,
                "resolved": resolved,
                "error": error_msg,
                "seconds": dt,
                "answer_preview": final_text[:160],
            }
        )
        if idx % 10 == 0:
            print(f"  Current-info {idx}/{len(items)} done...")

    return {
        "total_queries": len(items),
        "resolved_count": resolved_count,
        "resolved_rate": resolved_count / len(items) if items else 0.0,
        "p50_seconds": percentile(latencies, 50),
        "p95_seconds": percentile(latencies, 95),
        "records": records,
    }


def main() -> None:
    """CLI entrypoint for running the LocoMind evaluation suite."""
    parser = argparse.ArgumentParser(description="Run LocoMind evaluation suite.")
    parser.add_argument("--rag-eval", type=Path, default=Path("eval/rag_eval.jsonl"))
    parser.add_argument(
        "--current-info-eval",
        type=Path,
        default=Path("eval/current_info_eval.jsonl"),
    )
    parser.add_argument("--rag-e2e-limit", type=int, default=20)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    settings = load_settings()
    store = RagStore.from_settings(settings)
    if store.count() == 0:
        raise RuntimeError("ChromaDB collection is empty. Run scripts/ingest_corpus.py first.")

    warm_up_models(settings, store)

    rag_items = load_jsonl(args.rag_eval)
    current_items = load_jsonl(args.current_info_eval)

    print(f"Running RAG eval ({len(rag_items)} retrieval, {args.rag_e2e_limit} e2e)...")
    rag_summary = run_rag_eval(rag_items, settings, store, e2e_limit=args.rag_e2e_limit)

    print(f"Running current-info eval ({len(current_items)} queries)...")
    current_summary = run_current_info_eval(current_items, settings)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.results_dir / f"eval_{stamp}.json"

    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "local_model": settings.local_model,
        "embed_model": settings.embed_model,
        "cloud_model": settings.cloud_model,
        "rag": rag_summary,
        "current_info": current_summary,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== EVALUATION RESULTS ===")
    print(
        f"RAG hit@{rag_summary['top_k']}: "
        f"{rag_summary['hits']}/{rag_summary['total_queries']} "
        f"({rag_summary['hit_at_k']:.4f})"
    )
    print(
        f"RAG retrieval latency: p50={rag_summary['retrieval_p50_seconds']:.4f}s, "
        f"p95={rag_summary['retrieval_p95_seconds']:.4f}s"
    )
    print(
        f"RAG end-to-end latency (n={rag_summary['e2e_sample_count']}): "
        f"p50={rag_summary['e2e_p50_seconds']:.4f}s, "
        f"p95={rag_summary['e2e_p95_seconds']:.4f}s"
    )
    print(
        f"Current-info resolved: "
        f"{current_summary['resolved_count']}/{current_summary['total_queries']} "
        f"({current_summary['resolved_rate']:.4f})"
    )
    print(
        f"Current-info latency: p50={current_summary['p50_seconds']:.4f}s, "
        f"p95={current_summary['p95_seconds']:.4f}s"
    )
    print(f"Saved raw results to {out_path}")


if __name__ == "__main__":
    main()
