"""Offline evaluation script: runs all 20 questions, writes results.jsonl, prints metrics."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

from src.config import AppConfig, load_config
from src.graph import build_rag_graph, export_graph_diagrams, initial_state
from src.interfaces import build_embedding_provider, build_llm_provider
from src.retriever import HybridRetriever


def _norm_tokens(text: str) -> Set[str]:
    return set(re.findall(r"%:?[a-z0-9]+|[a-z0-9_]+", text.lower()))


def match_gold_to_chunks(
    gold_passages: List[Dict[str, str]],
    chunk_ids: List[str],
    chunk_by_id: Dict[str, Dict[str, Any]],
    overlap_threshold: float,
) -> bool:
    """Return True if at least one gold passage matches any chunk in chunk_ids."""
    if not gold_passages:
        return False
    for gp in gold_passages:
        gp_doc = gp["doc"]
        gp_quote = re.sub(r"\s+", " ", gp["quote"]).strip().lower()
        gp_tokens = _norm_tokens(gp_quote)
        for cid in chunk_ids:
            ch = chunk_by_id.get(cid)
            if not ch or ch["doc"] != gp_doc:
                continue
            ch_text = re.sub(r"\s+", " ", ch["text"]).strip().lower()
            if gp_quote in ch_text:
                return True
            if gp_tokens:
                ch_tokens = _norm_tokens(ch_text)
                overlap = len(gp_tokens & ch_tokens) / len(gp_tokens)
                if overlap >= overlap_threshold:
                    return True
    return False


def run_ablation_dense_vs_hybrid(
    cfg: AppConfig,
    retriever: HybridRetriever,
    questions: List[Dict[str, Any]],
    chunk_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare dense-only vs hybrid RRF hit@k across answerable categories."""
    k = cfg.retrieval.top_k
    thresh = cfg.evaluation.quote_token_overlap_threshold
    stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "dense_hit": 0, "hybrid_hit": 0}
    )
    for q in questions:
        cat = q["category"]
        if cat == "unanswerable":
            continue
        stats[cat]["total"] += 1
        dense_hits = retriever.search(q["question"], top_k=k, dense_weight=1.0, bm25_weight=0.0)
        hybrid_hits = retriever.search(q["question"], top_k=k)
        if match_gold_to_chunks(
            q["gold_passages"], [h.chunk_id for h in dense_hits], chunk_by_id, thresh
        ):
            stats[cat]["dense_hit"] += 1
        if match_gold_to_chunks(
            q["gold_passages"], [h.chunk_id for h in hybrid_hits], chunk_by_id, thresh
        ):
            stats[cat]["hybrid_hit"] += 1
    return dict(stats)


def evaluate(cfg: AppConfig, limit: int | None = None) -> Dict[str, Any]:
    """Execute end-to-end LangGraph evaluation over questions.jsonl and write results.jsonl."""
    q_path = cfg.resolve_path(cfg.evaluation.questions_path)
    questions = [
        json.loads(line)
        for line in q_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        questions = questions[:limit]

    embedder = build_embedding_provider(cfg.embeddings)
    embedder.health_check()
    retriever = HybridRetriever(cfg, embedder)
    llm = build_llm_provider(cfg.llm)
    llm.health_check()
    graph = build_rag_graph(cfg, retriever, llm)
    export_graph_diagrams(graph, cfg)

    chunk_by_id = {c["chunk_id"]: c for c in retriever._chunks}
    ablation = run_ablation_dense_vs_hybrid(cfg, retriever, questions, chunk_by_id)

    results: List[Dict[str, Any]] = []
    traces: List[Dict[str, Any]] = []
    cat_hits: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "retrieved_hit": 0, "retained_hit": 0, "refused": 0}
    )

    for idx, q in enumerate(questions, start=1):
        t0 = time.perf_counter()
        state = graph.invoke(initial_state(q["question"]))
        latency_s = round(time.perf_counter() - t0, 3)

        retained_ids = [c["chunk_id"] for c in state.get("retained_chunks", [])]
        row = {
            "id": q["id"],
            "answer": state["answer"],
            "refused": bool(state["refused"]),
            "citations": state.get("citations", []),
            "retrieved": list(state.get("all_retrieved_ids", [])),
            "retained": retained_ids,
            "verified": state.get("verified"),
            "retries": int(state.get("retries", 0)),
            "termination": str(state.get("termination", "")),
            "latency_s": latency_s,
        }
        results.append(row)
        traces.append(
            {
                "id": q["id"],
                "category": q["category"],
                "termination": row["termination"],
                "latency_s": latency_s,
                "trace": state.get("trace", []),
            }
        )

        cat = q["category"]
        cat_hits[cat]["total"] += 1
        if row["refused"]:
            cat_hits[cat]["refused"] += 1
        if cat != "unanswerable":
            thresh = cfg.evaluation.quote_token_overlap_threshold
            if match_gold_to_chunks(q["gold_passages"], row["retrieved"], chunk_by_id, thresh):
                cat_hits[cat]["retrieved_hit"] += 1
            if match_gold_to_chunks(q["gold_passages"], row["retained"], chunk_by_id, thresh):
                cat_hits[cat]["retained_hit"] += 1

        print(
            f"[{idx:02d}/{len(questions)}] {q['id']} ({cat}) -> "
            f"term={row['termination']} refused={row['refused']} "
            f"verified={row['verified']} retries={row['retries']} "
            f"latency={latency_s:.2f}s",
            flush=True,
        )

    out_path = cfg.resolve_path(cfg.evaluation.results_path)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n",
        encoding="utf-8",
    )
    trace_path = cfg.resolve_path(cfg.workflow.trace_log_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in traces) + "\n",
        encoding="utf-8",
    )

    latencies = sorted(r["latency_s"] for r in results)
    median_s = round(statistics.median(latencies), 3) if latencies else 0.0
    p95_idx = min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))
    p95_s = round(latencies[p95_idx], 3) if latencies else 0.0

    unans = cat_hits.get("unanswerable", {"total": 0, "refused": 0})
    ans_total = sum(v["total"] for k, v in cat_hits.items() if k != "unanswerable")
    ans_false_refusals = sum(v["refused"] for k, v in cat_hits.items() if k != "unanswerable")

    summary = {
        "model": cfg.llm.model,
        "num_questions": len(results),
        "median_latency_s": median_s,
        "p95_latency_s": p95_s,
        "ablation_dense_vs_hybrid": ablation,
        "per_category": dict(cat_hits),
        "unanswerable_refused": f"{unans['refused']}/{unans['total']}",
        "answerable_false_refusals": f"{ans_false_refusals}/{ans_total}",
    }
    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate offline RAG workflow on questions.jsonl")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Run first N questions only")
    args = parser.parse_args()
    cfg = load_config(args.config)
    evaluate(cfg, limit=args.limit)


if __name__ == "__main__":
    main()
