"""Single-configuration evaluation run.

Runs the whole corpus under one retrieval configuration and writes the JSON +
markdown reports consumed by ``report_html.py``. For comparing configurations,
use ``sweep.py``.

Usage:
    uv run python evals/run_eval.py                          # dense, top-k 5
    uv run python evals/run_eval.py --strategy hybrid --rerank
    uv run python evals/run_eval.py --doc rag-paper --top-k 8 --faithfulness
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from harness import RESULTS_DIR, RunConfig, run_corpus


def write_reports(payload: dict, stamp: str) -> Path:
    payload["stamp"] = stamp
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"run-{stamp}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (RESULTS_DIR / "latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    s = payload["overall"]
    lines = [
        "# Evaluation Results",
        "",
        f"- Run `{stamp}` · config **{payload['config']['label']}** "
        f"(strategy `{payload['config']['strategy']}`, rerank {payload['config']['rerank']}, "
        f"top-k {payload['meta']['top_k']})",
        f"- Models — generation `{payload['meta']['generation_model']}`, "
        f"embedding `{payload['meta']['embedding_model']}`, judge `{payload['meta']['judge_model']}`",
        "",
        "## Corpus-wide metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Retrieval hit rate | **{s['retrieval_hit_rate_pct']}%** ({s['n_answerable']} answerable) |",
        f"| Recall@k / MRR / nDCG@k | {s['recall_at_k']} / {s['mrr']} / {s['ndcg_at_k']} |",
        f"| Answer accuracy — RAG | **{s['rag_accuracy_pct']}%** |",
        f"| Answer accuracy — baseline | {s['baseline_accuracy_pct']}% |",
        f"| Lift from retrieval | **+{s['rag_lift_pts']} pts** |",
        f"| Citation accuracy | {s['citation_accuracy_pct']}% |",
        f"| Hallucination rate (unanswerable) | {s['hallucination_rate_unanswerable_pct']}% |",
        f"| Avg latency / query | {s['avg_latency_s']}s (p95 {s['p95_latency_s']}s) |",
        f"| Avg cost / query | ${s['avg_cost_per_query_usd']:.6f} |",
        "",
        "## Per-document",
        "",
        "| Document | Pages | Qs | Retrieval | RAG | Baseline | Lift |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in payload["documents"]:
        m = d["summary"]
        lines.append(
            f"| {d['title'].split('(')[0].strip()[:34]} | {d['pages']} | {m['n_questions']} | "
            f"{m['retrieval_hit_rate_pct']}% | **{m['rag_accuracy_pct']}%** | "
            f"{m['baseline_accuracy_pct']}% | +{m['rag_lift_pts']} |"
        )
    lines.append("")
    (RESULTS_DIR / "latest.md").write_text("\n".join(lines), encoding="utf-8")
    return RESULTS_DIR / "latest.md"


def main() -> None:
    p = argparse.ArgumentParser(description="Run one evaluation configuration.")
    p.add_argument("--strategy", default="dense", choices=["dense", "bm25", "hybrid"])
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--doc", help="evaluate only this doc_id")
    p.add_argument("--reindex", action="store_true")
    p.add_argument("--faithfulness", action="store_true", help="also score answer grounding")
    args = p.parse_args()

    label = args.strategy + ("+rerank" if args.rerank else "")
    cfg = RunConfig(
        label=label, strategy=args.strategy, rerank=args.rerank,
        top_k=args.top_k, faithfulness=args.faithfulness,
    )
    doc_ids = [args.doc] if args.doc else None
    payload = run_corpus(cfg, doc_ids=doc_ids, reindex=args.reindex)
    payload["meta"] = {**cfg.as_dict(), "top_k": cfg.top_k}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = write_reports(payload, stamp)
    print("\n=== CORPUS SUMMARY ===")
    for k, v in payload["overall"].items():
        print(f"{k:>34}: {v}")
    print(f"\nReports: {report}  and  {RESULTS_DIR / 'latest.json'}")


if __name__ == "__main__":
    main()
