"""Chunk-size ablation — vary chunking at the winning retrieval strategy.

Chunk size is a real design lever: page-split 512-token windows favour tabular
documents, but shorter or longer windows may surface facts differently. This
sweep holds the retrieval strategy fixed (hybrid) and varies chunk size, so the
*chunking decision* is backed by measurement.

Note: this script produces evidence; the chunking choice itself is an owner
decision, not something the harness selects automatically.

Usage:
    uv run python evals/chunk_sweep.py
    uv run python evals/chunk_sweep.py --sizes 256 512 1024

Writes ``evals/results/chunk_leaderboard.json`` (+ ``.md``).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from harness import RESULTS_DIR, RunConfig, run_corpus

COLS = [
    ("retrieval_hit_rate_pct", "Retr hit%"),
    ("recall_at_k", "Recall@k"),
    ("mrr", "MRR"),
    ("ndcg_at_k", "nDCG@k"),
    ("rag_accuracy_pct", "RAG acc%"),
    ("citation_accuracy_pct", "Cite%"),
    ("avg_latency_s", "Latency"),
]


def main() -> None:
    p = argparse.ArgumentParser(description="Chunk-size ablation at fixed hybrid retrieval.")
    p.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 768, 1024])
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()

    runs = []
    for size in args.sizes:
        overlap = max(16, size // 8)
        cfg = RunConfig(
            label=f"chunk{size}/{overlap}", strategy="hybrid",
            chunk_tokens=size, overlap_tokens=overlap, top_k=args.top_k,
        )
        print(f"\n########## CHUNK {size}/{overlap} (hybrid) ##########")
        payload = run_corpus(cfg, verbose=True)
        runs.append({
            "label": cfg.label, "chunk_tokens": size, "overlap_tokens": overlap,
            "overall": payload["overall"],
            "per_document": {d["doc_id"]: d["summary"] for d in payload["documents"]},
            "chunks_per_doc": {d["doc_id"]: d["chunks"] for d in payload["documents"]},
        })

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    board = {"stamp": stamp, "strategy": "hybrid", "top_k": args.top_k, "runs": runs}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "chunk_leaderboard.json").write_text(json.dumps(board, indent=2), encoding="utf-8")

    header = "| Chunking | " + " | ".join(h for _, h in COLS) + " |"
    sep = "|" + "|".join(["---"] * (len(COLS) + 1)) + "|"
    lines = ["# Chunk-Size Ablation (hybrid retrieval)", "",
             f"Run `{stamp}` · top-k {args.top_k}. Evidence for the chunking decision "
             "(the choice itself is an owner decision).", "", header, sep]
    best = max(r["overall"]["rag_accuracy_pct"] for r in runs)
    for r in runs:
        o = r["overall"]
        cells = []
        for key, _ in COLS:
            v = o.get(key, 0)
            cells.append(f"{v:.3f}" if isinstance(v, float) and v < 5 else str(v))
        star = " ⭐" if o["rag_accuracy_pct"] == best else ""
        lines.append(f"| **{r['label']}**{star} | " + " | ".join(cells) + " |")
    lines += ["", "## Per-document RAG accuracy (%)", "",
              "| Chunking | " + " | ".join(next(iter(runs))["per_document"]) + " |",
              "|" + "|".join(["---"] * (len(runs[0]["per_document"]) + 1)) + "|"]
    for r in runs:
        cells = [f"{s['rag_accuracy_pct']}" for s in r["per_document"].values()]
        lines.append(f"| **{r['label']}** | " + " | ".join(cells) + " |")
    lines.append("")
    (RESULTS_DIR / "chunk_leaderboard.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n\n=== CHUNK LEADERBOARD ===")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
