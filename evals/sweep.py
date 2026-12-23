"""Ablation sweep — run the same evaluation across retrieval configurations.

This is the harness used as a *decision engine*: hold the corpus and questions
fixed, vary the retrieval strategy, and let the numbers pick the winner. Because
the baseline and the index are cached across configs (see ``harness``), the added
cost of each extra config is only its RAG + judge calls.

Usage:
    uv run python evals/sweep.py                 # default 4-config ablation
    uv run python evals/sweep.py --faithfulness  # also score grounding

Writes ``evals/results/leaderboard.json`` (+ ``.md``), consumed by
``report_html.py`` to render the comparison view.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from harness import RESULTS_DIR, RunConfig, run_corpus
from stats import paired_delta

# The ablation ladder: each rung adds one idea on top of the last.
LADDER = [
    RunConfig(label="dense", strategy="dense"),
    RunConfig(label="bm25", strategy="bm25"),
    RunConfig(label="hybrid", strategy="hybrid"),
    RunConfig(label="hybrid+rerank", strategy="hybrid", rerank=True),
]

# Metrics surfaced in the leaderboard (key, heading, higher-is-better).
COLS = [
    ("retrieval_hit_rate_pct", "Retr hit%"),
    ("recall_at_k", "Recall@k"),
    ("mrr", "MRR"),
    ("ndcg_at_k", "nDCG@k"),
    ("rag_accuracy_pct", "RAG acc%"),
    ("citation_accuracy_pct", "Cite%"),
    ("hallucination_rate_unanswerable_pct", "Halluc%"),
    ("avg_latency_s", "Latency"),
    ("avg_cost_per_query_usd", "Cost/q"),
]


def render_markdown(board: dict) -> list[str]:
    """Render the leaderboard markdown from the leaderboard JSON.

    Kept separate from the sweep so the offline gate can re-render the committed
    ``leaderboard.md`` from ``leaderboard.json`` and fail if the two disagree.
    """
    runs = board["runs"]
    stamp = board["stamp"]
    top_k = board["top_k"]
    base_label = runs[0]["label"]
    header = "| Config | " + " | ".join(h for _, h in COLS) + " |"
    sep = "|" + "|".join(["---"] * (len(COLS) + 1)) + "|"
    lines = ["# Ablation Leaderboard", "", f"Run `{stamp}` · top-k {top_k} · "
             f"corpus = {len(runs[0]['per_document'])} documents", "", header, sep]
    for r in runs:
        o = r["overall"]
        cells = []
        for key, _ in COLS:
            v = o.get(key, 0)
            cells.append(f"{v:.3f}" if isinstance(v, float) and v < 5 else str(v))
        lines.append(f"| **{r['label']}** | " + " | ".join(cells) + " |")
    lines += ["", "## Per-document RAG accuracy (%)", "",
              "| Config | " + " | ".join(next(iter(runs))["per_document"]) + " |",
              "|" + "|".join(["---"] * (len(runs[0]["per_document"]) + 1)) + "|"]
    for r in runs:
        cells = [f"{s['rag_accuracy_pct']}" for s in r["per_document"].values()]
        lines.append(f"| **{r['label']}** | " + " | ".join(cells) + " |")

    lines += ["", f"## Answer accuracy — 95% CI and significance vs `{base_label}`", "",
              "Paired bootstrap over the per-question scores. At this sample size a gap "
              "is only real if it is statistically significant.", "",
              "| Config | RAG acc% | 95% CI | Δ vs dense (pts) | p-value | significant |",
              "|---|---|---|---|---|---|"]
    for r in runs:
        o = r["overall"]
        s = r["vs_dense"]
        ci = o.get("rag_accuracy_ci95", ["", ""])
        lines.append(
            f"| **{r['label']}** | {o['rag_accuracy_pct']} | [{ci[0]}, {ci[1]}] | "
            f"{s['delta']:+} | {s['p_value']} | {'**yes**' if s['significant'] else 'no'} |"
        )
    lines.append("")
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description="Run the retrieval-strategy ablation sweep.")
    p.add_argument("--faithfulness", action="store_true")
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()

    runs = []
    score_maps: list[dict[str, float]] = []
    for cfg in LADDER:
        cfg.faithfulness = args.faithfulness
        cfg.top_k = args.top_k
        print(f"\n########## CONFIG: {cfg.label} ##########")
        payload = run_corpus(cfg, verbose=True)
        runs.append({
            "label": cfg.label,
            "config": cfg.as_dict(),
            "overall": payload["overall"],
            "per_document": {d["doc_id"]: d["summary"] for d in payload["documents"]},
            # Per-question outcomes, so paired tests (answer score and retrieval
            # hit) can be recomputed offline from the committed file later.
            # Sweeps before 2026-12 did not store these.
            "per_question": [
                {"id": r["id"], "rag_score": r["rag_score"],
                 "retrieval_hit": r["retrieval_hit"], "retrieved_pages": r["retrieved_pages"]}
                for d in payload["documents"] for r in d["results"]
            ],
        })
        score_maps.append(
            {r["id"]: r["rag_score"] for d in payload["documents"] for r in d["results"]}
        )

    # Significance of each config's answer accuracy vs the first (dense baseline),
    # paired per question. Answers the honest question: is the gap real, or noise?
    qids = sorted(score_maps[0])
    for i, run in enumerate(runs):
        a = [score_maps[i][q] for q in qids]
        b = [score_maps[0][q] for q in qids]
        run["vs_dense"] = paired_delta(a, b)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    board = {"stamp": stamp, "top_k": args.top_k, "runs": runs}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "leaderboard.json").write_text(json.dumps(board, indent=2), encoding="utf-8")

    lines = render_markdown(board)
    (RESULTS_DIR / "leaderboard.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n\n=== LEADERBOARD ===")
    print("\n".join(lines))
    print(f"\nWrote {RESULTS_DIR / 'leaderboard.json'} and leaderboard.md")


if __name__ == "__main__":
    main()
