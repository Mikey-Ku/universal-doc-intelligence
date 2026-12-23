"""Build the data file for the static demo page (site/) from committed results.

Reads only committed files: evals/results/latest.json (the 35 stored answers,
retrieved pages and judge verdicts), leaderboard.json, offline_check.json,
bm25_offline.json and evals/corpus.jsonl. Makes no API calls, so the page can be
hosted on GitHub Pages and shows exactly the run every published number is from.

Usage:
    uv run python scripts/build_demo.py            # writes site/data.json
    python -m http.server -d site 8000             # then open http://localhost:8000
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"
OUT = ROOT / "site" / "data.json"

SHORT = {
    "apple-10k": "Apple 10-K",
    "rag-paper": "RAG paper",
    "bitcoin": "Bitcoin",
    "gitlab-10k": "GitLab 10-K",
}
ROW_KEYS = (
    "id", "doc_id", "question", "expected_answer", "category", "answerable",
    "gold_pages", "retrieved_pages", "retrieval_hit", "cited_pages",
    "citation_supported", "rag_answer", "rag_verdict", "rag_reason",
    "baseline_answer", "baseline_verdict", "latency_s", "rag_cost_usd", "faithfulness",
)


def _read(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def build() -> dict:
    latest = _read("latest.json")
    board = _read("leaderboard.json")
    check = _read("offline_check.json")
    bm25 = _read("bm25_offline.json")
    corpus = [
        json.loads(line)
        for line in (ROOT / "evals" / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    docs = []
    for c in corpus:
        # Only real PDFs have page numbers a browser can jump to. The GitLab
        # filing is HTML split into synthetic pages, so it gets no page links.
        pdf = c["source_url"] if c["local_path"].endswith(".pdf") else None
        docs.append({
            "id": c["doc_id"], "short": SHORT.get(c["doc_id"], c["doc_id"]),
            "title": c["title"].replace(" \u2014 ", ", "), "pages": c["pages"], "source": c["source"],
            "source_url": c["source_url"], "pdf_url": pdf,
        })
    rows = [
        {k: r.get(k) for k in ROW_KEYS}
        for d in latest["documents"] for r in d["results"]
    ]
    strategies = [
        {
            "label": r["label"],
            "hit": r["overall"]["retrieval_hit_rate_pct"],
            "score": r["overall"]["rag_accuracy_pct"],
            "ci": r["overall"]["rag_accuracy_ci95"],
            "latency": r["overall"]["avg_latency_s"],
            "delta": r["vs_dense"]["delta"],
            "p": r["vs_dense"]["p_value"],
            "significant": r["vs_dense"]["significant"],
        }
        for r in board["runs"]
    ]
    return {
        "run": {**latest["provenance"], **latest["config"]},
        "overall": latest["overall"],
        "check": {k: check[k] for k in (
            "verdicts", "rag_strict_correct_pct", "baseline_strict_correct_pct",
            "rag_vs_baseline_paired_bootstrap", "retrieval_hits", "retrieval_scored",
            "citations_supported", "answers_with_citations",
            "unanswerable_declined", "unanswerable",
        )},
        "bm25_replay": {
            "hits": bm25["replay_overall"]["hits"],
            "n": bm25["replay_overall"]["n_scored"],
            "hit_rate": bm25["replay_overall"]["retrieval_hit_rate_pct"],
            "leaderboard_hit_rate": bm25["leaderboard_bm25"]["retrieval_hit_rate_pct"],
        },
        "sweep": {"stamp": board["stamp"], "top_k": board["top_k"], "strategies": strategies},
        "docs": docs,
        "rows": rows,
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
