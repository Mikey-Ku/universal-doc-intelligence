"""Offline eval gate: recompute every committed score from the stored run outputs.

The full evaluation calls OpenAI (generation, embeddings, and the LLM judge), so
CI cannot re-run it without a paid key. What CI *can* do with no key is re-score
the committed run. ``evals/results/latest.json`` keeps every per-question row:
the model's answer, the pages retrieved, the gold pages, and the judge verdict.
This script throws away the committed summary numbers and rebuilds them from
those rows with the current code:

  - citations are re-parsed from the stored answer text (``parse_citations``),
  - retrieval metrics are recomputed from retrieved vs gold pages,
  - citation correctness and support are recomputed (``citation_checks``),
  - scores, confidence intervals and the summary are recomputed (``summarize``).

The rebuilt numbers must equal the committed ones. A metric that comes out lower
is a regression in the scoring code (FAIL). A metric that comes out different in
the other direction means the committed numbers are stale (FAIL, rerun with
``--write`` and commit). The rebuilt metrics must also clear ``thresholds.json``.
Finally the committed ``leaderboard.md`` is re-rendered from ``leaderboard.json``
and must match byte for byte.

What this does NOT check: whether a code change alters what the model answers or
what dense retrieval returns. That needs the live run (``regression_gate.py
--run`` with an OPENAI_API_KEY). The BM25 row of the leaderboard is replayed
for real, with no key, by ``bm25_check.py``.

Usage:
    uv run python evals/offline_gate.py           # check (CI runs this on every push)
    uv run python evals/offline_gate.py --write   # rewrite results/offline_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from harness import (  # noqa: E402
    RESULTS_DIR,
    citation_checks,
    cited_pages,
    retrieval_metrics,
    summarize,
)
from judge import SCORE  # noqa: E402
from regression_gate import CHECKS  # noqa: E402
from stats import paired_delta  # noqa: E402
from sweep import render_markdown  # noqa: E402

LATEST = RESULTS_DIR / "latest.json"
LEADERBOARD_JSON = RESULTS_DIR / "leaderboard.json"
LEADERBOARD_MD = RESULTS_DIR / "leaderboard.md"
THRESHOLDS = EVAL_DIR / "thresholds.json"
OUT = RESULTS_DIR / "offline_check.json"

# Direction of "better" for each summary metric. Counts are compared for equality.
HIGHER_IS_BETTER = {
    "retrieval_hit_rate_pct", "recall_at_k", "precision_at_k", "mrr", "ndcg_at_k",
    "rag_accuracy_pct", "citation_accuracy_pct", "citation_supported_pct",
    "rag_lift_pts", "faithfulness_avg",
}
LOWER_IS_BETTER = {
    "hallucination_rate_unanswerable_pct", "avg_latency_s", "p95_latency_s",
    "avg_cost_per_query_usd", "total_cost_usd",
}
TOL = 1e-9


def rescore_row(row: dict) -> dict:
    """Rebuild one row's derived fields from its raw stored outputs."""
    out = dict(row)
    gold = row.get("gold_pages", [])
    retrieved = row["retrieved_pages"]
    cited = cited_pages(row["rag_answer"])
    rm = retrieval_metrics(gold, retrieved)
    correct, supported = citation_checks(cited, gold, retrieved)
    out.update(
        cited_pages=cited,
        retrieval_metrics=rm,
        retrieval_hit=(rm["hit"] if rm else None),
        citation_correct=correct,
        citation_supported=supported,
        rag_score=SCORE[row["rag_verdict"]],
        baseline_score=SCORE[row["baseline_verdict"]],
    )
    return out


def compare(committed: dict, rebuilt: dict, scope: str) -> list[str]:
    """Return one problem string per metric that differs between the two summaries."""
    problems = []
    for key, old in committed.items():
        new = rebuilt.get(key)
        if new is None:
            problems.append(f"{scope}.{key}: committed {old}, not produced by current code")
            continue
        if isinstance(old, list) or isinstance(new, list):
            if list(old) != list(new):
                problems.append(f"{scope}.{key}: committed {old}, rebuilt {new}")
            continue
        if abs(float(new) - float(old)) <= TOL:
            continue
        if key in HIGHER_IS_BETTER:
            worse = new < old
        elif key in LOWER_IS_BETTER:
            worse = new > old
        else:  # counts and the baseline: any change is a mismatch
            worse = None
        kind = {True: "REGRESSION", False: "STALE (rerun the eval and commit)",
                None: "MISMATCH"}[worse]
        problems.append(f"{scope}.{key}: committed {old}, rebuilt {new}  {kind}")
    return problems


def threshold_failures(overall: dict, thresholds: dict) -> list[str]:
    fails = []
    for metric, kind, tkey in CHECKS:
        value, bound = overall.get(metric), thresholds[tkey]
        if value is None:
            fails.append(f"{metric}: missing")
            continue
        ok = value >= bound if kind == "min" else value <= bound
        if not ok:
            fails.append(f"{metric}={value} violates {'>=' if kind == 'min' else '<='} {bound}")
    return fails


def build_report(latest: dict, board: dict, thresholds: dict) -> tuple[dict, list[str]]:
    problems: list[str] = []
    all_rows = []
    per_doc = {}
    for doc in latest["documents"]:
        rows = [rescore_row(r) for r in doc["results"]]
        all_rows += rows
        rebuilt = summarize(rows)
        per_doc[doc["doc_id"]] = rebuilt
        problems += compare(doc["summary"], rebuilt, doc["doc_id"])
        for old, new in zip(doc["results"], rows):
            if old.get("cited_pages") != new["cited_pages"]:
                problems.append(
                    f"{old['id']}: stored citations {old.get('cited_pages')}, "
                    f"parser now reads {new['cited_pages']}"
                )

    overall = summarize(all_rows)
    problems += compare(latest["overall"], overall, "overall")
    problems += [f"threshold: {f}" for f in threshold_failures(overall, thresholds)]

    rendered = "\n".join(render_markdown(board))
    if rendered != LEADERBOARD_MD.read_text(encoding="utf-8"):
        problems.append("leaderboard.md does not match a fresh render of leaderboard.json")

    rag = Counter(r["rag_verdict"] for r in all_rows)
    base = Counter(r["baseline_verdict"] for r in all_rows)
    n = len(all_rows)
    lift = paired_delta(
        [r["rag_score"] for r in all_rows], [r["baseline_score"] for r in all_rows]
    )
    report = {
        "_comment": "Written by evals/offline_gate.py --write from results/latest.json "
                    "and results/leaderboard.json. No API calls.",
        "source_run": {**latest["provenance"], **{k: latest["config"][k] for k in (
            "strategy", "top_k", "generation_model", "judge_model")}},
        "n_questions": n,
        "n_answerable": sum(1 for r in all_rows if r["answerable"]),
        "verdicts": {
            "rag": {k: rag.get(k, 0) for k in ("correct", "partial", "incorrect")},
            "baseline": {k: base.get(k, 0) for k in ("correct", "partial", "incorrect")},
        },
        # Two ways to read the same verdicts. "score" gives a partial answer half
        # credit (what rag_accuracy_pct reports); "strict" counts only "correct".
        "rag_score_pct": overall["rag_accuracy_pct"],
        "baseline_score_pct": overall["baseline_accuracy_pct"],
        "rag_strict_correct_pct": round(100 * rag.get("correct", 0) / n, 1),
        "baseline_strict_correct_pct": round(100 * base.get("correct", 0) / n, 1),
        "rag_vs_baseline_paired_bootstrap": lift,
        "retrieval_hits": sum(1 for r in all_rows if r["retrieval_hit"]),
        "retrieval_scored": sum(1 for r in all_rows if r["retrieval_hit"] is not None),
        "citations_supported": sum(1 for r in all_rows if r["citation_supported"]),
        "answers_with_citations": sum(
            1 for r in all_rows if r["citation_supported"] is not None
        ),
        "unanswerable_declined": sum(
            1 for r in all_rows if not r["answerable"] and r["rag_verdict"] == "correct"
        ),
        "unanswerable": sum(1 for r in all_rows if not r["answerable"]),
        "overall_rebuilt": overall,
        "per_document_rebuilt": per_doc,
        "leaderboard_stamp": board["stamp"],
        "hybrid_vs_dense": next(
            r["vs_dense"] for r in board["runs"] if r["label"] == "hybrid"
        ),
    }
    return report, problems


def main() -> int:
    p = argparse.ArgumentParser(description="Recompute committed eval scores offline.")
    p.add_argument("--write", action="store_true", help="rewrite results/offline_check.json")
    args = p.parse_args()

    latest = json.loads(LATEST.read_text(encoding="utf-8"))
    board = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    report, problems = build_report(latest, board, thresholds)
    text = json.dumps(report, indent=2) + "\n"

    if args.write:
        OUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUT.relative_to(EVAL_DIR.parent)}")
    elif not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
        problems.append(f"{OUT.name} is out of date (rerun with --write and commit)")

    o = report["overall_rebuilt"]
    v = report["verdicts"]
    print(f"rebuilt from {report['n_questions']} stored rows (run {report['source_run']['git_sha']})")
    print(f"  answer score   {o['rag_accuracy_pct']}% (half credit for partial) "
          f"vs {o['baseline_accuracy_pct']}% no-retrieval baseline")
    print(f"  strictly right {v['rag']['correct']}/{report['n_questions']} "
          f"vs {v['baseline']['correct']}/{report['n_questions']}")
    print(f"  retrieval hit  {report['retrieval_hits']}/{report['retrieval_scored']} "
          f"({o['retrieval_hit_rate_pct']}%)")
    print(f"  citations      {report['citations_supported']}/"
          f"{report['answers_with_citations']} cite only pages the model was shown")
    if problems:
        print(f"\nOFFLINE GATE FAILED ({len(problems)}):")
        for prob in problems:
            print(f"  - {prob}")
        return 1
    print("\nOFFLINE GATE PASSED: committed scores match a fresh recompute and clear "
          "thresholds.json; leaderboard.md matches leaderboard.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
