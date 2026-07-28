"""Quality gate — fail the build if the eval regresses below threshold.

Reads the latest evaluation results and checks them against the bars in
``thresholds.json``. Exits non-zero on any breach, so it can gate a CI pipeline:
a change that drops answer accuracy or faithfulness, or blows the latency/cost
budget, cannot merge.

Usage:
    uv run python evals/regression_gate.py            # check committed latest.json (no API calls)
    uv run python evals/regression_gate.py --run      # re-run the eval first (needs OPENAI_API_KEY)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
RESULTS = EVAL_DIR / "results" / "latest.json"
THRESHOLDS = EVAL_DIR / "thresholds.json"

# (metric key, comparison, threshold key). "min" = value must be >= threshold.
CHECKS = [
    ("rag_accuracy_pct", "min", "min_rag_accuracy_pct"),
    ("retrieval_hit_rate_pct", "min", "min_retrieval_hit_rate_pct"),
    ("faithfulness_avg", "min", "min_faithfulness_avg"),
    # Fabricated citations are a hard failure: every cited page must be one the
    # model was actually shown.
    ("citation_supported_pct", "min", "min_citation_supported_pct"),
    ("hallucination_rate_unanswerable_pct", "max", "max_hallucination_rate_unanswerable_pct"),
    ("p95_latency_s", "max", "max_p95_latency_s"),
    ("avg_cost_per_query_usd", "max", "max_avg_cost_per_query_usd"),
]


def _refresh() -> None:
    sys.path.insert(0, str(EVAL_DIR))
    from harness import RunConfig, provenance, run_corpus  # noqa: E402

    cfg = RunConfig(label="gate-hybrid", strategy="hybrid", faithfulness=True)
    payload = run_corpus(cfg, verbose=False)
    payload["meta"] = {**cfg.as_dict(), "top_k": cfg.top_k}
    payload["provenance"] = provenance()
    RESULTS.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description="Eval regression gate.")
    p.add_argument("--run", action="store_true", help="re-run the eval before checking")
    args = p.parse_args()

    if args.run:
        _refresh()
    if not RESULTS.exists():
        print("FAIL: no eval results found; run the eval first.")
        return 1

    overall = json.loads(RESULTS.read_text(encoding="utf-8"))["overall"]
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))

    failures = []
    print(f"{'metric':<38} {'value':>9} {'bound':>10}  result")
    print("-" * 72)
    for metric, kind, tkey in CHECKS:
        value = overall.get(metric)
        bound = thresholds[tkey]
        if value is None:
            print(f"{metric:<38} {'MISSING':>9} {bound:>10}  SKIP")
            continue
        ok = value >= bound if kind == "min" else value <= bound
        sign = ">=" if kind == "min" else "<="
        print(f"{metric:<38} {value:>9} {sign+str(bound):>10}  {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{metric}={value} violates {sign} {bound}")

    print("-" * 72)
    if failures:
        print(f"GATE FAILED ({len(failures)} breach(es)):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("GATE PASSED — all quality bars met.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
