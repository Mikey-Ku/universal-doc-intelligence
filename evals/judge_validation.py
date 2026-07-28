"""Validate the LLM judge against human labels (Cohen's kappa).

An LLM judge is only trustworthy if it agrees with a human. This tool measures
that agreement on a labelled subset and reports Cohen's kappa (chance-corrected),
raw agreement, and a confusion matrix.

Workflow:
    # 1. generate a template from the latest run (adds the machine verdict + a blank)
    uv run python evals/judge_validation.py --template
    # 2. a human fills the "human_verdict" field in evals/human_labels.jsonl
    # 3. score agreement
    uv run python evals/judge_validation.py

The human labels are the owner's to write — this tool only measures agreement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
LATEST = EVAL_DIR / "results" / "latest.json"
LABELS = EVAL_DIR / "human_labels.jsonl"
TEMPLATE = EVAL_DIR / "human_labels.template.jsonl"
CATEGORIES = ["correct", "partial", "incorrect"]


def _machine_verdicts() -> dict[str, dict]:
    payload = json.loads(LATEST.read_text(encoding="utf-8"))
    out = {}
    for d in payload["documents"]:
        for r in d["results"]:
            out[r["id"]] = r
    return out


def write_template() -> None:
    rows = _machine_verdicts()
    with TEMPLATE.open("w", encoding="utf-8") as fh:
        for r in rows.values():
            fh.write(json.dumps({
                "id": r["id"],
                "question": r["question"],
                "expected_answer": r["expected_answer"],
                "rag_answer": r["rag_answer"],
                "machine_verdict": r["rag_verdict"],
                "human_verdict": "",  # <- fill with correct | partial | incorrect
            }) + "\n")
    print(f"Wrote {TEMPLATE} ({len(rows)} rows). Fill 'human_verdict' and save as "
          f"{LABELS.name}, then re-run without --template.")


def cohens_kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in pairs if a == b) / n
    pe = 0.0
    for c in CATEGORIES:
        p_h = sum(1 for h, _ in pairs if h == c) / n
        p_m = sum(1 for _, m in pairs if m == c) / n
        pe += p_h * p_m
    return 1.0 if pe == 1.0 else (po - pe) / (1 - pe)


def main() -> int:
    p = argparse.ArgumentParser(description="Judge–human agreement (Cohen's kappa).")
    p.add_argument("--template", action="store_true", help="write the labeling template")
    args = p.parse_args()

    if args.template:
        write_template()
        return 0
    if not LABELS.exists():
        print(f"No {LABELS.name}. Run with --template, fill it in, then re-run.")
        return 1

    machine = _machine_verdicts()
    pairs: list[tuple[str, str]] = []
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        hv = row.get("human_verdict", "").strip().lower()
        if hv not in CATEGORIES or row["id"] not in machine:
            continue
        pairs.append((hv, machine[row["id"]]["rag_verdict"]))

    if not pairs:
        print("No usable labeled rows (fill 'human_verdict' with correct/partial/incorrect).")
        return 1

    agree = sum(1 for a, b in pairs if a == b) / len(pairs)
    kappa = cohens_kappa(pairs)
    print(f"Labeled rows: {len(pairs)}")
    print(f"Raw agreement: {agree:.1%}")
    print(f"Cohen's kappa: {kappa:.3f}  "
          f"({'strong' if kappa >= 0.8 else 'moderate' if kappa >= 0.6 else 'weak'})")
    print("\nConfusion (rows=human, cols=machine):")
    print(f"{'':>10}" + "".join(f"{c:>10}" for c in CATEGORIES))
    for h in CATEGORIES:
        cells = [sum(1 for a, b in pairs if a == h and b == m) for m in CATEGORIES]
        print(f"{h:>10}" + "".join(f"{x:>10}" for x in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
