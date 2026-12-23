"""The offline gate must pass on the committed run and fail on a real regression.

These tests use the committed results files only; no network, no API key.
"""

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import offline_gate  # noqa: E402

RESULTS = Path(offline_gate.RESULTS_DIR)


def _load():
    latest = json.loads((RESULTS / "latest.json").read_text(encoding="utf-8"))
    board = json.loads((RESULTS / "leaderboard.json").read_text(encoding="utf-8"))
    thresholds = json.loads(offline_gate.THRESHOLDS.read_text(encoding="utf-8"))
    return latest, board, thresholds


def test_committed_run_rebuilds_exactly():
    report, problems = offline_gate.build_report(*_load())
    assert problems == []
    assert report["n_questions"] == 35
    # The half-credit score and the strict count are both derived, not copied.
    assert report["rag_score_pct"] == 94.3
    assert report["verdicts"]["rag"]["correct"] == 31


def test_committed_offline_check_file_is_current():
    report, _ = offline_gate.build_report(*_load())
    committed = json.loads(offline_gate.OUT.read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(report))


def test_a_worse_verdict_is_reported_as_a_regression():
    latest, board, thresholds = _load()
    tampered = copy.deepcopy(latest)
    row = tampered["documents"][0]["results"][0]
    assert row["rag_verdict"] == "correct"
    row["rag_verdict"] = "incorrect"
    _, problems = offline_gate.build_report(tampered, board, thresholds)
    assert any("overall.rag_accuracy_pct" in p and "REGRESSION" in p for p in problems)


def test_a_broken_metric_function_fails_the_gate(monkeypatch):
    """A code change that breaks scoring is caught even though no model is called."""
    def broken(gold, retrieved):
        return {"hit": False, "recall_at_k": 0.0, "precision_at_k": 0.0,
                "mrr": 0.0, "ndcg_at_k": 0.0} if gold else None

    monkeypatch.setattr(offline_gate, "retrieval_metrics", broken)
    _, problems = offline_gate.build_report(*_load())
    assert any("overall.retrieval_hit_rate_pct" in p and "REGRESSION" in p for p in problems)
    assert any(p.startswith("threshold: retrieval_hit_rate_pct") for p in problems)


def test_a_citation_parser_change_is_caught(monkeypatch):
    monkeypatch.setattr(offline_gate, "cited_pages", lambda answer: [])
    _, problems = offline_gate.build_report(*_load())
    assert any("stored citations" in p for p in problems)


def test_leaderboard_markdown_drift_is_caught(monkeypatch, tmp_path):
    md = tmp_path / "leaderboard.md"
    md.write_text("# edited by hand\n", encoding="utf-8")
    monkeypatch.setattr(offline_gate, "LEADERBOARD_MD", md)
    _, problems = offline_gate.build_report(*_load())
    assert any("leaderboard.md" in p for p in problems)
