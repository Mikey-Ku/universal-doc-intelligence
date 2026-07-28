import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from judge_validation import cohens_kappa  # noqa: E402


def test_perfect_agreement_is_kappa_one():
    pairs = [("correct", "correct"), ("incorrect", "incorrect"), ("partial", "partial")]
    assert cohens_kappa(pairs) == 1.0


def test_total_disagreement_is_negative_or_zero():
    pairs = [("correct", "incorrect"), ("incorrect", "correct")]
    assert cohens_kappa(pairs) <= 0.0


def test_empty_is_zero():
    assert cohens_kappa([]) == 0.0
