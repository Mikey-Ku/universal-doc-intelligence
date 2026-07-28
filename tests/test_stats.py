"""Tests for the statistical-rigor helpers (seeded, deterministic)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from stats import bootstrap_ci, ci_pct, paired_delta  # noqa: E402


def test_bootstrap_ci_brackets_the_mean():
    values = [1.0] * 8 + [0.0] * 2  # mean 0.8
    lo, hi = bootstrap_ci(values, seed=0)
    assert 0.0 <= lo <= 0.8 <= hi <= 1.0


def test_bootstrap_ci_is_deterministic_with_seed():
    values = [1, 0, 1, 1, 0, 1, 1, 0]
    assert bootstrap_ci(values, seed=1) == bootstrap_ci(values, seed=1)


def test_ci_pct_returns_percentage_points():
    lo, hi = ci_pct([1.0] * 10, seed=0)
    assert lo == 100.0 and hi == 100.0  # no variance -> tight CI at 100%


def test_paired_delta_detects_a_real_difference():
    a = [1.0] * 20          # config A: all correct
    b = [0.0] * 20          # config B: all wrong
    res = paired_delta(a, b, seed=0)
    assert res["delta"] == 100.0
    assert res["significant"] is True
    assert res["p_value"] < 0.05


def test_paired_delta_calls_a_tie_insignificant():
    a = [1.0, 0.0, 1.0, 0.0]
    b = [1.0, 0.0, 1.0, 0.0]  # identical -> no difference
    res = paired_delta(a, b, seed=0)
    assert res["delta"] == 0.0
    assert res["significant"] is False
