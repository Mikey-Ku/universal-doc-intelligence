"""Statistical rigor for small-sample eval numbers.

At N≈35 questions, a point estimate like "94.3%" hides real uncertainty, and a
gap between two configs may be noise. These helpers put honest error bars on
metrics (bootstrap confidence intervals) and test whether a difference between
two configs is real (paired bootstrap significance).

Randomness is seeded so results are reproducible.
"""

from __future__ import annotations

import random


def bootstrap_ci(values: list[float], n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval for the mean of ``values``."""
    k = len(values)
    if k == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(k):
            s += values[rng.randrange(k)]
        means.append(s / k)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def ci_pct(values: list[float], **kw) -> list[float]:
    """Bootstrap CI expressed in percentage points, rounded."""
    lo, hi = bootstrap_ci(values, **kw)
    return [round(100 * lo, 1), round(100 * hi, 1)]


def paired_delta(a: list[float], b: list[float], n_boot: int = 2000,
                 seed: int = 0) -> dict:
    """Paired bootstrap for the difference in means (a - b) on the same items.

    Returns the observed delta, its 95% CI, a two-sided p-value, and whether the
    difference is significant at alpha=0.05. ``a`` and ``b`` must be aligned
    per-item scores (same questions, same order).
    """
    assert len(a) == len(b), "paired inputs must be the same length"
    k = len(a)
    if k == 0:
        return {"delta": 0.0, "ci95": [0.0, 0.0], "p_value": 1.0, "significant": False}
    diffs = [a[i] - b[i] for i in range(k)]
    observed = sum(diffs) / k
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(k):
            s += diffs[rng.randrange(k)]
        boots.append(s / k)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    # two-sided p: twice the smaller tail mass on the wrong side of zero
    p_le = sum(1 for x in boots if x <= 0) / n_boot
    p_ge = sum(1 for x in boots if x >= 0) / n_boot
    p = min(1.0, 2 * min(p_le, p_ge))
    return {
        "delta": round(100 * observed, 1),
        "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
        "p_value": round(p, 4),
        "significant": bool(lo > 0 or hi < 0),
    }
