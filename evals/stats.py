"""Small, dependency-free statistics for eval results.

- bootstrap_ci: percentile bootstrap confidence interval for a mean
- cohen_kappa: agreement between two raters beyond chance (categorical)
- weighted_kappa: quadratic-weighted kappa for ordinal scores (e.g. 1-5)
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(values: Sequence[float], n_boot: int = 5000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high). Resample with replacement; percentile interval.

    Pass one value per independent unit (e.g. one pass rate per brief), not
    one per check: checks within a brief are correlated, and treating them
    as independent makes the interval look tighter than it is."""
    if not values:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(values)
    boots = sorted(mean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[min(int((1 - alpha / 2) * n_boot), n_boot - 1)]
    return mean(values), lo, hi


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def weighted_kappa(a: Sequence[int], b: Sequence[int], lo: int = 1, hi: int = 5) -> float:
    """Quadratic-weighted kappa: a 1-vs-5 disagreement costs more than 3-vs-4."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty score lists")
    k = hi - lo + 1
    n = len(a)
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b, strict=True):
        obs[x - lo][y - lo] += 1
    ra = [sum(row) for row in obs]
    rb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / ((k - 1) ** 2)
            num += w * obs[i][j]
            den += w * ra[i] * rb[j] / n
    return 1.0 if den == 0 else 1 - num / den
