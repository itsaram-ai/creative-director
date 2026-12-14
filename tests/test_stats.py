import math

import pytest

from evals.stats import bootstrap_ci, cohen_kappa, weighted_kappa


def test_bootstrap_ci_brackets_the_mean():
    m, lo, hi = bootstrap_ci([0, 1] * 20)
    assert m == 0.5 and lo < 0.5 < hi


def test_bootstrap_ci_of_constant_is_a_point():
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0, 1.0)


def test_cohen_kappa_known_values():
    assert cohen_kappa(["p", "r", "p", "r"], ["p", "r", "p", "r"]) == 1.0
    # Classic example: 20 items, agreement 0.7, chance 0.5 -> kappa 0.4
    a = ["y"] * 10 + ["n"] * 10
    b = ["y"] * 7 + ["n"] * 3 + ["y"] * 3 + ["n"] * 7
    assert math.isclose(cohen_kappa(a, b), 0.4)


def test_weighted_kappa_penalises_far_disagreement_more():
    truth = [1, 2, 3, 4, 5] * 4
    near = [min(x + 1, 5) for x in truth]
    far = [6 - x for x in truth]
    assert weighted_kappa(truth, truth) == pytest.approx(1.0)
    assert weighted_kappa(truth, near) > weighted_kappa(truth, far)
