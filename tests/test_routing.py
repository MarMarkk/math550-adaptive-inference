import numpy as np
import pytest

from adaptive_inference.routing import Split, fixed_mixture, oracle, pick

SPLIT = Split(fit=np.array([0, 1]), cal=np.array([0, 1, 2, 3]))


def test_oracle_buys_cheapest_recoveries_first():
    correct = np.array([[True, True], [False, True], [False, True], [False, False]])
    cost = np.array([[1, 5], [1, 3], [1, 9], [1, 2]])
    # Base spend 4; recoveries cost 2 and 8 extra.
    assert oracle(correct, cost, budget=4 / 4) == pytest.approx(1 / 4)
    assert oracle(correct, cost, budget=6 / 4) == pytest.approx(2 / 4)
    assert oracle(correct, cost, budget=14 / 4) == pytest.approx(3 / 4)


def test_pick_prefers_accuracy_within_budget_and_cheapest_otherwise():
    correct = np.array([[0, 1], [0, 1], [1, 1], [0, 0]], dtype=bool)
    cost = np.array([[1, 10]] * 4)
    accept, expensive = np.zeros(4, int), np.ones(4, int)
    assert pick([accept, expensive], correct, cost, cap=10, split=SPLIT) is expensive
    assert pick([accept, expensive], correct, cost, cap=5, split=SPLIT) is accept
    assert pick([expensive], correct, cost, cap=0, split=SPLIT) is expensive


def test_fixed_mixture_interpolates_to_the_budget():
    correct = np.zeros((4, 5), dtype=bool)
    correct[:, 2] = True  # only SC-5 is ever right
    cost = np.tile([10, 30, 50, 40, 20], (4, 1))
    i, j, w = fixed_mixture(correct, cost, cap=30, split=SPLIT)
    assert (i, j) == (0, 2)
    assert w == pytest.approx(0.5)
