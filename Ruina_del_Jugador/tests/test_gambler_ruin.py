"""Closed-form formulas: known values and edge cases."""

import numpy as np
import pytest

from gambler_ruin.mathematical_model import expected_duration, ruin_probability, win_probability


def test_fair_game_is_linear():
    assert np.allclose(win_probability(np.arange(11), 10, 0.5), np.arange(11) / 10)


def test_hand_computed_example_N3():
    # Worked by hand: N = 3, start at 1, fair game -> h_1 = 1/3
    assert win_probability(1, 3, 0.5) == pytest.approx(1 / 3)


@pytest.mark.parametrize("p", [0.3, 18 / 38, 0.5, 0.6])
def test_boundaries(p):
    assert win_probability(0, 10, p) == 0.0
    assert win_probability(10, 10, p) == pytest.approx(1.0)
    assert expected_duration(0, 10, p) == pytest.approx(0.0)
    assert expected_duration(10, 10, p) == pytest.approx(0.0, abs=1e-9)


def test_ruin_complements_win():
    i = np.arange(11)
    assert np.allclose(win_probability(i, 10, 0.4) + ruin_probability(i, 10, 0.4), 1.0)


def test_fair_duration():
    assert expected_duration(5, 10, 0.5) == 25


def test_invalid_inputs():
    with pytest.raises(ValueError):
        win_probability(1, 10, 1.5)
    with pytest.raises(ValueError):
        win_probability(1, 0, 0.5)
