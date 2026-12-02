"""Matrix results must agree with the closed-form formulas."""

import numpy as np
import pytest

from gambler_ruin.mathematical_model import (
    absorption_probabilities,
    expected_duration,
    expected_steps,
    fundamental_matrix,
    n_step_distribution,
    transition_matrix,
    win_probability,
)

PS = [0.3, 18 / 38, 0.5, 0.7]


@pytest.mark.parametrize("p", PS)
def test_rows_are_probability_distributions(p):
    P = transition_matrix(10, p)
    assert np.all(P >= 0)
    assert np.allclose(P.sum(axis=1), 1.0)


@pytest.mark.parametrize("p", PS)
def test_absorption_matches_formula(p):
    B = absorption_probabilities(10, p)
    assert np.allclose(B[:, 1], win_probability(np.arange(1, 10), 10, p))
    assert np.allclose(B.sum(axis=1), 1.0)


@pytest.mark.parametrize("p", PS)
def test_fundamental_matrix_duration_matches_formula(p):
    assert np.allclose(expected_steps(10, p), expected_duration(np.arange(11), 10, p))


def test_fundamental_matrix_symmetric_for_fair_game():
    F = fundamental_matrix(10, 0.5)
    assert np.allclose(F, F.T)


@pytest.mark.parametrize("p", PS)
def test_long_run_distribution_is_absorbed(p):
    # P^n concentrates on {0, N} with weights (1 - h_i, h_i)
    dist = n_step_distribution(transition_matrix(10, p), 4, 5000)
    h = win_probability(4, 10, p)
    assert dist[10] == pytest.approx(h, abs=1e-9)
    assert dist[0] == pytest.approx(1 - h, abs=1e-9)
