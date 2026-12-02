"""Monte Carlo must agree with theory within statistical error."""

import numpy as np
import pytest

from gambler_ruin.financial_risk import max_drawdown, probability_of_ruin
from gambler_ruin.mathematical_model import expected_duration, win_probability
from gambler_ruin.monte_carlo import estimate_win_probability, generate_trajectories, simulate_games


@pytest.mark.parametrize("p", [0.5, 18 / 38])
def test_win_probability_within_ci(p):
    h, hw = estimate_win_probability(4, 10, p, n_games=40_000, rng=1)
    # 4 standard errors -> false failure probability ~ 6e-5
    assert abs(h - win_probability(4, 10, p)) < hw / 1.96 * 4


@pytest.mark.parametrize("p", [0.5, 18 / 38])
def test_duration_within_ci(p):
    _, rounds = simulate_games(4, 10, p, n_games=40_000, rng=2)
    se = rounds.std(ddof=1) / np.sqrt(rounds.size)
    assert abs(rounds.mean() - expected_duration(4, 10, p)) < 4 * se


def test_reproducible_with_seed():
    a = simulate_games(3, 10, 0.5, 1000, rng=7)
    b = simulate_games(3, 10, 0.5, 1000, rng=7)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_trajectories_stay_absorbed():
    paths = generate_trajectories(5, 10, 0.5, n_paths=200, max_steps=300, rng=3)
    assert paths.min() >= 0 and paths.max() <= 10
    for path in paths:
        hit = np.flatnonzero((path == 0) | (path == 10))
        if hit.size:
            assert np.all(path[hit[0]:] == path[hit[0]])


def test_risk_metrics_on_paths():
    paths = generate_trajectories(5, 10, 0.5, n_paths=20_000, max_steps=2_000, rng=4)
    assert probability_of_ruin(paths) == pytest.approx(0.5, abs=0.02)
    assert np.allclose(max_drawdown(np.array([[1, 2, 1, 3]])), [0.5])
