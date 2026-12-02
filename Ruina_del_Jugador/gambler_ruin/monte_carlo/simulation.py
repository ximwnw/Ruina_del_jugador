"""Vectorized simulation of many independent games."""

import numpy as np


def simulate_games(i0, N, p=0.5, n_games=10_000, rng=None, max_rounds=10**7):
    """Play n_games independent games starting from capital i0.

    All games advance in parallel; only games still running are updated.

    Returns
    -------
    reached_goal : bool array, True if the game ended at N
    rounds       : int array, number of rounds each game lasted
    """
    rng = np.random.default_rng(rng)
    capital = np.full(n_games, i0, dtype=np.int64)
    rounds = np.zeros(n_games, dtype=np.int64)
    active = (capital > 0) & (capital < N)

    t = 0
    while active.any() and t < max_rounds:
        idx = np.flatnonzero(active)
        steps = np.where(rng.random(idx.size) < p, 1, -1)
        capital[idx] += steps
        rounds[idx] += 1
        active[idx] = (capital[idx] > 0) & (capital[idx] < N)
        t += 1

    return capital == N, rounds


def estimate_win_probability(i0, N, p=0.5, n_games=10_000, rng=None, z=1.96):
    """Monte Carlo estimate of h_i with a normal-approximation confidence interval.

    Returns (estimate, half_width).
    """
    reached_goal, _ = simulate_games(i0, N, p, n_games, rng)
    h = reached_goal.mean()
    return h, z * np.sqrt(h * (1 - h) / n_games)
