"""How fast does the Monte Carlo estimate converge? (error ~ 1/sqrt(n))."""

import numpy as np

from .simulation import simulate_games


def running_estimate(i0, N, p=0.5, n_games=100_000, rng=None):
    """Running mean of the win indicator after 1, 2, ..., n_games games.

    Returns (n, estimate) arrays.
    """
    reached_goal, _ = simulate_games(i0, N, p, n_games, rng)
    n = np.arange(1, n_games + 1)
    return n, np.cumsum(reached_goal) / n
