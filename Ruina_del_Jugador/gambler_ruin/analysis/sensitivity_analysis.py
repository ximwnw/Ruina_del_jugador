"""How do the results change with p and N?"""

import numpy as np

from ..mathematical_model import expected_duration, win_probability


def win_probability_grid(p_values, N_values, start_fraction=0.5):
    """h for every (p, N) pair, starting at round(start_fraction * N).

    Returns an array of shape (len(p_values), len(N_values)).
    """
    grid = np.empty((len(p_values), len(N_values)))
    for a, p in enumerate(p_values):
        for b, N in enumerate(N_values):
            grid[a, b] = win_probability(round(start_fraction * N), N, p)
    return grid


def goal_distance_effect(p, N_values):
    """Win probability starting halfway (i = N/2) as the goal N grows."""
    N_values = np.asarray(N_values)
    return win_probability(N_values // 2, N_values, p)


def duration_vs_p(i, N, p_values):
    """Expected duration from capital i as a function of p."""
    return np.array([expected_duration(i, N, p) for p in p_values])
