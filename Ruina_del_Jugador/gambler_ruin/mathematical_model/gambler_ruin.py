"""Closed-form formulas for the gambler's ruin.

Model
-----
A gambler holds capital i in {0, 1, ..., N}. Each round they bet 1 unit:
    win  (+1) with probability p
    lose (-1) with probability q = 1 - p
States 0 (ruin) and N (goal) are absorbing.

Formulas (r = q / p)
--------------------
Probability of reaching N before 0:
    fair   (p = 1/2): h_i = i / N
    unfair (p != 1/2): h_i = (1 - r^i) / (1 - r^N)

Expected number of rounds until absorption:
    fair   (p = 1/2): t_i = i (N - i)
    unfair (p != 1/2): t_i = i / (q - p) - (N / (q - p)) * h_i
"""

import numpy as np


def _check(N, p):
    if np.any(np.asarray(N) < 1):
        raise ValueError("N must be >= 1")
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")


def win_probability(i, N, p=0.5):
    """Probability h_i of reaching N before 0 starting from capital i."""
    _check(N, p)
    i = np.asarray(i, dtype=float)
    if np.isclose(p, 0.5):
        return i / N
    r = (1 - p) / p
    # clip and +0.0 avoid tiny negative values / "-0.0" from floating point
    return np.clip((1 - r**i) / (1 - r**N), 0.0, 1.0) + 0.0


def ruin_probability(i, N, p=0.5):
    """Probability of hitting 0 before N starting from capital i."""
    return 1.0 - win_probability(i, N, p)


def expected_duration(i, N, p=0.5):
    """Expected number of rounds until the game ends (closed form)."""
    _check(N, p)
    i = np.asarray(i, dtype=float)
    if np.isclose(p, 0.5):
        return i * (N - i)
    q = 1 - p
    return i / (q - p) - (N / (q - p)) * win_probability(i, N, p)
