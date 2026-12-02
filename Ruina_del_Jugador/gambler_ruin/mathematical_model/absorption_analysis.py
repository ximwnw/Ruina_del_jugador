"""Absorbing-chain analysis via the fundamental matrix.

Reorder states as (transient, absorbing). Then

        | Q  R |
    P = |      |      Q: transient -> transient,  R: transient -> absorbing
        | 0  I |

F = (I - Q)^{-1}   fundamental matrix: F[a, b] = expected visits to b from a
B = F R            absorption probabilities
t = F 1            expected number of steps before absorption
"""

import numpy as np

from .transition_matrix import transition_matrix


def canonical_form(N, p=0.5):
    """Return (Q, R) for the gambler's ruin chain.

    Transient states: 1..N-1. Absorbing states (columns of R): [0, N].
    """
    P = transition_matrix(N, p)
    transient = np.arange(1, N)
    absorbing = np.array([0, N])
    return P[np.ix_(transient, transient)], P[np.ix_(transient, absorbing)]


def fundamental_matrix(N, p=0.5):
    """F = (I - Q)^{-1}, shape (N-1, N-1), rows/cols = states 1..N-1."""
    Q, _ = canonical_form(N, p)
    return np.linalg.inv(np.eye(N - 1) - Q)


def absorption_probabilities(N, p=0.5):
    """B = F R, shape (N-1, 2). Column 0: ruin, column 1: reach N."""
    _, R = canonical_form(N, p)
    return fundamental_matrix(N, p) @ R


def expected_steps(N, p=0.5):
    """Expected steps to absorption for every state 0..N (0 at the boundaries)."""
    t = fundamental_matrix(N, p) @ np.ones(N - 1)
    return np.concatenate([[0.0], t, [0.0]])
