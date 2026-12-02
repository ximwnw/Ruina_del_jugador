"""Transition matrix of the gambler's ruin chain and n-step distributions."""

import numpy as np


def transition_matrix(N, p=0.5):
    """(N+1) x (N+1) matrix P with P[i, j] = P(X_{t+1} = j | X_t = i)."""
    P = np.zeros((N + 1, N + 1))
    P[0, 0] = 1.0
    P[N, N] = 1.0
    for i in range(1, N):
        P[i, i + 1] = p
        P[i, i - 1] = 1 - p
    return P


def n_step_distribution(P, initial, n):
    """Distribution of X_n given the initial distribution (row vector pi_0 P^n).

    `initial` may be a probability vector or an integer starting state.
    """
    P = np.asarray(P, dtype=float)
    if np.isscalar(initial):
        pi0 = np.zeros(P.shape[0])
        pi0[int(initial)] = 1.0
    else:
        pi0 = np.asarray(initial, dtype=float)
    return pi0 @ np.linalg.matrix_power(P, n)
