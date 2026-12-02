"""Full capital paths, useful for plots and path-dependent risk metrics."""

import numpy as np


def generate_trajectories(i0, N, p=0.5, n_paths=20, max_steps=200, rng=None):
    """Return an array of shape (n_paths, max_steps + 1) with the capital over time.

    Once a path hits 0 or N it stays there (absorption).
    """
    rng = np.random.default_rng(rng)
    paths = np.empty((n_paths, max_steps + 1), dtype=np.int64)
    paths[:, 0] = i0
    for t in range(1, max_steps + 1):
        prev = paths[:, t - 1]
        active = (prev > 0) & (prev < N)
        steps = np.where(rng.random(n_paths) < p, 1, -1)
        paths[:, t] = prev + active * steps
    return paths
