"""Monte Carlo convergence: the error shrinks like 1/sqrt(n)."""

import _common  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from gambler_ruin.analysis.results_visualization import plot_convergence
from gambler_ruin.mathematical_model import win_probability
from gambler_ruin.monte_carlo import running_estimate

I0, N, P = 5, 10, 18 / 38
n, est = running_estimate(I0, N, P, n_games=100_000, rng=_common.SEED)
h = float(win_probability(I0, N, P))
for k in (100, 1_000, 10_000, 100_000):
    print(f"n = {k:>7,}: estimate = {est[k - 1]:.4f}, |error| = {abs(est[k - 1] - h):.4f}")

fig, ax = plt.subplots(figsize=(7, 4.5))
plot_convergence(n, est, h, ax=ax)
ax.set_title(f"Convergence of the Monte Carlo estimate (i = {I0}, N = {N}, p = 18/38)")
fig.tight_layout()
fig.savefig(_common.FIGURES / "convergence.png", dpi=150)
