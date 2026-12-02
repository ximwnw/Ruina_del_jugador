"""Part 1 — Fair game (p = 1/2): Monte Carlo vs h_i = i/N."""

import _common  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from gambler_ruin.analysis.results_visualization import plot_trajectories, plot_win_probability
from gambler_ruin.mathematical_model import win_probability
from gambler_ruin.monte_carlo import estimate_win_probability, generate_trajectories

N, P, N_GAMES = 10, 0.5, 10_000
rng = np.random.default_rng(_common.SEED)
capitals = np.arange(N + 1)

est = np.array([estimate_win_probability(i, N, P, N_GAMES, rng) for i in capitals])
sim, err = est[:, 0], est[:, 1]
theory = win_probability(capitals, N, P)

print(f"Fair game, N = {N}, {N_GAMES:,} games per initial capital\n")
print(f"{'i':>3} | {'theory i/N':>10} | {'Monte Carlo':>11} | {'diff':>8}")
print("-" * 42)
for i, h, s in zip(capitals, theory, sim):
    print(f"{i:>3} | {h:>10.4f} | {s:>11.4f} | {s - h:>+8.4f}")
print(f"\nMax |diff| = {np.max(np.abs(sim - theory)):.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
plot_trajectories(generate_trajectories(5, N, P, n_paths=15, max_steps=80, rng=rng), N, ax=ax1,
                  title="15 games starting at i = 5 (blue: goal, red: ruin)")
plot_win_probability(capitals, theory, sim, err, f"Fair game (p = 1/2, N = {N})", ax=ax2)
fig.tight_layout()
fig.savefig(_common.FIGURES / "part1_fair_game.png", dpi=150)
