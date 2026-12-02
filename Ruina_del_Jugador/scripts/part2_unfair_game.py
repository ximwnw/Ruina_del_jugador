"""Part 2 — Unfair game (American roulette, p = 18/38)."""

import _common  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from gambler_ruin.analysis.results_visualization import NEUTRAL, THEORY, plot_win_probability
from gambler_ruin.analysis.sensitivity_analysis import goal_distance_effect
from gambler_ruin.mathematical_model import win_probability
from gambler_ruin.monte_carlo import estimate_win_probability

N, P, N_GAMES = 10, 18 / 38, 10_000
rng = np.random.default_rng(_common.SEED)
capitals = np.arange(N + 1)

est = np.array([estimate_win_probability(i, N, P, N_GAMES, rng) for i in capitals])
sim, err = est[:, 0], est[:, 1]
theory = win_probability(capitals, N, P)
fair = win_probability(capitals, N, 0.5)

print(f"Roulette (p = 18/38 = {P:.4f}), N = {N}, {N_GAMES:,} games\n")
print(f"{'i':>3} | {'fair i/N':>8} | {'theory':>8} | {'Monte Carlo':>11} | {'diff':>8}")
print("-" * 50)
for i, f, h, s in zip(capitals, fair, theory, sim):
    print(f"{i:>3} | {f:>8.4f} | {h:>8.4f} | {s:>11.4f} | {s - h:>+8.4f}")
print(f"\nMax |diff| = {np.max(np.abs(sim - theory)):.4f}")

goals = np.arange(2, 101, 2)
half = goal_distance_effect(P, goals)
print("\nStarting halfway (i = N/2):")
for Ng in (10, 20, 50, 100):
    print(f"  N = {Ng:>3}: P(reach N) = {win_probability(Ng // 2, Ng, P):.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
plot_win_probability(capitals, theory, sim, err, f"Roulette (p = 18/38) vs fair game, N = {N}",
                     reference=fair, ax=ax1)
ax2.plot(goals, np.full(goals.size, 0.5), color=NEUTRAL, ls="--", label="Fair game")
ax2.plot(goals, half, color=THEORY, lw=2, label="Roulette")
ax2.set(xlabel="Goal $N$ (starting at $N/2$)", ylabel="P(reach N)",
        title="A small edge compounds", ylim=(0, 0.55))
ax2.grid(alpha=0.3)
ax2.legend()
fig.tight_layout()
fig.savefig(_common.FIGURES / "part2_unfair_game.png", dpi=150)
