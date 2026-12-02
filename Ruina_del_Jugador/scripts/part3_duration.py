"""Part 3 — Expected duration: fundamental matrix (I - Q)^-1 vs Monte Carlo."""

import _common  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from gambler_ruin.analysis.results_visualization import THEORY, UNFAIR, plot_duration
from gambler_ruin.mathematical_model import expected_steps, fundamental_matrix
from gambler_ruin.monte_carlo import simulate_games

N, N_GAMES = 10, 10_000
rng = np.random.default_rng(_common.SEED)
capitals = np.arange(N + 1)
series = []

for label, p, color in [("Fair (p = 1/2)", 0.5, THEORY), ("Roulette (p = 18/38)", 18 / 38, UNFAIR)]:
    theory = expected_steps(N, p)
    sim, err = np.zeros(N + 1), np.zeros(N + 1)
    for k, i in enumerate(capitals):
        _, rounds = simulate_games(i, N, p, N_GAMES, rng)
        sim[k] = rounds.mean()
        err[k] = 1.96 * rounds.std(ddof=1) / np.sqrt(N_GAMES)
    series.append((label, color, theory, sim, err))

    print(f"\n{label}, N = {N}")
    print(f"{'i':>3} | {'(I-Q)^-1 1':>10} | {'Monte Carlo':>11} | {'diff':>8}")
    print("-" * 42)
    for i, t, s in zip(capitals, theory, sim):
        print(f"{i:>3} | {t:>10.3f} | {s:>11.3f} | {s - t:>+8.3f}")

np.set_printoptions(precision=1, suppress=True, linewidth=120)
print("\nFundamental matrix F = (I - Q)^-1, fair game, N = 10 (states 1..9):")
print(fundamental_matrix(N, 0.5))

fig, ax = plt.subplots(figsize=(7, 4.5))
plot_duration(capitals, series, ax=ax)
ax.set_title(f"Expected game duration (N = {N})")
fig.tight_layout()
fig.savefig(_common.FIGURES / "part3_duration.png", dpi=150)
