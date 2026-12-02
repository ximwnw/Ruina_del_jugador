"""Plots comparing theory and Monte Carlo simulation."""

import matplotlib.pyplot as plt
import numpy as np

THEORY = "#1f4e79"
SIM = "#e07a1f"
UNFAIR = "#b8362b"
NEUTRAL = "gray"


def plot_win_probability(capitals, theory, simulated, err, title, reference=None, ax=None):
    """Theory curve + simulated points with error bars (optionally a fair-game reference)."""
    ax = ax or plt.gca()
    if reference is not None:
        ax.plot(capitals, reference, color=NEUTRAL, ls="--", lw=1.5, label="Fair game: $i/N$")
    ax.plot(capitals, theory, color=THEORY, lw=2, label="Theory")
    ax.errorbar(capitals, simulated, yerr=err, fmt="o", color=SIM, capsize=3,
                label="Monte Carlo (95% CI)")
    ax.set_xlabel("Initial capital $i$")
    ax.set_ylabel("P(reach $N$ before 0)")
    ax.set_title(title)
    ax.set_xticks(capitals)
    ax.grid(alpha=0.3)
    ax.legend()
    return ax


def plot_duration(capitals, series, ax=None):
    """series: list of (label, color, theory, simulated, err)."""
    ax = ax or plt.gca()
    for label, color, theory, sim, err in series:
        ax.plot(capitals, theory, color=color, lw=2, label=f"{label}: theory $(I-Q)^{{-1}}\\mathbf{{1}}$")
        ax.errorbar(capitals, sim, yerr=err, fmt="o", color=color, mfc="white", capsize=3,
                    label=f"{label}: Monte Carlo")
    ax.set_xlabel("Initial capital $i$")
    ax.set_ylabel("Expected number of rounds")
    ax.set_xticks(capitals)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return ax


def plot_trajectories(paths, N, ax=None, title="Sample paths"):
    ax = ax or plt.gca()
    for path in paths:
        color = THEORY if path[-1] == N else (UNFAIR if path[-1] == 0 else NEUTRAL)
        ax.step(np.arange(path.size), path, where="post", color=color, alpha=0.6, lw=1)
    ax.axhline(0, color="black", lw=1)
    ax.axhline(N, color="black", lw=1)
    ax.set_xlabel("Round")
    ax.set_ylabel("Capital")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    return ax


def plot_convergence(n, estimate, true_value, ax=None):
    """Running estimate (log x-axis) with the theoretical ±1.96 sqrt(h(1-h)/n) band."""
    ax = ax or plt.gca()
    band = 1.96 * np.sqrt(true_value * (1 - true_value) / n)
    ax.fill_between(n, true_value - band, true_value + band, color=THEORY, alpha=0.15,
                    label=r"$h \pm 1.96\sqrt{h(1-h)/n}$")
    ax.plot(n, estimate, color=SIM, lw=1, label="Running estimate")
    ax.axhline(true_value, color=THEORY, lw=1.5, label=f"Theory h = {true_value:.4f}")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Number of simulated games $n$")
    ax.set_ylabel("Estimated P(reach N)")
    ax.grid(alpha=0.3)
    ax.legend()
    return ax
