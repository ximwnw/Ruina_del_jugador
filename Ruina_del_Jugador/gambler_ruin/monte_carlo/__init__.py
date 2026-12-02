"""Monte Carlo simulation of the gambler's ruin."""

from .simulation import estimate_win_probability, simulate_games
from .trajectory_generation import generate_trajectories
from .convergence_analysis import running_estimate

__all__ = ["simulate_games", "estimate_win_probability",
           "generate_trajectories", "running_estimate"]
