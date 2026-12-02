"""Exact (analytical) results for the gambler's ruin Markov chain."""

from .gambler_ruin import expected_duration, ruin_probability, win_probability
from .transition_matrix import n_step_distribution, transition_matrix
from .absorption_analysis import (
    absorption_probabilities,
    canonical_form,
    expected_steps,
    fundamental_matrix,
)

__all__ = [
    "win_probability", "ruin_probability", "expected_duration",
    "transition_matrix", "n_step_distribution",
    "canonical_form", "fundamental_matrix", "absorption_probabilities", "expected_steps",
]
