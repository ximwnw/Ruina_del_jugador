"""Standard risk metrics computed from simulated capital paths."""

import numpy as np


def probability_of_ruin(paths, ruin_level=0.0):
    """Fraction of paths that ever reach ruin_level or below."""
    paths = np.atleast_2d(paths)
    return np.mean((paths <= ruin_level).any(axis=1))


def max_drawdown(paths):
    """Largest peak-to-trough drop of each path, as a fraction of the peak."""
    paths = np.atleast_2d(np.asarray(paths, dtype=float))
    peaks = np.maximum.accumulate(paths, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peaks > 0, (peaks - paths) / peaks, 0.0)
    return dd.max(axis=1)


def value_at_risk(pnl, alpha=0.95):
    """VaR at level alpha: loss exceeded with probability 1 - alpha (positive number)."""
    return -np.quantile(np.asarray(pnl, dtype=float), 1 - alpha)


def cvar(pnl, alpha=0.95):
    """Conditional VaR (expected shortfall): average loss beyond the VaR."""
    pnl = np.asarray(pnl, dtype=float)
    var = value_at_risk(pnl, alpha)
    return -pnl[pnl <= -var].mean()
