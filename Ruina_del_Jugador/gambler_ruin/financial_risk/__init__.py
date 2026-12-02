"""Financial-risk extension (in progress).

Planned: capital_model.py (trader with stop-loss / profit target and random
returns) and portfolio_simulation.py (position sizing, Kelly fraction).
"""

from .risk_metrics import cvar, max_drawdown, probability_of_ruin, value_at_risk

__all__ = ["probability_of_ruin", "max_drawdown", "value_at_risk", "cvar"]
