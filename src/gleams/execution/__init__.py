"""Execution: how a target weight becomes trades. On hold.

Backtests fill at the next open (or the close, with execution="close") through
gleams.backtest.engine.decision_returns, at a cost of `cost_bp` per unit of weight traded.

A broker connection would plug in here later, taking the same daily target weight that
gl.signal_today() returns. Nothing in GLEAMS places orders.
"""

from __future__ import annotations

from typing import Protocol

import pandas as pd


class ExecutionModel(Protocol):
    def submit(self, target_weight: float, as_of: pd.Timestamp) -> dict: ...


EXECUTION_DEFAULTS = dict(
    execution="open",   # "open": fill at the next open (default) | "close": fill at today's close
    cost_bp=5.0,        # one-way cost in basis points per unit change in weight
)
