"""Common interface every strategy in the benchmark follows.

A strategy is two functions:

    fit(data, train) -> params      learn anything fitted (a threshold, a chosen rule, a
                                     model) from the training days only
    positions(data, params) -> pd.Series
                                     target GLD weight decided at the close of each day,
                                     indexed like data.close, using prices and features up
                                     to that day only

`train` is a boolean Series on data.close.index. It need not be one block of years:
the leave one year out protocol passes every year except the test year and its
neighbours. Weights are in [0, 1] (long or cash) unless a strategy says otherwise.

Timing is applied afterwards by gold.backtest.engine.decision_returns, so the strategy
never decides when its trade fills.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from gold.data.market import MarketData


@dataclass(frozen=True)
class Strategy:
    name: str
    owner: str
    family: str
    fit: Callable[[MarketData, pd.Series], dict]
    positions: Callable[[MarketData, dict], pd.Series]
    needs: tuple[str, ...] = ("prices",)
    note: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)

    def run(self, data: MarketData, train: pd.Series) -> tuple[pd.Series, dict]:
        params = self.fit(data, train)
        pos = self.positions(data, params).reindex(data.close.index).fillna(0.0).astype(float)
        return pos, params


def no_fit(data: MarketData, train: pd.Series) -> dict:
    """For rules with nothing to learn."""
    return {}


def hold_every(target: pd.Series, every: int, start: pd.Timestamp | None = None) -> pd.Series:
    """Rebalance only every `every` sessions, counting from `start`; hold in between.

    Siyuan's weekly rules and five session GBDT trade on a fixed five session calendar.
    """
    target = target.copy()
    first = target.first_valid_index() if start is None else start
    n = pd.Series(range(len(target)), index=target.index)
    anchor = int(n.loc[first]) if first is not None else 0
    keep = ((n - anchor) % every == 0) & (n >= anchor)
    return target.where(keep).ffill().fillna(0.0)
