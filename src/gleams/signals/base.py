"""The Signal interface every method in GLEAMS follows.

A signal is one teammate's method turned into two daily numbers, both decided at the
close of day t from information up to t:

    score     conviction about GLD in [-1, 1]; 0 is neutral. Portfolios combine scores.
    position  the GLD weight in [0, 1] the method would hold on its own. This reproduces
              the teammate's original strategy.

Each signal has three steps:

    fitted = sig.fit(data, train)        learn thresholds, chosen rules or models from the
                                         training days only (train is a True/False mask)
    sig.score(data, fitted)              daily score over the whole price index
    sig.position(data, fitted)           daily standalone weight

Toy example: the trend signal "MA 1-10" has nothing to fit; on a day the close is above
its 10 day average its position is 1 and its score +1, otherwise 0 and -1.

Signals are made with gleams.signal(kind, **params); every keyword is a documented
parameter (docs/parameters.md). sig.params shows the settings in use.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np
import pandas as pd


def no_fit(data, train, **params) -> dict:
    """For rules with nothing to learn."""
    return {}


def position_to_score(pos: pd.Series) -> pd.Series:
    """Long/cash weight in [0, 1] -> score in [-1, 1] (fully long = +1, cash = -1)."""
    return (2 * pos - 1).clip(-1, 1)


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


@dataclass(frozen=True)
class Signal:
    name: str                          # display name, e.g. "MA vote"
    kind: str                          # registry key, e.g. "trend"
    owner: str
    family: str
    params: dict[str, Any]             # the user's settings (defaults filled in)
    fit_fn: Callable = no_fit          # (data, train, **params) -> fitted dict
    position_fn: Callable | None = None  # (data, fitted, **params) -> Series in [0, 1]
    score_fn: Callable | None = None     # (data, fitted, **params) -> Series in [-1, 1]
    needs: tuple[str, ...] = ("prices",)
    note: str = ""
    causal_only: bool = False          # True: fit ignores `train` and walks forward itself
    extra: dict = field(default_factory=dict, repr=False)

    def fit(self, data, train: pd.Series) -> dict:
        return self.fit_fn(data, train, **self.params) or {}

    def position(self, data, fitted: dict) -> pd.Series:
        p = self.position_fn(data, fitted, **self.params)
        return _align(p, data).clip(0, 1)

    def score(self, data, fitted: dict) -> pd.Series:
        if self.score_fn is None:
            return position_to_score(self.position(data, fitted))
        return _align(self.score_fn(data, fitted, **self.params), data).clip(-1, 1)

    def run(self, data, train: pd.Series) -> tuple[pd.Series, dict]:
        """Standalone use: fit on `train`, return (daily weight, fitted)."""
        fitted = self.fit(data, train)
        return self.position(data, fitted), fitted

    def with_params(self, name: str | None = None, **params) -> "Signal":
        unknown = set(params) - set(self.params)
        if unknown:
            raise TypeError(f"{self.kind} has no parameter(s) {sorted(unknown)}; "
                            f"valid: {sorted(self.params)}")
        return replace(self, params={**self.params, **params}, name=name or self.name)

    def describe(self) -> str:
        settings = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"{self.name} [{self.kind}, {self.owner}] ({settings})"


def _align(s: pd.Series, data) -> pd.Series:
    return pd.Series(s, dtype=float).reindex(data.close.index).fillna(0.0).astype(float)


def tanh_scale(x: pd.Series, scale: float) -> pd.Series:
    """Map an unbounded forecast to [-1, 1]: a forecast of one `scale` maps to about 0.76."""
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return np.tanh(x / scale)
