"""Vanessa's moving average rule universe for GLD (moved from
04_models/rule_based/moving_average/rules.py; the rule code below is unchanged).

Layer A: plain rules, price versus SMA (fast window 1) and fast-versus-slow SMA crossovers.
Layer B: each layer A rule with one filter setting (band, delay or holding period).
Layer C: ensembles over all layer A and B rules (majority vote, fraction-in position).

Every signal is a pandas Series aligned with the price index. A value at date t uses
closes up to and including t only; 1 means "hold GLD", 0 means "hold cash".

The benchmark strategies at the bottom wrap this code in the common interface of
gold.models.base: the best plain rule and the best filtered rule are picked by training
Sharpe (as 05_backtest/moving_average.py does), and the two ensembles need no fitting.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

WINDOWS = [2, 5, 10, 15, 20, 25, 30, 40, 50]
BANDS = [0.001, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05]
DELAYS = [2, 3, 4, 5]
HOLDS = [5, 10, 25, 50]


@dataclass(frozen=True)
class Rule:
    """One rule: fast and slow SMA windows in trading days, plus an optional filter."""

    fast: int
    slow: int
    filter: str = "none"
    param: float = 0.0

    @property
    def layer(self) -> str:
        return "A" if self.filter == "none" else "B"

    @property
    def name(self) -> str:
        base = f"{self.fast}-{self.slow}"
        if self.filter == "band":
            return f"{base} band {self.param * 100:g}%"
        if self.filter == "delay":
            return f"{base} delay {int(self.param)}d"
        if self.filter == "hold":
            return f"{base} hold {int(self.param)}d"
        return base


def window_pairs() -> list[tuple[int, int]]:
    """The 45 (fast, slow) pairs: 9 price-versus-SMA and 36 fast-versus-slow."""
    return [(1, n) for n in WINDOWS] + list(combinations(WINDOWS, 2))


def rule_universe() -> list[Rule]:
    """All 765 rules: 45 plain (layer A) and 45 x 16 filtered (layer B)."""
    rules = []
    for fast, slow in window_pairs():
        rules.append(Rule(fast, slow))
        rules += [Rule(fast, slow, "band", b) for b in BANDS]
        rules += [Rule(fast, slow, "delay", d) for d in DELAYS]
        rules += [Rule(fast, slow, "hold", h) for h in HOLDS]
    return rules


def _band_state(fast: np.ndarray, slow: np.ndarray, band: float) -> np.ndarray:
    """Switch in above slow x (1 + band), out below slow x (1 - band), otherwise keep."""
    out = np.zeros(len(fast))
    state = 0.0
    for t in range(len(fast)):
        if np.isnan(slow[t]):
            state = 0.0
        elif fast[t] > slow[t] * (1 + band):
            state = 1.0
        elif fast[t] < slow[t] * (1 - band):
            state = 0.0
        out[t] = state
    return out


def _delay_state(raw: np.ndarray, valid: np.ndarray, d: int) -> np.ndarray:
    """Change position only after the raw signal has shown the new value for d days in a row."""
    out = np.zeros(len(raw))
    state, run_val, run_len = 0.0, None, 0
    for t in range(len(raw)):
        if not valid[t]:
            out[t] = 0.0
            continue
        if raw[t] == run_val:
            run_len += 1
        else:
            run_val, run_len = raw[t], 1
        if run_val != state and run_len >= d:
            state = run_val
        out[t] = state
    return out


def _hold_state(raw: np.ndarray, valid: np.ndarray, h: int) -> np.ndarray:
    """After each position change, keep the position for h days, then follow the raw signal."""
    out = np.zeros(len(raw))
    state, locked = 0.0, 0
    for t in range(len(raw)):
        if not valid[t]:
            out[t] = 0.0
            continue
        if locked > 0:
            locked -= 1
        elif raw[t] != state:
            state = raw[t]
            locked = h - 1
        out[t] = state
    return out


def rule_signal(close: pd.Series, rule: Rule, sma_cache: dict | None = None) -> pd.Series:
    """Signal s_t in {0, 1} for one rule, decided at the close of day t."""
    cache = sma_cache if sma_cache is not None else {}

    def sma(n: int) -> np.ndarray:
        if n not in cache:
            cache[n] = close.rolling(n).mean().to_numpy() if n > 1 else close.to_numpy()
        return cache[n]

    fast, slow = sma(rule.fast), sma(rule.slow)
    valid = ~np.isnan(slow) & ~np.isnan(fast)
    raw = np.where(valid & (fast > slow), 1.0, 0.0)
    if rule.filter == "band":
        sig = _band_state(fast, slow, rule.param)
    elif rule.filter == "delay":
        sig = _delay_state(raw, valid, int(rule.param))
    elif rule.filter == "hold":
        sig = _hold_state(raw, valid, int(rule.param))
    else:
        sig = raw
    return pd.Series(sig, index=close.index, name=rule.name)


def all_signals(close: pd.Series, rules: list[Rule]) -> pd.DataFrame:
    """Signals for every rule, one column per rule name."""
    cache: dict = {}
    return pd.concat([rule_signal(close, r, cache) for r in rules], axis=1)


def ensemble_positions(signals: pd.DataFrame) -> pd.DataFrame:
    """Layer C: majority vote (1 if more than half the rules are in) and fraction-in position."""
    frac = signals.mean(axis=1)
    return pd.DataFrame({
        "C vote": (frac > 0.5).astype(float),
        "C fraction": frac,
    })


TRAIN = ("2005-03-01", "2016-12-31")
TEST = ("2017-01-01", "2026-10-30")


def build(close: pd.Series):
    """Signals, positions and net returns for every rule, the two ensembles and buy-and-hold."""
    from gold.backtest.engine import strategy_returns
    rules = rule_universe()
    signals = all_signals(close, rules)
    bh = pd.Series(1.0, index=close.index, name="Buy-and-hold")
    signals = pd.concat([signals, ensemble_positions(signals), bh], axis=1)
    returns = strategy_returns(close, signals)
    positions = signals.shift(1).fillna(0.0)
    layer = ({r.name: r.layer for r in rules}
             | {"C vote": "C", "C fraction": "C", "Buy-and-hold": "BH"})
    ls_cols = [f"{f}-{s}" for f, s in window_pairs()]
    ls_returns = strategy_returns(close, signals[ls_cols], short_when_out=True)
    return signals, positions, returns, layer, ls_returns


# Benchmark strategies (common interface)

def _signals(data) -> pd.DataFrame:
    """All 765 rule signals plus the two ensembles, computed once per data object."""
    if "ma_signals" not in data.cache:
        rules = rule_universe()
        sig = all_signals(data.close, rules)
        data.cache["ma_signals"] = pd.concat([sig, ensemble_positions(sig)], axis=1)
        data.cache["ma_layer"] = {r.name: r.layer for r in rules}
    return data.cache["ma_signals"]


def _best(layer: str):
    def fit(data, train):
        from gold.backtest.engine import decision_returns
        sig = _signals(data)
        cols = [c for c, lay in data.cache["ma_layer"].items() if lay == layer]
        r = decision_returns(data.prices, sig[cols], execution="close").loc[train.to_numpy()]
        sharpe = r.mean() / r.std()
        return {"rule": sharpe.idxmax(), "train_sharpe": float(sharpe.max() * np.sqrt(252))}
    return fit


def _fixed(column: str):
    return lambda data, params: _signals(data)[params.get("rule", column)]


def strategies():
    from gold.models.base import Strategy, no_fit
    own, fam = "Vanessa", "moving average"
    return [
        Strategy("MA 1-10", own, fam, no_fit, _fixed("1-10"),
                 note="price vs 10 day SMA, the reference rule in the write-up"),
        Strategy("MA best plain", own, fam, _best("A"), _fixed(""),
                 note="best of 45 layer A rules by training Sharpe"),
        Strategy("MA best filtered", own, fam, _best("B"), _fixed(""),
                 note="best of 720 layer B rules by training Sharpe"),
        Strategy("MA vote", own, fam, no_fit, _fixed("C vote"),
                 note="long when more than half of the 765 rules are long"),
        Strategy("MA fraction", own, fam, no_fit, _fixed("C fraction"),
                 note="weight = share of the 765 rules that are long"),
    ]
