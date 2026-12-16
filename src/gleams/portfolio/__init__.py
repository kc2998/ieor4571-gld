"""Portfolio construction: turn one or more signals into a daily GLD weight.

    port = gl.portfolio(gl.signal("ma_vote"), sizing="vol_target", vol_target=0.15)
    ens  = gl.portfolio(gl.suite(["ma_vote", "v1_ewma", "arima"]), combine="factor", shrink=0.5)

Steps, all fitted on the training days only:
    1. fit every signal and get its daily score in [-1, 1]
    2. combine the scores into one (gleams.portfolio.combine): single, equal, inverse_vol,
       factor or regime. factor and regime are stacked: members are refit on the earlier
       training days and the combiner learns from their scores on the held-back later days
    3. size: long_cash (1 when the combined score is above `threshold`, else 0), linear
       ((score + 1) / 2), or vol_target (long_cash times min(cap, target vol / forecast vol))
    4. risk limits (gleams.risk): max and min weight, optional drawdown limit

A Portfolio runs anywhere a Signal does (gl.run, gl.benchmark). Members whose input data
is missing are dropped with a note when skip_missing is True.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from gleams.portfolio.combine import COMBINERS, STACKED, describe
from gleams.risk import RISK_DEFAULTS, apply as apply_risk
from gleams.signals.base import Signal

PORTFOLIO_DEFAULTS = dict(
    combine="auto",        # "auto" (single for one signal, equal otherwise) | "single" | "equal"
                           # | "inverse_vol" | "factor" | "regime"
    sizing="long_cash",    # "long_cash" | "linear" | "vol_target"
    threshold=0.0,         # long_cash and vol_target: hold GLD when the combined score > threshold
    vol_target=None,       # vol_target sizing: annual vol to aim for; None = training realized vol
    estimator="ewma",      # vol_target sizing: "ewma" | "garch"
    halflife=20,           # EWMA half-life (vol_target sizing and the regime combiner)
    cap=1.0,               # vol_target sizing: largest weight before risk limits
    shrink=0.5,            # factor and regime combiners: ridge strength (0 = plain least squares)
    stack_share=0.3,       # factor and regime: last share of training days held back to learn the
                           # weights from members fitted on the earlier days (0 = no stacking)
    execution="open",      # timing used when fitting combiners: "open" | "close"
    skip_missing=True,     # drop members whose data is missing instead of failing
    **RISK_DEFAULTS,       # max_weight, min_weight, drawdown_limit, drawdown_weight, cooldown
)


@dataclass
class Portfolio:
    signals: list[Signal]
    params: dict
    name: str
    owner: str = "team"
    family: str = "portfolio"
    note: str = ""
    extra: dict = field(default_factory=dict, repr=False)

    @property
    def needs(self) -> tuple[str, ...]:
        """A portfolio needs prices only: members with missing inputs are dropped."""
        if self.params["skip_missing"]:
            return ("prices",)
        return tuple(dict.fromkeys(n for s in self.signals for n in s.needs))

    @property
    def causal_only(self) -> bool:
        return False

    def members(self, data) -> list[Signal]:
        return [s for s in self.signals if data.has(s.needs)] if self.params["skip_missing"] else self.signals

    def fit_scores(self, data, train, members=None):
        members = members if members is not None else self.members(data)
        if not members:
            raise ValueError(f"{self.name}: no member signal has its data")
        fitted, scores, positions = {}, {}, {}
        for s in members:
            start = data.available_from(s.needs)
            f = s.fit(data, train & (train.index >= start))
            fitted[s.name] = f
            scores[s.name] = s.score(data, f)
            positions[s.name] = s.position(data, f)
        return members, fitted, pd.DataFrame(scores), pd.DataFrame(positions)

    def run(self, data, train: pd.Series):
        p = self.params
        members, fitted, S, P = self.fit_scores(data, train)
        how = p["combine"]
        if how == "auto":
            how = "single" if len(members) == 1 else "equal"
        kw = dict(shrink=p["shrink"], execution=p["execution"], halflife=p["halflife"])
        if how == "single":
            if len(members) != 1:
                raise ValueError("combine='single' needs exactly one signal")
            c, info = S.iloc[:, 0], {"weights": {members[0].name: 1.0}}
        else:
            fit, apply = COMBINERS[how]
            learn_S, learn_P, learn_days = S, P, train
            if how in STACKED and p["stack_share"] > 0:
                # Stacking: members fitted on the earlier training days, scored on the held-back
                # later days; the combiner learns its weights only from those held-back scores.
                days = train[train].index
                cut = days[int(len(days) * (1 - p["stack_share"]))]
                early = train & (train.index < cut)
                _, _, learn_S, learn_P = self.fit_scores(data, early, members)
                learn_days = train & (train.index >= cut)
            state = fit(learn_S, learn_P, learn_days, data, **kw)
            c, info = apply(S, state, data, **kw), describe(how, state)
        weight, sizing = self._size(data, train, c)
        weight = apply_risk(weight, data, p["max_weight"], p["min_weight"], p["drawdown_limit"],
                            p["drawdown_weight"], p["cooldown"], p["execution"])
        dropped = [s.name for s in self.signals if s not in members]
        out = {"combine": how, "members": [s.name for s in members], "dropped": dropped,
               "score": c, "member_fitted": fitted, **info, **sizing}
        return weight.fillna(0.0), out

    def _size(self, data, train, c: pd.Series):
        p = self.params
        if p["sizing"] == "linear":
            return ((c + 1) / 2).clip(0, 1), {}
        base = (c > p["threshold"]).astype(float)
        if p["sizing"] == "long_cash":
            return base, {}
        if p["sizing"] == "vol_target":
            from gleams.signals.volatility_timing import TRADING_DAYS, v2_target, vol_forecast
            target = p["vol_target"]
            if target is None:
                r = data.close.pct_change().loc[train.to_numpy()].dropna()
                target = float(r.std() * np.sqrt(TRADING_DAYS))
            vhat = vol_forecast(data, p["estimator"], p["halflife"])
            return base * v2_target(vhat, target, cap=p["cap"]), {"vol_target": float(target)}
        raise ValueError(f"unknown sizing {p['sizing']!r}")

    def score(self, data, fitted) -> pd.Series:
        return fitted["score"]

    def describe(self) -> str:
        p = {k: v for k, v in self.params.items() if PORTFOLIO_DEFAULTS.get(k) != v}
        return f"{self.name}: {', '.join(s.name for s in self.signals)} ({p or 'defaults'})"


def portfolio(signals, name: str | None = None, **params) -> Portfolio:
    """Build a portfolio from a Signal, a preset name, or a list of either."""
    from gleams.signals import signal as make_signal
    if isinstance(signals, (Signal, str)):
        signals = [signals]
    signals = [s if isinstance(s, Signal) else make_signal(s) for s in signals]
    unknown = set(params) - set(PORTFOLIO_DEFAULTS)
    if unknown:
        raise TypeError(f"portfolio has no parameter(s) {sorted(unknown)}; valid: {sorted(PORTFOLIO_DEFAULTS)}")
    p = {**PORTFOLIO_DEFAULTS, **params}
    if p["combine"] not in ("auto", "single", *COMBINERS):
        raise ValueError(f"unknown combine {p['combine']!r}")
    if name is None:
        if len(signals) == 1:
            name = signals[0].name + ("" if p["sizing"] == "long_cash" else f" + {p['sizing']}")
        else:
            how = "equal" if p["combine"] == "auto" else p["combine"]
            name = f"Ensemble {how} ({len(signals)})"
    return Portfolio(signals, p, name)
