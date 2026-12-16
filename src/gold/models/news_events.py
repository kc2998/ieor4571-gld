"""Vanessa's headline factor event rules for GLD (rule code moved unchanged from
04_models/rule_based/news_event_rules.py).

A rule fires on decision date t when a factor's signal passes a threshold fixed on
training values: "change" is the five-session share minus the share of the preceding,
non-overlapping five sessions; "level" is the share itself. A "buy" rule is in cash and
goes long for the next H intervals after a firing; a "sell" rule is long and goes to
cash for the next H intervals. Positions are long/cash in [0, 1].

In Vanessa's run, thresholds come from 2016-2019, the best buy rule and best sell rule
are picked on 2020-2022 by net annual mean return (only rules with at least 10 onsets in
both periods), and 2023-2026 is the test. The benchmark wrapper keeps that design inside
any training set: the first 4/7 of the training days with news set thresholds and the
last 3/7 pick the rule.
"""

import itertools

import numpy as np
import pandas as pd

from gold.features.news_topics import NEWS_FEATURES

FACTORS = NEWS_FEATURES
SIGNALS = ["change", "level"]
DIRECTIONS = ["jump", "drop"]
QUANTILES = {"90/10": (.90, .10), "95/5": (.95, .05)}
ACTIONS = {"buy": (0., 1.), "sell": (1., 0.)}
HOLDS = [5, 20]
MIN_EVENTS = 10


def signal(f, factor, kind):
    s = f[factor]
    return s - s.shift(5) if kind == "change" else s


def trigger(sig, direction, hi, lo):
    fired = sig.gt(hi) if direction == "jump" else sig.lt(lo)
    return fired & sig.notna()


def onsets(fired, mask):
    starts = fired & ~fired.shift(1, fill_value=False)
    return int(starts.loc[mask].sum())


def position(fired, hold, base, on):
    """Event position for the H decision dates starting at each firing; base otherwise."""
    n = np.arange(len(fired))
    last = pd.Series(np.where(fired.to_numpy(), n, np.nan), index=fired.index).ffill()
    active = (n - last.to_numpy()) < hold
    return pd.Series(np.where(active, on, base), index=fired.index)


def rule_name(factor, kind, direction, q, action, hold):
    return f"{action}_{factor}_{kind}_{direction}_{q.replace('/', '-')}_h{hold}"


def all_rules(f, train):
    """Thresholds (from training dates only) and positions of every rule in the grid."""
    thresholds, rules = [], {}
    for factor, kind in itertools.product(FACTORS, SIGNALS):
        sig = signal(f, factor, kind)
        values = sig.loc[train].dropna()
        for q, (qh, ql) in QUANTILES.items():
            hi, lo = float(values.quantile(qh)), float(values.quantile(ql))
            for direction in DIRECTIONS:
                fired = trigger(sig, direction, hi, lo)
                thresholds.append(dict(factor=factor, signal=kind, quantiles=q, direction=direction,
                                       threshold=hi if direction == "jump" else lo, training_values=len(values), fired=fired))
                for action, hold in itertools.product(ACTIONS, HOLDS):
                    base, on = ACTIONS[action]
                    rules[rule_name(factor, kind, direction, q, action, hold)] = dict(
                        factor=factor, signal=kind, direction=direction, quantiles=q, action=action, hold=hold,
                        fired=fired, pos=position(fired, hold, base, on))
    return thresholds, rules


# Benchmark strategies (common interface)

THRESHOLD_SHARE = 4 / 7


def _fit(action):
    def fit(data, train):
        from gold.backtest.engine import decision_returns
        f = data.news
        days = train & f["news_available"]
        idx = days[days].index
        if len(idx) < 250:
            return {"rule": None, "reason": "fewer than 250 training days with news"}
        cut = idx[int(len(idx) * THRESHOLD_SHARE)]
        early = days & (days.index < cut)
        late = days & (days.index >= cut)
        _, rules = all_rules(f, early)
        best, best_mean = None, -np.inf
        for name, rule in rules.items():
            if rule["action"] != action:
                continue
            if onsets(rule["fired"], early) < MIN_EVENTS or onsets(rule["fired"], late) < MIN_EVENTS:
                continue
            r = decision_returns(data.prices, rule["pos"], execution="open").iloc[:, 0]
            m = r.loc[late.to_numpy()].mean()
            if m > best_mean:
                best, best_mean = name, m
        if best is None:
            return {"rule": None, "reason": "no rule with 10 onsets in both parts"}
        spec = rules[best]
        return {"rule": best, "selection_annual_mean": best_mean * 252,
                **{k: spec[k] for k in ["factor", "signal", "direction", "quantiles", "hold"]},
                "early_mask": early}
    return fit


def _positions(action):
    def positions(data, params):
        base, on = ACTIONS[action]
        if params.get("rule") is None:
            return pd.Series(base, index=data.close.index)
        _, rules = all_rules(data.news, params["early_mask"])
        return rules[params["rule"]]["pos"]
    return positions


def strategies():
    from gold.models.base import Strategy
    own, fam = "Vanessa", "news events"
    return [
        Strategy("News event buy", own, fam, _fit("buy"), _positions("buy"), needs=("news",),
                 note="cash, long for H days after a headline factor fires (best of 208)"),
        Strategy("News event sell", own, fam, _fit("sell"), _positions("sell"), needs=("news",),
                 note="long, cash for H days after a headline factor fires (best of 208)"),
    ]
