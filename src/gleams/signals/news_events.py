"""Vanessa's headline factor event rules for GLD (rule code moved unchanged from
studies/news_regimes/news_event_rules.py).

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

from gleams.features.news_topics import NEWS_FEATURES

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


# GLEAMS signal: "news_events"

NEWS_EVENTS_DEFAULTS = dict(
    action="buy",           # "buy": cash, long for H days after a firing; "sell": long, cash for H days
    threshold_share=4 / 7,  # share of training news days used to set thresholds; the rest picks the rule
    min_events=MIN_EVENTS,  # a rule needs this many onsets in both parts of training
    min_news_days=250,      # fewer training days with news than this: no rule is picked
)


def _news_fit(data, train, action, threshold_share, min_events, min_news_days):
    from gleams.backtest.engine import decision_returns
    from gleams.portfolio.combine import _purged
    f = data.news
    days = train & f["news_available"]
    idx = days[days].index
    if len(idx) < min_news_days:
        return {"rule": None, "reason": f"fewer than {min_news_days} training days with news"}
    cut = idx[int(len(idx) * threshold_share)]
    early = days & (days.index < cut)
    late = days & (days.index >= cut) & _purged(train, span=3)
    _, rules = all_rules(f, early)
    best, best_mean = None, -np.inf
    for name, rule in rules.items():
        if rule["action"] != action:
            continue
        if onsets(rule["fired"], early) < min_events or onsets(rule["fired"], late) < min_events:
            continue
        r = decision_returns(data.prices, rule["pos"], execution="open").iloc[:, 0]
        m = r.loc[late.reindex(r.index, fill_value=False)].mean()
        if m > best_mean:
            best, best_mean = name, m
    if best is None:
        return {"rule": None, "reason": f"no rule with {min_events} onsets in both parts"}
    spec = rules[best]
    return {"rule": best, "selection_annual_mean": best_mean * 252,
            **{k: spec[k] for k in ["factor", "signal", "direction", "quantiles", "hold"]},
            "early_mask": early}


def _news_position(data, fitted, action, **_):
    base, on = ACTIONS[action]
    if fitted.get("rule") is None:
        return pd.Series(base, index=data.close.index)
    _, rules = all_rules(data.news, fitted["early_mask"])
    return rules[fitted["rule"]]["pos"]


def make_news_events(name=None, **params):
    from gleams.signals.base import Signal
    p = {**NEWS_EVENTS_DEFAULTS, **params}
    if p["action"] not in ACTIONS:
        raise ValueError("action must be 'buy' or 'sell'")
    return Signal(name or f"News event {p['action']}", "news_events", "Vanessa", "news", p,
                  _news_fit, _news_position, needs=("news",),
                  note="best of 208 headline factor event rules for the chosen action")


KINDS = {"news_events": (make_news_events, NEWS_EVENTS_DEFAULTS)}
PRESETS = {"news_event_buy": ("news_events", dict(action="buy"), "News event buy"),
           "news_event_sell": ("news_events", dict(action="sell"), "News event sell")}
