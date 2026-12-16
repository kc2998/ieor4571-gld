"""Siyuan's macro and technical rule strategies for GLD (rule_signals moved unchanged
from studies/macro_factors/run_macro_rule_backtest.py).

Rules, decided at the close of day t from Siyuan's feature panel:

- MA_50_200: long when the 50 day SMA is above the 200 day SMA.
- Yield_USD: 0%, 50% or 100% GLD, half for a falling 20 day real yield and half for a
  falling 20 day UUP return.
- MA_Macro: MA_50_200 times Yield_USD.
- Regime_Aware: in high VIX, long when 20 day breakeven inflation fell; in low VIX, long
  when GLD's 20 day return was negative (a reversal).

Siyuan's primary version rebalances every five sessions; the benchmark keeps that.
"""

import numpy as np
import pandas as pd

RULE_FEATURES = ['gld_ma_cross_50_200', 'real_yield_chg_20d', 'uup_ret_20d',
                 'breakeven_inflation_chg_20d', 'high_vix', 'gld_ret_20d']


def rule_signals(d):
    """Return target GLD weights indexed by the signal date, not execution date."""
    cols = ['gld_ma_cross_50_200', 'real_yield_chg_20d', 'uup_ret_20d',
            'breakeven_inflation_chg_20d', 'high_vix', 'gld_ret_20d']
    if not np.isfinite(d[cols].to_numpy(dtype=float)).all():
        raise ValueError('Rule features are missing or nonfinite')
    if not d['high_vix'].isin([0, 1]).all():
        raise ValueError('Invalid VIX regime')
    trend = d['gld_ma_cross_50_200'].gt(0).astype(float)
    macro = (d['real_yield_chg_20d'].lt(0).astype(float)
             + d['uup_ret_20d'].lt(0).astype(float)) / 2
    # Training EDA hypothesis: reversal in low VIX; negative inflation-change
    # relationship in high VIX. Zero change is classified as no long signal.
    regime = np.where(d['high_vix'].eq(1),
                      d['breakeven_inflation_chg_20d'].lt(0), d['gld_ret_20d'].lt(0))
    return pd.DataFrame({'Buy_and_Hold': 1.0, 'Fixed_50pct': 0.5,
                         'MA_50_200': trend, 'Yield_USD': macro,
                         'MA_Macro': trend * macro,
                         'Regime_Aware': regime.astype(float)}, index=d.index)


# GLEAMS signal: "macro_rules"

MACRO_RULES_DEFAULTS = dict(
    rule="ma_macro",      # "ma_50_200" | "yield_usd" | "ma_macro" | "regime_aware"
    rebalance_every=5,    # sessions between rebalances (Siyuan's primary: weekly = 5)
)
_COLUMNS = {"ma_50_200": "MA_50_200", "yield_usd": "Yield_USD", "ma_macro": "MA_Macro",
            "regime_aware": "Regime_Aware"}


def _ready(data) -> pd.Series:
    m = data.macro
    return m['features_ready'] & np.isfinite(m[RULE_FEATURES].astype(float)).all(axis=1)


def _macro_position(data, fitted, rule, rebalance_every):
    from gleams.signals.base import hold_every
    key = ("macro_rule_signals", rebalance_every)
    if key not in data.cache:
        ready = _ready(data)
        sig = rule_signals(data.macro.loc[ready]).reindex(data.close.index)
        start = ready[ready].index.min()
        data.cache[key] = sig.apply(lambda s: hold_every(s, rebalance_every, start))
    return data.cache[key][_COLUMNS[rule]]


def make_macro_rules(name=None, **params):
    from gleams.signals.base import Signal, no_fit
    p = {**MACRO_RULES_DEFAULTS, **params}
    if p["rule"] not in _COLUMNS:
        raise ValueError(f"unknown macro rule {p['rule']!r}; options {sorted(_COLUMNS)}")
    return Signal(name or f"Macro {_COLUMNS[p['rule']]}", "macro_rules", "Siyuan", "macro", p,
                  no_fit, _macro_position, needs=("macro",),
                  note="trend, real yield, dollar and VIX regime rules")


KINDS = {"macro_rules": (make_macro_rules, MACRO_RULES_DEFAULTS)}
PRESETS = {f"macro_{k}": ("macro_rules", dict(rule=k), f"Macro {v}") for k, v in _COLUMNS.items()}
