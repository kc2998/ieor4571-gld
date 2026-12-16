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
    feature_rows="own",   # "own": start when this rule's inputs exist | "all": Siyuan's features_ready
)
_COLUMNS = {"ma_50_200": "MA_50_200", "yield_usd": "Yield_USD", "ma_macro": "MA_Macro",
            "regime_aware": "Regime_Aware"}


# Panel columns each rule reads. With feature_rows="own" a rule starts as soon as its own
# inputs exist, so the trend rule is not held back by the later start of VIX.
RULE_INPUTS = {
    "ma_50_200": ("gld_ma_cross_50_200",),
    "yield_usd": ("real_yield_chg_20d", "uup_ret_20d"),
    "ma_macro": ("gld_ma_cross_50_200", "real_yield_chg_20d", "uup_ret_20d"),
    "regime_aware": ("high_vix", "breakeven_inflation_chg_20d", "gld_ret_20d"),
}


def _ready(data, rule, feature_rows) -> pd.Series:
    own = data.macro_ready(RULE_INPUTS[rule])
    return own & data.macro_ready() if feature_rows == "all" else own


def _macro_position(data, fitted, rule, rebalance_every, feature_rows):
    from gleams.signals.base import hold_every
    key = ("macro_rule_signals", rule, rebalance_every, feature_rows)
    if key not in data.cache:
        ready = _ready(data, rule, feature_rows)
        rows = data.macro.loc[ready, RULE_FEATURES].astype(float).copy()
        unused = [c for c in RULE_FEATURES if c not in RULE_INPUTS[rule]]
        rows[unused] = 0.0   # placeholders; rule_signals checks every column, this rule reads none of them
        sig = rule_signals(rows)[_COLUMNS[rule]].reindex(data.close.index)
        data.cache[key] = hold_every(sig, rebalance_every, ready[ready].index.min())
    return data.cache[key]


def make_macro_rules(name=None, **params):
    from gleams.signals.base import Signal, no_fit
    p = {**MACRO_RULES_DEFAULTS, **params}
    if p["rule"] not in _COLUMNS:
        raise ValueError(f"unknown macro rule {p['rule']!r}; options {sorted(_COLUMNS)}")
    if p["feature_rows"] not in ("own", "all"):
        raise ValueError("feature_rows must be 'own' or 'all'")
    cols = RULE_INPUTS[p["rule"]] if p["feature_rows"] == "own" else None
    return Signal(name or f"Macro {_COLUMNS[p['rule']]}", "macro_rules", "Siyuan", "macro", p,
                  no_fit, _macro_position, needs=("macro",),
                  note="trend, real yield, dollar and VIX regime rules",
                  extra={"macro_columns": cols})


KINDS = {"macro_rules": (make_macro_rules, MACRO_RULES_DEFAULTS)}
PRESETS = {f"macro_{k}": ("macro_rules", dict(rule=k), f"Macro {v}") for k, v in _COLUMNS.items()}
