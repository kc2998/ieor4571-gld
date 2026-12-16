"""Siyuan's macro and technical rule strategies for GLD (rule_signals moved unchanged
from 05_backtest/run_macro_rule_backtest.py).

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


# Benchmark strategies (common interface)

REBALANCE_EVERY = 5


def _ready(data) -> pd.Series:
    m = data.macro
    return m['features_ready'] & np.isfinite(m[RULE_FEATURES].astype(float)).all(axis=1)


def _signals(data) -> pd.DataFrame:
    if "macro_rule_signals" not in data.cache:
        ready = _ready(data)
        sig = rule_signals(data.macro.loc[ready]).reindex(data.close.index)
        start = ready[ready].index.min()
        data.cache["macro_rule_signals"] = sig.apply(lambda s: _weekly(s, start))
    return data.cache["macro_rule_signals"]


def _weekly(s, start):
    from gold.models.base import hold_every
    return hold_every(s, REBALANCE_EVERY, start)


def strategies():
    from gold.models.base import Strategy, no_fit
    own, fam = "Siyuan", "macro rules"
    notes = {"MA_50_200": "50/200 day SMA cross, weekly",
             "Yield_USD": "half long per falling real yield and falling dollar, weekly",
             "MA_Macro": "MA_50_200 times Yield_USD, weekly",
             "Regime_Aware": "VIX regime switch between reversal and breakeven rules, weekly"}
    return [Strategy(f"Macro {name}", own, fam, no_fit,
                     (lambda n: lambda data, params: _signals(data)[n])(name),
                     needs=("macro",), note=note) for name, note in notes.items()]
