"""Risk limits applied to a portfolio's daily weight after sizing (the last step before
execution, as in LEAN's risk management model).

    apply(weight, data, max_weight=1.0, min_weight=0.0, drawdown_limit=None,
          drawdown_weight=0.0, cooldown=20, execution="open")

max_weight / min_weight   clip the weight (no leverage, no shorting by default)
drawdown_limit            e.g. 0.15: when the portfolio's own drawdown from its peak passes
                          15%, hold `drawdown_weight` for `cooldown` sessions, then resume
"""

from __future__ import annotations

import pandas as pd

RISK_DEFAULTS = dict(max_weight=1.0, min_weight=0.0, drawdown_limit=None, drawdown_weight=0.0,
                     cooldown=20)


def apply(weight: pd.Series, data, max_weight=1.0, min_weight=0.0, drawdown_limit=None,
          drawdown_weight=0.0, cooldown=20, execution="open") -> pd.Series:
    w = weight.clip(min_weight, max_weight)
    if drawdown_limit is None:
        return w
    from gleams.backtest.engine import decision_returns
    asset = decision_returns(data.prices, pd.Series(1.0, index=w.index), cost=0.0,
                             execution=execution).iloc[:, 0].fillna(0.0)
    out, wealth, peak, wait = [], 1.0, 1.0, 0
    for t, target in w.items():
        if wait > 0:
            target, wait = drawdown_weight, wait - 1
        elif wealth / peak - 1 < -drawdown_limit:
            target, wait, peak = drawdown_weight, cooldown - 1, wealth
        out.append(target)
        wealth *= 1 + target * asset[t]
        peak = max(peak, wealth)
    return pd.Series(out, index=w.index)
