"""Turn signals into daily strategy returns and compute standard performance metrics.

Timing: the signal at the close of day t sets the position held during day t + 1.
Returns are close to close, as fractions (0.01 = 1%). Cash earns 0%.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252
DEFAULT_COST = 0.0005


def strategy_returns(close: pd.Series, signals: pd.DataFrame, cost: float = DEFAULT_COST,
                     short_when_out: bool = False) -> pd.DataFrame:
    """Daily net returns for each signal column.

    cost: one-way trading cost as a fraction of value traded, charged on |change in position|.
    short_when_out: if True, a 0 signal means short GLD (position -1) instead of cash.
    """
    r = close.pct_change()
    pos = signals.shift(1).fillna(0.0)
    if short_when_out:
        pos = 2 * pos - 1
        pos.iloc[0] = 0.0
    turnover = pos.diff().abs().fillna(pos.abs())
    return pos.mul(r, axis=0).fillna(0.0) - cost * turnover


def max_drawdown(returns: pd.Series) -> float:
    """Largest fall of the wealth curve from its previous peak, as a negative fraction."""
    wealth = (1 + returns).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def metrics(returns: pd.DataFrame, positions: pd.DataFrame | None = None) -> pd.DataFrame:
    """Metrics per column over the rows given (one evaluation period).

    positions: the positions held each day (signal shifted by one day), used for trades per
    year and share of days invested.
    """
    years = len(returns) / TRADING_DAYS
    out = pd.DataFrame({
        "mean_daily": returns.mean(),
        "std_daily": returns.std(),
        "mean_annual": returns.mean() * TRADING_DAYS,
        "std_annual": returns.std() * np.sqrt(TRADING_DAYS),
        "cumulative": (1 + returns).prod() - 1,
        "max_drawdown": returns.apply(max_drawdown),
    })
    out["sharpe"] = out["mean_annual"] / out["std_annual"]
    if positions is not None:
        out["trades_per_year"] = positions.diff().abs().sum() / years
        out["share_invested"] = positions.abs().mean()
    return out
