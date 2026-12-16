"""How much of a strategy's return is just exposure to GLD.

attribution(result, protocol) regresses each strategy's daily out of sample return on buy
and hold's return over the same days:

    r_strategy = alpha + beta * r_gld + noise

beta near the strategy's average weight means it mostly rides gold; alpha (annualized,
with a Newey-West t statistic) is what is left. Toy example: a strategy that holds GLD half
the time at random has beta about 0.5 and alpha about 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gleams.backtest.engine import TRADING_DAYS


def _newey_west_t(x: np.ndarray, y: np.ndarray, lags: int = 10):
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    S = (X * e[:, None]).T @ (X * e[:, None])
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        G = (X[k:] * e[k:, None]).T @ (X[:-k] * e[:-k, None])
        S += w * (G + G.T)
    XtX_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))
    return b, b / se


def attribution(result, protocol: str, benchmark: str = "Buy and hold") -> pd.DataFrame:
    R = result.returns[protocol]
    rows = []
    for name in R.columns:
        if name == benchmark:
            continue
        d = pd.DataFrame({"s": R[name], "b": R[benchmark]}).dropna()
        if len(d) < 60:
            continue
        b, t = _newey_west_t(d.b.to_numpy(), d.s.to_numpy())
        rows.append(dict(protocol=protocol, strategy=name, alpha_annual=b[0] * TRADING_DAYS,
                         alpha_t=t[0], beta=b[1], days=len(d)))
    return pd.DataFrame(rows)
