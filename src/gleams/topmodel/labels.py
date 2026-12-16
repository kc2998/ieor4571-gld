"""Top labels: zigzag tops, their type, lead labels and candidate weeks.

Types come from k-means (k=3) on each top's shape and are named by profile:
    blowoff      fast, loud, extended: large 26w run-up, 4w move well above normal, volume spike, spread near 10%
    rally        an ordinary high in an uptrend
    bear_bounce  a lower high inside a downtrend (spread below zero)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import zigzag


def tops_table(close: pd.Series, F: pd.DataFrame, pct: float = 0.05, start: str = "2006-10-20") -> pd.DataFrame:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    piv = zigzag(close, pct); rows = []
    for n, (k, t) in enumerate(piv):
        if k != "top" or t < pd.Timestamp(start): continue
        nxt = piv[n + 1][1] if n + 1 < len(piv) else close.index[-1]
        wk = F.index[min(F.index.searchsorted(t), len(F) - 1)]; f = F.loc[wk]
        rows.append({"top": t, "week": wk, "price": close[t], "decline": close.loc[t:nxt].min() / close[t] - 1,
                     "final": n + 1 < len(piv), "runup26": close[t] / close.loc[t - pd.Timedelta(weeks=26):t].min() - 1,
                     "z_ret4": f.z_ret4, "vlm4": f.vlm4, "spr": f.spr, "vol26": f.vol26})
    T = pd.DataFrame(rows)
    Z = StandardScaler().fit_transform(T[["runup26", "z_ret4", "vlm4", "spr", "vol26"]])
    cl = KMeans(3, n_init=20, random_state=0).fit_predict(Z)
    prof = T.assign(cl=cl).groupby("cl").spr.mean()
    T["type"] = [("blowoff" if c == prof.idxmax() else "bear_bounce" if c == prof.idxmin() else "rally") for c in cl]
    return T


def lead_label(index: pd.DatetimeIndex, top_weeks, before: int = 2) -> pd.Series:
    """1 for the `before` weeks ahead of each top week (the warning window), 0 elsewhere."""
    y = pd.Series(0.0, index=index)
    for w in top_weeks:
        if w in index:
            i = index.get_loc(w); y.iloc[max(0, i - before): i] = 1.0
    return y


def candidate_weeks(W: pd.DataFrame, index: pd.DatetimeIndex, near: float = 0.06, window: int = 13) -> pd.Series:
    """Weeks within `near` of the trailing `window`-week high: the only weeks a top model scores."""
    return (W.c >= W.c.rolling(window).max() * (1 - near)).reindex(index).fillna(False)
