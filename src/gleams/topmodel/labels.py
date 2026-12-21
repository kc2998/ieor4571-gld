"""Top labels: zigzag tops, their type, lead labels and candidate weeks.

Types come from k-means (k=3) on each top's shape and are named by profile:
    blowoff      fast, loud, extended: large 26w run-up, 4w move well above normal, volume spike, spread near 10%
    rally        an ordinary high in an uptrend
    bear_bounce  a lower high inside a downtrend (spread below zero)
"""

from __future__ import annotations

import pandas as pd

from .data import zigzag, zigzag_confirmed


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


def label_known(index: pd.DatetimeIndex, close: pd.Series, pct: float = 0.05, big: float = 0.10,
                before: int = 2) -> pd.Series:
    """Date on which each week's lead label became final, so that a fit uses only labels known at fit time.

    The label of week t depends on the tops dated in the next `before` weeks and on whether each one's fall reached
    `big`. The set of tops in that window is final once any turn is confirmed after the window ends, and a top's
    outcome is final when its fall reaches `big` (label 1) or when the following bottom is confirmed with a smaller
    fall (label 0). Weeks whose label is not yet final at the end of the data get NaT."""
    piv = zigzag_confirmed(close, pct)
    kinds = [k for k, _, _ in piv]; dates = [d for _, d, _ in piv]; conf = pd.DatetimeIndex([c for _, _, c in piv])
    resolved = {}
    for n, (k, d, c) in enumerate(piv):
        if k != "top":
            continue
        hit = close.loc[d:][close.loc[d:] <= close[d] * (1 - big)]
        nxt_bottom = conf[n + 1] if n + 1 < len(piv) else pd.NaT
        resolved[d] = hit.index[0] if len(hit) and (pd.isna(nxt_bottom) or hit.index[0] <= nxt_bottom) else nxt_bottom
    out = pd.Series(pd.NaT, index=index, dtype="datetime64[ns]")
    for t in index:
        end = t + pd.Timedelta(weeks=before)
        after = conf[conf > end]
        if not len(after):
            continue
        known = after[0]
        for k, d in zip(kinds, dates):
            if k == "top" and t < d <= end:
                r = resolved.get(d, pd.NaT)
                known = pd.NaT if pd.isna(r) else max(known, r)
        out[t] = known
    return out
