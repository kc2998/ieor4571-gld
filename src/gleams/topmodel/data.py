"""Daily GLD, weekly bars, zigzag turns and rally episodes."""

from __future__ import annotations

import numpy as np
import pandas as pd


from gleams.data.gld import GLD_FILE  # the team price file


def load_gld_daily(path=GLD_FILE) -> pd.DataFrame:
    """Daily Open, High, Low, Close, Volume from Nov 2004. Build the file with src/gleams/data/sources/download_gld_daily.py."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: uv run python src/gleams/data/sources/download_gld_daily.py")
    d = pd.read_csv(path, index_col="Date", parse_dates=True)
    return d[["Open", "High", "Low", "Close", "Volume"]].astype(float).sort_index()


def weekly_bars(d: pd.DataFrame) -> pd.DataFrame:
    """Friday weekly bars: o, h, l, c, v (volume summed)."""
    W = pd.DataFrame({"o": d.Open.resample("W-FRI").first(), "h": d.High.resample("W-FRI").max(),
                      "l": d.Low.resample("W-FRI").min(), "c": d.Close.resample("W-FRI").last(),
                      "v": d.Volume.resample("W-FRI").sum()}).dropna()
    return W[W.v > 0]


def zigzag(close: pd.Series, pct: float = 0.08) -> list[tuple[str, pd.Timestamp]]:
    """Alternating swing tops and bottoms on daily closes; each leg moves at least `pct`."""
    v = close.values; piv = []; mode = None; hi = lo = 0
    for i in range(1, len(v)):
        if mode in (None, "up"):
            if v[i] > v[hi]: hi = i
            if v[i] <= v[hi] * (1 - pct):
                piv.append(("top", close.index[hi])); mode = "down"; lo = i; continue
        if mode in (None, "down"):
            if v[i] < v[lo]: lo = i
            if v[i] >= v[lo] * (1 + pct):
                piv.append(("bottom", close.index[lo])); mode = "up"; hi = i
    return piv


def zigzag_confirmed(close: pd.Series, pct: float = 0.08) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """zigzag with the date each turn became known: (kind, turn date, confirmation date).

    A top is confirmed on the first close `pct` below it and a bottom on the first close `pct` above it. The next turn
    can only be dated on or after the previous confirmation, so once a turn is confirmed after some date d, the set of
    turns dated before d is final."""
    v = close.values; piv = []; mode = None; hi = lo = 0
    for i in range(1, len(v)):
        if mode in (None, "up"):
            if v[i] > v[hi]: hi = i
            if v[i] <= v[hi] * (1 - pct):
                piv.append(("top", close.index[hi], close.index[i])); mode = "down"; lo = i; continue
        if mode in (None, "down"):
            if v[i] < v[lo]: lo = i
            if v[i] >= v[lo] * (1 + pct):
                piv.append(("bottom", close.index[lo], close.index[i])); mode = "up"; hi = i
    return piv


def episodes(index: pd.DatetimeIndex, close: pd.Series, pct: float = 0.08) -> pd.Series:
    """Episode id per week: from one 8% zigzag bottom to the next, so each episode holds one major rally and its top.
    CV folds are dealt whole episodes, so a held-out fold never shares a rally with training."""
    bots = np.array([t for k, t in zigzag(close, pct) if k == "bottom"], dtype="datetime64[ns]")
    return pd.Series(np.searchsorted(bots, index.values, side="right"), index=index)
