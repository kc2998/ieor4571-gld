"""Weekly price, volume and candle features. Every value uses data up to that week's Friday close only.

Example: in a week where GLD rallied 9% over 4 weeks on double its usual volume and then closed near the week's low,
r4 = 0.09, vlm1 = 2.0 and close_in_range is near 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def price_features(W: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = W.o, W.h, W.l, W.c, W.v
    r = c.pct_change(); rng = (h - l).replace(0, np.nan)
    s21, s50, s100 = c.rolling(21).mean(), c.rolling(50).mean(), c.rolling(100, min_periods=60).mean()
    F = pd.DataFrame(index=W.index)
    # stretch
    F["spr"] = s21 / s50 - 1                               # 21w SMA vs 50w SMA (the accumulate/offload signal)
    F["ext50"] = c / s50 - 1; F["ext100"] = c / s100 - 1
    F["dist52"] = c / c.rolling(52).max() - 1
    # momentum and its fade
    F["r4"] = c / c.shift(4) - 1; F["r13"] = c / c.shift(13) - 1; F["r26"] = c / c.shift(26) - 1
    F["fade13"] = F.r13 - F.r13.shift(4); F["acc4"] = F.r4 - F.r4.shift(4)
    dlt = c.diff(); up = dlt.clip(lower=0).ewm(alpha=1 / 14).mean(); dn = (-dlt.clip(upper=0)).ewm(alpha=1 / 14).mean()
    F["rsi"] = 100 - 100 / (1 + up / dn); F["rsi_off"] = F.rsi - F.rsi.rolling(8).max()
    F["rsi_div"] = (c >= c.rolling(13).max() * 0.98).astype(float) * (F.rsi - F.rsi.rolling(13).max())
    F["upwk8"] = (r > 0).rolling(8).sum()
    F["wk_since_low"] = c.rolling(26).apply(lambda x: len(x) - 1 - np.argmin(x), raw=True)
    F["z_ret4"] = F.r4 / (r.rolling(52).std() * 2)
    F["spr_z"] = F.spr / F.spr.rolling(156, min_periods=52).std()
    F["spr_slope4"] = F.spr - F.spr.shift(4); F["spr_peak_off"] = F.spr - F.spr.rolling(8).max()
    # volatility
    F["volr"] = r.rolling(4).std() / r.rolling(26).std(); F["vol26"] = r.rolling(26).std() * np.sqrt(52)
    F["maxdn4"] = r.rolling(4).min(); F["rng4"] = (rng / c).rolling(4).mean() / (rng / c).rolling(26).mean()
    # volume
    F["vlm4"] = v.rolling(4).mean() / v.rolling(26).mean(); F["vlm1"] = v / v.rolling(26).mean()
    F["up_vol_ratio8"] = v.where(r > 0, 0).rolling(8).sum() / v.rolling(8).sum()
    F["dn_vol_spike"] = ((r < 0) & (v > 1.5 * v.rolling(26).mean())).astype(float)
    F["vol_div"] = ((c >= c.rolling(13).max() * 0.99) & (v.rolling(4).mean() < v.rolling(13).mean())).astype(float)  # new high on fading volume
    up = (r > 0).astype(int); F["streak"] = up.groupby((up == 0).cumsum()).cumsum()                                    # consecutive up weeks
    # weekly candle
    F["close_in_range"] = (c - l) / rng; F["upper_wick"] = (h - np.maximum(o, c)) / rng; F["body"] = (c - o) / o
    F["new_high_fail"] = ((h >= h.rolling(26).max()) & (c < (h + l) / 2)).astype(float)
    F["dd_from_hi4"] = c / h.rolling(4).max() - 1
    # one-week changes
    for k in ["rsi", "spr", "volr", "vlm4", "close_in_range"]:
        F[f"d1_{k}"] = F[k] - F[k].shift(1)
    return F
