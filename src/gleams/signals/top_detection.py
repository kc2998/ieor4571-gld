"""Kevin's top detection signal: the spread rule plus the walk-forward top model
(gleams.topmodel; reproduced in full by studies/top_detection/run_top_detection.py).

Weekly, at each Friday close:
    spread = 21 week SMA / 50 week SMA - 1 (how stretched the rally is)
    top model = Bayesian logistic regression on weekly price features, fitted each year on
        weeks whose labels were known `gap_weeks` before the year starts; a top call fires
        when this week's probability is at or above the `q` percentile of its own past values
    exposure rule:
        sell week (spread > spread_threshold or a top call)   exposure -= sell_step (floor 0)
        exposure < 1 and a new 4 week closing high (rebuy)     back to 1
        21 week SMA below 50 week SMA                         exposure += accumulate (cap 1)
        otherwise                                             drift toward 1 by `drift` a week
The weekly exposure applies from the next session until the following Friday.

The top model walks forward on its own (causal_only): `train` does not change it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gleams.cache import cached
from gleams.signals.base import Signal, position_to_score

TOP_DEFAULTS = dict(
    use_model=True,         # False: spread rule only
    q=0.90,                 # top call when the probability is at or above this past percentile
    spread_threshold=0.12,  # sell when the 21w/50w SMA spread exceeds this
    sell_step=0.25,         # exposure cut per sell week
    accumulate=0.05,        # weekly add while the 21w SMA is below the 50w SMA
    drift=0.05,             # weekly drift back toward full exposure
    rebuy=True,             # back to full exposure after a new 4 week closing high
    first_year=2011,        # first year the top model scores
    gap_weeks=13,           # label delay before each yearly fit (labels must also be final, label_known)
    cache=True,
)


def _weekly(data, first_year, gap_weeks, use_model, q, cache):
    from gleams.topmodel.data import episodes, weekly_bars
    from gleams.topmodel.features import price_features
    from gleams.topmodel.labels import candidate_weeks, label_known, lead_label, tops_table
    from gleams.topmodel.strategy import past_percentile, walk_forward_price

    d = data.prices
    W = weekly_bars(d)
    F = price_features(W)
    F = F.loc[F.dropna().index[0]:]
    out = pd.DataFrame({"spr": F.spr, "close": W.c.reindex(F.index)})
    if use_model:
        def compute():
            ep = episodes(F.index, d.Close)
            T = tops_table(d.Close, F)
            cand = candidate_weeks(W, F.index)
            big = T[T.decline <= -0.10]
            y = lead_label(F.index, big.week).where(cand)
            known = label_known(F.index, d.Close)
            p, _ = walk_forward_price(F, y, ep, cand, range(first_year, F.index[-1].year + 1), gap=gap_weeks,
                                      known=known)
            return p.rename("p")
        p = cached(data, "top_model", dict(first_year=first_year, gap=gap_weeks, labels="confirmed"), compute,
                   enabled=cache)
        out["top_call"] = (past_percentile(p) >= q).fillna(False)
    else:
        out["top_call"] = False
    return out


def _exposure(w: pd.DataFrame, spread_threshold, sell_step, accumulate, drift, rebuy) -> pd.Series:
    """Kevin's accumulate/offload rule (gleams.topmodel.strategy.backtest), exposure set at each Friday."""
    ret = w.close.pct_change().fillna(0)
    hi4 = ret.add(1).cumprod().pipe(lambda x: x >= x.rolling(4).max())
    sell = (w.spr > spread_threshold) | w.top_call
    cur, ex = 1.0, []
    for t in w.index:
        if sell[t]:
            cur = max(0.0, cur - sell_step)
        elif rebuy and cur < 1.0 and hi4[t]:
            cur = 1.0
        elif w.spr[t] < 0:
            cur = min(1.0, cur + accumulate)
        else:
            cur += np.clip(1.0 - cur, -drift, drift)
        ex.append(cur)
    return pd.Series(ex, w.index)


def _position(data, fitted, use_model, q, spread_threshold, sell_step, accumulate, drift, rebuy,
              first_year, gap_weeks, cache):
    w = _weekly(data, first_year, gap_weeks, use_model, q, cache)
    ex = _exposure(w, spread_threshold, sell_step, accumulate, drift, rebuy)
    daily = ex.reindex(data.close.index.union(ex.index)).ffill().reindex(data.close.index)
    return daily.fillna(1.0)


def make_top_detection(name=None, **params):
    p = {**TOP_DEFAULTS, **params}
    return Signal(name or ("Top detection" if p["use_model"] else "Spread rule"), "top_detection",
                  "Kevin", "top detection", p, lambda data, train, **_: {}, _position,
                  lambda data, fitted, **kw: position_to_score(_position(data, fitted, **kw)),
                  causal_only=True,
                  note="trim exposure on stretched rallies and model-called tops, rebuy on new highs")


KINDS = {"top_detection": (make_top_detection, TOP_DEFAULTS)}
PRESETS = {"top_detection": ("top_detection", {}, "Top detection"),
           "spread_rule": ("top_detection", dict(use_model=False, drift=0.02, rebuy=False), "Spread rule")}
