"""Walk-forward top signals and the weekly accumulate/offload backtest.

Walk-forward: for each year Y, fit on candidate weeks that end 13 weeks before Y starts and whose labels were final
before Y starts (`known`, from labels.label_known; a top's 10% fall can take longer than 13 weeks), then score Y. A signal fires when a week's score is at or above the q-th percentile of the model's own earlier scores.

Strategy (decided at a Friday close, applied to the next week's return):
    sell week (spread > 12% or a top signal)    exposure -= 25%                  (floor 0%)
    exposure < 100% and a new 4-week closing high  back to 100% (the top call failed)
    21w SMA below 50w SMA                        exposure += 5%                   (cap 100%, accumulate)
    otherwise                                     drift toward 100% by 5% a week
Costs 5 bp per unit change in exposure; cash earns 0%.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bayes import bayes_fit, bayes_predict
from .news import fit_head
from .selection import select_features


def past_percentile(s: pd.Series, min_n: int = 52) -> pd.Series:
    v = s.values; out = np.full(len(v), np.nan)
    for i in range(len(v)):
        prev = v[:i][~np.isnan(v[:i])]
        if len(prev) >= min_n and not np.isnan(v[i]): out[i] = (prev < v[i]).mean()
    return pd.Series(out, index=s.index)


def walk_forward_price(F, y, ep, cand, years, gap: int = 13, known: pd.Series | None = None):
    p = pd.Series(np.nan, index=F.index); kept = {}
    for Y in years:
        start = pd.Timestamp(f"{Y}-01-01"); cut = start - pd.Timedelta(weeks=gap)
        tr = (F.index < cut) & cand.values & y.notna().values & F.notna().all(axis=1).values
        if known is not None:
            tr &= (known.reindex(F.index) < start).fillna(False).values
        te = F.index.year == Y
        if y[tr].sum() < 4 or not te.any(): continue
        keep = select_features(F[tr], y[tr], ep[tr].values); kept[Y] = keep
        p[te] = np.where(cand[te], bayes_predict(bayes_fit(F.loc[tr, keep], y[tr]), F.loc[te, keep]), np.nan)
    return p, kept


def walk_forward_news(E, y, cand, years, gap: int = 13, n_pc: int = 16, known: pd.Series | None = None):
    p = pd.Series(np.nan, index=E.index); c = cand.reindex(E.index).fillna(False); yy = y.reindex(E.index)
    for Y in years:
        start = pd.Timestamp(f"{Y}-01-01"); cut = start - pd.Timedelta(weeks=gap)
        tr = (E.index < cut) & c.values & yy.notna().values; te = E.index.year == Y
        if known is not None:
            tr &= (known.reindex(E.index) < start).fillna(False).values
        if yy[tr].sum() < 4 or not te.any(): continue
        scorer, _ = fit_head(E[tr], yy[tr], n_pc=n_pc); p[te] = scorer(E[te])
    return p.where(c)


def backtest(spread, ret, sell, start, s=0.25, accumulate=0.05, drift=0.05, rebuy=True, cost=0.0005):
    c_idx = spread.loc[start:].index; hi4 = (ret.add(1).cumprod().pipe(lambda x: x >= x.rolling(4).max()))
    cur = 1.0; ex = []
    for t in c_idx:
        if sell.get(t, False): cur = max(0.0, cur - s)
        elif rebuy and cur < 1.0 and hi4.get(t, False): cur = 1.0
        elif spread[t] < 0: cur = min(1.0, cur + accumulate)
        else: cur += np.clip(1.0 - cur, -drift, drift)
        ex.append(cur)
    ex = pd.Series(ex, c_idx).shift(1).fillna(1.0)
    net = ex * ret.loc[c_idx] - cost * ex.diff().abs().fillna(0); eq = (1 + net).cumprod(); yrs = len(net) / 52
    stats = {"CAGR %": 100 * (eq.iloc[-1] ** (1 / yrs) - 1), "Sharpe": net.mean() / net.std() * np.sqrt(52),
             "MaxDD %": 100 * (eq / eq.cummax() - 1).min(), "avg exposure": ex.mean(),
             "sell weeks": int(sum(sell.get(t, False) for t in c_idx))}
    return stats, eq, ex


def buy_and_hold(ret, start):
    r = ret.loc[start:]; eq = (1 + r).cumprod(); yrs = len(r) / 52
    return {"CAGR %": 100 * (eq.iloc[-1] ** (1 / yrs) - 1), "Sharpe": r.mean() / r.std() * np.sqrt(52),
            "MaxDD %": 100 * (eq / eq.cummax() - 1).min(), "avg exposure": 1.0, "sell weeks": 0}, eq
