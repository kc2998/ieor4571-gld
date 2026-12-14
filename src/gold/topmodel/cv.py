"""Grouped, purged 5-fold CV over rally episodes, held-out top metrics, and a time-shift null.

Folds hold whole episodes, so the held-out 20% contains complete rallies and tops the model never saw. Training weeks
within `horizon` weeks before or `embargo` weeks after any test week are dropped, so no label window straddles the split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def folds(episode_ids, k: int = 5, seed: int = 0) -> list[set]:
    u = np.array(sorted(set(episode_ids))); rng = np.random.default_rng(seed); rng.shuffle(u)
    return [set(u[i::k]) for i in range(k)]


def cv_predict(X: pd.DataFrame, y: pd.Series, ep: pd.Series, fit_predict, k: int = 5, seeds=range(5),
               horizon: int = 3, embargo: int = 3):
    """Out-of-fold scores, one column per random deal of episodes into folds. Rows with missing y or X are skipped."""
    ok = y.notna() & X.notna().all(axis=1)
    Xa, ya, ea = X[ok], y[ok].astype(int), ep[ok]; idx = Xa.index.values; out = {}
    for s in seeds:
        pred = pd.Series(np.nan, index=Xa.index)
        for test_eps in folds(ea.values, k, s):
            te = ea.isin(test_eps).values; td = Xa.index[te].values
            pos = np.searchsorted(td, idx)
            nxt = td[np.minimum(pos, len(td) - 1)]; prv = td[np.maximum(pos - 1, 0)]
            gap_next = (nxt - idx) / np.timedelta64(7, "D"); gap_prev = (idx - prv) / np.timedelta64(7, "D")
            purge = ((gap_next >= 0) & (gap_next <= horizon)) | ((gap_prev >= 0) & (gap_prev <= embargo) & (pos > 0))
            tr = ~te & ~purge
            pred[te] = fit_predict(Xa[tr], ya[tr], Xa[te])
        out[s] = pred
    return pd.DataFrame(out), ya


def mean_prauc(P: pd.DataFrame, y: pd.Series) -> float:
    return float(np.mean([average_precision_score(y.loc[P[s].dropna().index], P[s].dropna()) for s in P]))


def evaluate_tops(P: pd.DataFrame, y: pd.Series, top_weeks, close: pd.Series, near: int = 4) -> dict:
    """Per deal: PR-AUC; hit = a signal (score above the label-rate quantile) within -near..+1 weeks of a held-out top;
    lead = weeks from first signal to the top; capture = price at first signal / price at the top week; false signal
    weeks per year = signal weeks farther than `near` weeks from any top. Mean ± SD over deals."""
    res = []
    for s in P.columns:
        p = P[s].dropna(); yy = y.loc[p.index]; sig = p >= p.quantile(1 - yy.mean()); hits, caps, leads = [], [], []
        for w in top_weeks:
            win = sig.loc[w - pd.Timedelta(weeks=near): w + pd.Timedelta(weeks=1)]; hits.append(bool(win.any()))
            if win.any():
                f0 = win[win].index[0]; caps.append(close[f0] / close[w]); leads.append((w - f0).days / 7)
        far = [o for o in sig[sig].index if all(abs((o - t).days) > 7 * near for t in top_weeks)]
        yrs = (p.index[-1] - p.index[0]).days / 365.25
        res.append({"prauc": average_precision_score(yy, p), "base": yy.mean(), "hit": np.mean(hits),
                    "lead": np.mean(leads) if leads else np.nan, "capture": np.mean(caps) if caps else np.nan,
                    "false": len(far) / yrs})
    E = pd.DataFrame(res); m, sd = E.mean(), E.std()
    return {"PR-AUC": f"{m.prauc:.3f} ± {sd.prauc:.3f}", "base rate": round(m.base, 3), "tops": len(top_weeks),
            "hit": f"{m.hit:.2f} ± {sd.hit:.2f}", "lead wks": round(m.lead, 1), "price capture": round(m.capture, 3),
            "false signal wks/yr": round(m.false, 2)}


def shift_null(y: pd.Series, mask: pd.Series, run, n: int = 40, seed: int = 0) -> np.ndarray:
    """Null distribution: circularly shift the label series in time (keeps its clustering, breaks its link to the
    features), rerun `run(y_shifted) -> PR-AUC`. p value = share of shifts scoring at least the real model."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        sh = int(rng.integers(26, len(y) - 26))
        out.append(run(pd.Series(np.roll(y.fillna(0).values, sh), index=y.index).where(mask)))
    return np.array(out)
