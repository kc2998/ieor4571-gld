"""Ways to combine several signals' scores into one score, fitted on training days only.

Each combiner has fit(S, P, train, data, ...) -> state and apply(S, state, data) -> combined
score in [-1, 1]. S holds the signals' daily scores (one column each), P their standalone
weights, train the days the combiner may learn from.

equal        average of the scores; nothing to fit (the baseline to beat)
inverse_vol  weight each signal by 1 / volatility of its standalone returns on training days
factor       ridge regression of the next holding period's GLD return on the scores, with
             non-negative coefficients; forecast -> tanh(forecast / its training std)
regime       the factor model fitted separately in high and low volatility regimes
             (EWMA vol above or below its training median)

factor and regime are stacked (see gleams.portfolio): their weights are learned from member
scores on held-back training days, so a member that only fits its own training data well
gets no credit for it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from gleams.backtest.engine import decision_returns


def _forward(data, execution: str) -> pd.Series:
    """Return earned by a full GLD position decided at each close (the thing to forecast)."""
    return decision_returns(data.prices, pd.Series(1.0, index=data.close.index), cost=0.0,
                            execution=execution).iloc[:, 0]


def _purged(train: pd.Series, span: int = 3) -> pd.Series:
    """Training days whose forward return (decision day to two sessions later) stays inside training."""
    t = train.astype(float)
    return t[::-1].rolling(span, min_periods=span).min()[::-1].fillna(0).astype(bool)


def _norm(w: pd.Series) -> dict:
    w = w / w.sum() if w.sum() > 0 else w
    return w.round(4).to_dict()


# equal

def equal_fit(S, P, train, data, **_):
    return {"w": pd.Series(1 / S.shape[1], index=S.columns)}


def equal_apply(S, state, data, **_):
    return (S * state["w"]).sum(axis=1)


# inverse volatility

def inverse_vol_fit(S, P, train, data, execution="open", **_):
    r = decision_returns(data.prices, P, execution=execution)
    vol = r.loc[_purged(train).to_numpy()].std().replace(0, np.nan)  # returns must end inside training
    w = (1 / vol).fillna(0)
    w = w / w.sum() if w.sum() > 0 else pd.Series(1 / S.shape[1], index=S.columns)
    return {"w": w}


inverse_vol_apply = equal_apply


# factor model

def _factor(X: pd.DataFrame, y: pd.Series, shrink: float):
    xm, ym = X.mean(), y.mean()
    Xc, yc = (X - xm).to_numpy(), (y - ym).to_numpy()
    k = Xc.shape[1]
    lam = shrink * np.trace(Xc.T @ Xc) / max(k, 1)
    A = np.vstack([Xc, np.sqrt(lam) * np.eye(k)])
    b, _ = nnls(A, np.concatenate([yc, np.zeros(k)]))
    b = pd.Series(b, index=X.columns)
    a = ym - float(xm.to_numpy() @ b.to_numpy())
    f = a + X @ b
    return {"a": float(a), "b": b, "sd": float(f.std())}


def factor_fit(S, P, train, data, shrink=0.5, execution="open", **_):
    y = _forward(data, execution)
    rows = _purged(train) & y.notna() & S.notna().all(axis=1)
    return _factor(S[rows], y[rows], shrink)


def _factor_apply(S, st):
    f = st["a"] + S @ st["b"]
    return np.tanh(f / st["sd"]) if st["sd"] > 0 else np.sign(f)


def factor_apply(S, state, data, **_):
    return _factor_apply(S, state)


# regime-gated factor model

def _high_vol(data, halflife):
    from gleams.signals.volatility_timing import vol_forecast
    return vol_forecast(data, "ewma", halflife)


def regime_fit(S, P, train, data, shrink=0.5, execution="open", halflife=20, **_):
    vol = _high_vol(data, halflife).reindex(S.index)
    cut = float(vol[train.to_numpy()].median())
    y = _forward(data, execution)
    base = _purged(train) & y.notna() & S.notna().all(axis=1)
    state = {"cut": cut}
    for label, mask in (("high", vol > cut), ("low", vol <= cut)):
        rows = base & mask
        state[label] = _factor(S[rows], y[rows], shrink) if rows.sum() >= 100 else _factor(S[base], y[base], shrink)
    return state


def regime_apply(S, state, data, halflife=20, **_):
    vol = _high_vol(data, halflife).reindex(S.index)
    high = vol > state["cut"]
    return _factor_apply(S, state["high"]).where(high, _factor_apply(S, state["low"]))


COMBINERS = {"equal": (equal_fit, equal_apply), "inverse_vol": (inverse_vol_fit, inverse_vol_apply),
             "factor": (factor_fit, factor_apply), "regime": (regime_fit, regime_apply)}
STACKED = ("factor", "regime")


def describe(how: str, state: dict) -> dict:
    """Weights and settings to record in fits.csv."""
    if how in ("equal", "inverse_vol"):
        return {"weights": state["w"].round(4).to_dict()}
    if how == "factor":
        return {"weights": _norm(state["b"]), "intercept": state["a"]}
    return {"vol_cut": state["cut"], "weights_high_vol": _norm(state["high"]["b"]),
            "weights_low_vol": _norm(state["low"]["b"]), "weights": _norm(state["high"]["b"] + state["low"]["b"])}
