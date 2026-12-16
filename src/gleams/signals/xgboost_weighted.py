"""Yutong's weighted XGBoost direction classifier (from studies/arima/07_gld_xgboost_weighted.ipynb).

Features at each close t, for each of GLD, SLV and UUP: log return lags 1, 2, 5 and 10;
5 and 20 day momentum (sum of log returns); 5 and 20 day volatility. Each asset's block
gets a total feature weight (XGBoost's feature_weights), so "Gold 60" means GLD's features
are sampled 60% of the time, SLV's 25% and UUP's 15%.

Target: whether GLD's log return from close t+1 to close t+2 is positive (as in the
notebook). The position is long when P(up) exceeds `threshold`.

Fitting follows the notebook's validation step inside the training days: the last
`select_share` of the training rows choose the weight configuration and threshold by
Sharpe (when weights or threshold are "select"); the model is then refit on all training
rows. Unlike the notebook, the model is refit once per fold, not every 21 sessions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gleams.signals.base import Signal

WEIGHT_CONFIGS = {
    "Equal Weight": (1 / 3, 1 / 3, 1 / 3),
    "Gold 50": (0.50, 0.25, 0.25),
    "Gold 60": (0.60, 0.25, 0.15),
    "Gold 70": (0.70, 0.20, 0.10),
    "Gold 80": (0.80, 0.10, 0.10),
    "Silver Emphasis": (0.45, 0.45, 0.10),
    "Dollar Emphasis": (0.45, 0.10, 0.45),
    "Balanced External": (0.40, 0.30, 0.30),
}
THRESHOLDS = (0.45, 0.475, 0.50, 0.525, 0.55)

XGB_DEFAULTS = dict(
    weights="select",       # "select", a name in WEIGHT_CONFIGS, or (gld, slv, uup) shares
    threshold="select",     # "select" (from THRESHOLDS) or a probability, e.g. 0.5
    select_share=0.3,       # last share of training rows used to choose weights and threshold
    n_estimators=50,
    max_depth=2,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
)
_ASSETS = ("GLD", "SLV", "UUP")


def features(data) -> tuple[pd.DataFrame, dict]:
    if "xgb_features" in data.cache:
        return data.cache["xgb_features"]
    closes = {"GLD": data.close, "SLV": data.assets["SLV"], "UUP": data.assets["UUP"]}
    X, groups = {}, {}
    for a in _ASSETS:
        r = np.log(closes[a]).diff()
        cols = []
        for lag in (1, 2, 5, 10):
            X[f"{a}_lag{lag}"] = r.shift(lag); cols.append(f"{a}_lag{lag}")
        for w in (5, 20):
            X[f"{a}_momentum{w}"] = r.rolling(w).sum(); cols.append(f"{a}_momentum{w}")
            X[f"{a}_volatility{w}"] = r.rolling(w).std(); cols.append(f"{a}_volatility{w}")
        groups[a] = cols
    X = pd.DataFrame(X)
    data.cache["xgb_features"] = (X, groups)
    return X, groups


def _target(data) -> pd.Series:
    r = np.log(data.close).diff()
    return r.shift(-2)                     # close t+1 -> close t+2, as in the notebook


def _fit_model(X, y, weights, groups, hp):
    from xgboost import XGBClassifier
    fw = np.concatenate([np.full(len(groups[a]), w / len(groups[a])) for a, w in zip(_ASSETS, weights)])
    kw = dict(objective="binary:logistic", eval_metric="logloss", n_jobs=1, **hp)
    try:                                   # xgboost 3: feature_weights is a constructor setting
        return XGBClassifier(feature_weights=fw, **kw).fit(X, y)
    except TypeError:                      # older xgboost: pass it to fit
        return XGBClassifier(**kw).fit(X, y, feature_weights=fw)


def _fit(data, train, weights, threshold, select_share, **hp):
    X, groups = features(data)
    fwd = _target(data)
    t = train.astype(bool)
    span_ok = t.astype(float)[::-1].rolling(3, min_periods=3).min()[::-1].fillna(0).astype(bool)
    rows = X.notna().all(axis=1) & fwd.notna() & span_ok
    idx = rows[rows].index
    if len(idx) < 300:
        raise ValueError("weighted XGBoost needs at least 300 training rows with SLV and UUP")
    y = (fwd > 0).astype(int)
    configs = WEIGHT_CONFIGS if weights == "select" else {
        str(weights): WEIGHT_CONFIGS[weights] if isinstance(weights, str) else tuple(weights)}
    thresholds = THRESHOLDS if threshold == "select" else (float(threshold),)
    chosen = (next(iter(configs)), thresholds[0])
    if len(configs) > 1 or len(thresholds) > 1:
        cut = idx[int(len(idx) * (1 - select_share))]
        fit_i, sel_i = idx[idx < cut], idx[idx >= cut]
        ret = np.expm1(fwd)
        best = -np.inf
        for cname, w in configs.items():
            m = _fit_model(X.loc[fit_i], y.loc[fit_i], w, groups, hp)
            prob = m.predict_proba(X.loc[sel_i])[:, 1]
            for th in thresholds:
                r = (prob > th) * ret.loc[sel_i].to_numpy()
                sharpe = r.mean() / r.std() if r.std() > 0 else -np.inf
                if sharpe > best:
                    best, chosen = sharpe, (cname, th)
    w = configs[chosen[0]]
    model = _fit_model(X.loc[idx], y.loc[idx], w, groups, hp)
    return {"model": model, "weights": chosen[0], "threshold": float(chosen[1]), "fit_rows": len(idx)}


def _prob(data, fitted) -> pd.Series:
    X, _ = features(data)
    ok = X.notna().all(axis=1)
    p = pd.Series(np.nan, index=data.close.index)
    p[ok] = fitted["model"].predict_proba(X[ok])[:, 1]
    return p


def _position(data, fitted, **_):
    return _prob(data, fitted).gt(fitted["threshold"]).astype(float)


def _score(data, fitted, **_):
    return (2 * (_prob(data, fitted) - fitted["threshold"])).fillna(0.0)


def make_xgboost_weighted(name=None, **params):
    p = {**XGB_DEFAULTS, **params}
    return Signal(name or "XGBoost weighted", "xgboost_weighted", "Yutong", "cross-asset", p,
                  _fit, _position, _score, needs=("prices", "assets"),
                  note="XGBoost on GLD, SLV and UUP features with asset-weighted feature sampling")


KINDS = {"xgboost_weighted": (make_xgboost_weighted, XGB_DEFAULTS)}
PRESETS = {"xgboost_weighted": ("xgboost_weighted", {}, "XGBoost weighted")}
