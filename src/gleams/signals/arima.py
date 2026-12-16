"""Fei's ARIMA and Yutong's ARIMAX signals, built on Fei's causal forecaster
(gleams.signals.arima_engine.forecast_walk).

At each close t the model forecasts GLD's log return from close t+1 to close t+2
(forecast_h2), refitting on an expanding history every `refit_every` sessions and updating
its state every session, so a forecast never sees later data. The position is long when the
forecast is above `threshold` (Fei's validation choice: 0). The score scales the forecast by
its typical size on the training days, so a forecast of one training standard deviation
maps to a score of about 0.76.

ARIMAX adds lagged returns of other assets (Yutong): SLV and UUP log returns from two
sessions earlier, so they are known at both forecast horizons.

Forecasts are slow (a few minutes over 2004-2026) and are cached in data/interim/cache/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gleams.cache import cached
from gleams.signals.arima_engine import CANDIDATES, forecast_walk
from gleams.signals.base import Signal, tanh_scale

ARIMA_DEFAULTS = dict(
    order="ARIMA(1,0,1)",   # one of CANDIDATES: ARIMA(0,0,0), (1,0,0), (0,0,1), (1,0,1), "SARIMA weekly"
    refit_every=21,         # sessions between refits on the expanding history
    threshold=0.0,          # long when the forecast return exceeds this
    target="h2",            # "h1": close t to t+1, "h2": close t+1 to t+2 (Fei), "sum": both
    cache=True,             # keep forecasts in data/interim/cache/
)
ARIMAX_DEFAULTS = dict(ARIMA_DEFAULTS, predictors=("slv", "uup"))  # "slv", "uup" or both


def _frame(data) -> pd.DataFrame:
    c = data.close
    return pd.DataFrame({"Close": c, "log_return": np.log(c).diff(), "simple_return": c.pct_change()})


def forecasts(data, order: str, refit_every: int, predictors=None, cache: bool = True) -> pd.DataFrame:
    """forecast_h1 and forecast_h2 indexed by the origin (decision) date."""
    if order not in CANDIDATES:
        raise ValueError(f"unknown ARIMA order {order!r}; options {sorted(CANDIDATES)}")
    d = _frame(data)
    pred = None
    if predictors:
        a = data.assets
        cols = {"slv": "SLV", "uup": "UUP"}
        pred = pd.DataFrame({cols[p]: np.log(a[cols[p]]).diff() for p in predictors})
        ok = pred.notna().all(axis=1)
        start = ok[ok].index[0]
        d, pred = d.loc[start:], pred.loc[start:]
        pred = pred.fillna(0.0)

    def compute():
        first = d.index[203]  # forecast_walk needs 200+ sessions of history
        f, _ = forecast_walk(d, order, first, d.index[-1], refit_every=refit_every, predictors=pred)
        return f.set_index("origin_date")[["forecast_h1", "forecast_h2"]]

    settings = dict(order=order, refit_every=refit_every, predictors=list(predictors or []))
    return cached(data, "arimax" if predictors else "arima", settings, compute, enabled=cache)


def _value(f: pd.DataFrame, target: str) -> pd.Series:
    if target == "sum":
        return f.forecast_h1 + f.forecast_h2
    return f[f"forecast_{target}"]


def _fit(data, train, order, refit_every, threshold, target, cache, predictors=None):
    f = _value(forecasts(data, order, refit_every, predictors, cache), target)
    on_train = f.reindex(data.close.index)[train.to_numpy()].dropna()
    return {"scale": float(on_train.std()) if len(on_train) > 20 else float(f.std())}


def _position(data, fitted, order, refit_every, threshold, target, cache, predictors=None):
    f = _value(forecasts(data, order, refit_every, predictors, cache), target)
    return f.gt(threshold).astype(float).reindex(data.close.index).fillna(0.0)


def _score(data, fitted, order, refit_every, threshold, target, cache, predictors=None):
    f = _value(forecasts(data, order, refit_every, predictors, cache), target)
    return tanh_scale(f - threshold, fitted["scale"]).reindex(data.close.index).fillna(0.0)


def make_arima(name=None, **params):
    p = {**ARIMA_DEFAULTS, **params}
    return Signal(name or f"ARIMA {p['order'].replace('ARIMA', '')}", "arima", "Fei", "time series",
                  p, _fit, _position, _score, causal_only=True,
                  note="causal ARIMA forecast of GLD's next-day return")


def make_arimax(name=None, **params):
    p = {**ARIMAX_DEFAULTS, **params}
    p["predictors"] = tuple(p["predictors"])
    if not p["predictors"] or not set(p["predictors"]) <= {"slv", "uup"}:
        raise ValueError("predictors must be 'slv', 'uup' or both")
    label = "ARIMAX " + "+".join(x.upper() for x in p["predictors"])
    return Signal(name or label, "arimax", "Yutong", "cross-asset", p, _fit, _position, _score,
                  needs=("prices", "assets"), causal_only=True,
                  note="ARIMA with lagged silver and dollar returns")


KINDS = {"arima": (make_arima, ARIMA_DEFAULTS), "arimax": (make_arimax, ARIMAX_DEFAULTS)}
PRESETS = {"arima": ("arima", {}, "ARIMA (1,0,1)"),
           "arimax": ("arimax", dict(predictors=("slv", "uup")), "ARIMAX SLV+UUP"),
           "arimax_silver": ("arimax", dict(predictors=("slv",)), "ARIMAX SLV")}
