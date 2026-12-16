"""Vanessa's volatility timing strategy for GLD (moved from
04_models/rule_based/volatility_timing/estimators.py and rules.py; code unchanged
apart from the import between the two files).

Forecasts, both strictly causal (the forecast for day t+1 uses only returns up to and
including day t):

- E1: EWMA standard deviation with half-life 20 trading days, annualised.
- E2: GARCH(1,1) walk-forward. The model is refitted once per calendar year on an
  expanding window; between refits it keeps running one-step-ahead forecasts.

Rules map a forecast into a daily position in [0, 1]:

- V1: binary filter. Position = 1 when vol_hat <= threshold, else 0.
- V2: volatility targeting. Position = min(1, vol_target / vol_hat).
- V3: V1 gated with V2 inside the "in" regime (identical to V1 when the cap is 1).

vol_hat.loc[t] is the forecast made at the close of day t-1, so combined with
`backtest.strategy_returns` (which shifts the signal by one day) no look-ahead is possible.
The benchmark wrappers at the bottom keep that alignment: the weight decided at the close
of day t uses vol_hat.loc[t], exactly as in Vanessa's backtest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model

TRADING_DAYS = 252
EWMA_HALFLIFE = 20
GARCH_MIN_TRAIN = 1000


def simple_returns(close: pd.Series) -> pd.Series:
    """Daily simple (percentage) returns, first value dropped. Matches the
    convention used in `backtest.strategy_returns` (pandas `pct_change`)."""
    return close.pct_change().dropna()


def ewma_vol(returns: pd.Series, halflife: int = EWMA_HALFLIFE) -> pd.Series:
    """Annualised EWMA standard deviation forecast for the next day.

    vol_hat.loc[t] = forecast made at the close of day t-1, i.e. the EWMA std
    computed through day t-1 scaled by sqrt(TRADING_DAYS).
    """
    sigma = returns.ewm(halflife=halflife, adjust=False).std()
    forecast = sigma.shift(1) * np.sqrt(TRADING_DAYS)
    forecast.name = "ewma"
    return forecast


def _garch_fit(train: pd.Series):
    """Fit a GARCH(1,1) with constant mean on returns expressed in percent."""
    model = arch_model(train * 100.0, mean="Constant", vol="GARCH", p=1, q=1, rescale=False)
    return model.fit(disp="off", show_warning=False)


def _garch_params(fit) -> tuple[float, float, float, float]:
    """Extract (mu, omega, alpha, beta) from a GARCH(1,1) fit."""
    p = fit.params
    mu = float(p.get("mu", 0.0))
    omega = float(p["omega"])
    alpha = float(p["alpha[1]"])
    beta = float(p["beta[1]"])
    return mu, omega, alpha, beta


def garch_vol(returns: pd.Series, train_end: str,
              min_train: int = GARCH_MIN_TRAIN) -> pd.Series:
    """Walk-forward one-step-ahead GARCH(1,1) volatility forecast.

    The model is fit on returns up to and including `train_end`, then refitted
    on the first trading day of each new calendar year using every return
    available up to the previous close. Between refits the GARCH recursion
    sigma^2_t = omega + alpha (r_{t-1} - mu)^2 + beta sigma^2_{t-1}
    is run with the latest parameters, which makes the one-step-ahead forecast
    strictly causal.

    Returns are modelled in percent to stay close to common GARCH scales; the
    forecast is converted back to the daily-log-return scale and annualised to
    match `ewma_vol`.
    """
    returns = returns.sort_index()
    forecast = pd.Series(index=returns.index, dtype=float, name="garch")

    train_end_ts = pd.Timestamp(train_end)
    initial = returns.loc[:train_end_ts]
    if len(initial) < min_train:
        raise ValueError(f"GARCH needs at least {min_train} training observations.")

    fit = _garch_fit(initial)
    mu, omega, alpha, beta = _garch_params(fit)
    last_refit_year = train_end_ts.year

    in_sample_cv = fit.conditional_volatility
    in_sample_cv.index = initial.index[-len(in_sample_cv):]
    in_sample_forecast = in_sample_cv.shift(1) / 100.0 * np.sqrt(TRADING_DAYS)
    forecast.loc[in_sample_forecast.index] = in_sample_forecast

    sigma2_prev = float(in_sample_cv.iloc[-1]) ** 2
    r_prev_pct = float(initial.iloc[-1]) * 100.0

    oos_dates = returns.index[returns.index > train_end_ts]
    for date in oos_dates:
        if date.year > last_refit_year:
            history = returns.loc[returns.index < date]
            fit = _garch_fit(history)
            mu, omega, alpha, beta = _garch_params(fit)
            cv = fit.conditional_volatility
            cv.index = history.index[-len(cv):]
            sigma2_prev = float(cv.iloc[-1]) ** 2
            r_prev_pct = float(history.iloc[-1]) * 100.0
            last_refit_year = date.year

        sigma2_now = omega + alpha * (r_prev_pct - mu) ** 2 + beta * sigma2_prev
        forecast.loc[date] = np.sqrt(sigma2_now) / 100.0 * np.sqrt(TRADING_DAYS)

        sigma2_prev = sigma2_now
        r_prev_pct = float(returns.loc[date]) * 100.0

    return forecast


def align_forecast(forecast: pd.Series, close: pd.Series) -> pd.Series:
    """Reindex a forecast series onto the price index, leaving leading NaNs."""
    return forecast.reindex(close.index)


def v1_binary(vol_hat: pd.Series, threshold: float) -> pd.Series:
    """Hold GLD when vol_hat <= threshold, otherwise cash."""
    pos = (vol_hat <= threshold).astype(float)
    pos[vol_hat.isna()] = 0.0
    pos.name = "V1"
    return pos


def v2_target(vol_hat: pd.Series, vol_target: float, cap: float = 1.0) -> pd.Series:
    """Scale the GLD position by min(cap, vol_target / vol_hat)."""
    scaled = vol_target / vol_hat
    pos = np.minimum(cap, scaled)
    pos = pos.where(~vol_hat.isna(), 0.0)
    pos.name = "V2"
    return pos


def v3_combined(vol_hat: pd.Series, threshold: float, vol_target: float,
                cap: float = 1.0) -> pd.Series:
    """V1's binary gate times V2's scaling."""
    gate = (vol_hat <= threshold).astype(float)
    scale = np.minimum(cap, vol_target / vol_hat)
    pos = gate * scale
    pos = pos.where(~vol_hat.isna(), 0.0)
    pos.name = "V3"
    return pos


def training_threshold(vol_hat: pd.Series, train_end: str,
                       quantile: float = 0.5) -> float:
    """Pick the V1 threshold from the training-period forecast distribution."""
    train = vol_hat.loc[:train_end].dropna()
    return float(train.quantile(quantile))


def training_vol_target(returns: pd.Series, train_end: str,
                        annualisation: int = 252) -> float:
    """Full-training-period annualised realised volatility of the return series."""
    train = returns.loc[:train_end].dropna()
    return float(train.std() * np.sqrt(annualisation))


TRAIN = ("2005-03-01", "2016-12-31")
TEST = ("2017-01-01", "2026-10-30")
V1_QUANTILE = 0.5
POSITION_CAP = 1.0


def build_forecasts(returns: pd.Series, close: pd.Series,
                    train_end: str = TRAIN[1]) -> pd.DataFrame:
    """EWMA and GARCH one-step-ahead annualised volatility forecasts aligned to `close`.

    """
    ewma = ewma_vol(returns).reindex(close.index)
    garch = garch_vol(returns, train_end=train_end).reindex(close.index)
    return pd.DataFrame({"ewma": ewma, "garch": garch})


def build_positions(forecasts: pd.DataFrame, returns: pd.Series,
                    train_end: str = TRAIN[1],
                    v1_quantile: float = V1_QUANTILE,
                    position_cap: float = POSITION_CAP):
    """Positions for V1, V2, V3 under each estimator, plus the fitted parameters."""
    vol_target = training_vol_target(returns, train_end)
    thresholds = {name: training_threshold(forecasts[name], train_end, v1_quantile)
                  for name in forecasts.columns}

    columns = {}
    for name in forecasts.columns:
        label = name.upper()
        vhat = forecasts[name]
        thr = thresholds[name]
        columns[f"V1 {label}"] = v1_binary(vhat, thr)
        columns[f"V2 {label}"] = v2_target(vhat, vol_target, cap=position_cap)
        columns[f"V3 {label}"] = v3_combined(vhat, thr, vol_target, cap=position_cap)

    positions = pd.DataFrame(columns)
    params = {"vol_target": vol_target} | {f"threshold_{k}": v for k, v in thresholds.items()}
    return positions, params


# Benchmark strategies (common interface)

GARCH_ANCHOR = "2008-12-31"
"""The benchmark fits GARCH once on 2004-11 to 2008 (the first year end with 1,000
returns) and refits every January on all earlier returns. Forecasts from 2009 on are then
out of sample under every protocol, and from 2017 on they equal Vanessa's (her first fit
ends 2016-12-31, after which the yearly refits use the same data)."""


def _forecast(data, estimator: str, anchor: str) -> pd.Series:
    """vol_hat.loc[t], the forecast made at the close of day t-1."""
    key = ("vol", estimator, anchor)
    if key not in data.cache:
        returns = simple_returns(data.close)
        f = ewma_vol(returns) if estimator == "ewma" else garch_vol(returns, train_end=anchor)
        data.cache[key] = f.reindex(data.close.index)
    return data.cache[key]


def _fit(estimator: str):
    def fit(data, train):
        anchor = GARCH_ANCHOR if estimator == "garch" else ""
        vhat = _forecast(data, estimator, anchor)
        returns = data.close.pct_change()
        return {"anchor": anchor,
                "threshold": float(vhat.loc[train.to_numpy()].dropna().quantile(V1_QUANTILE)),
                "vol_target": float(returns.loc[train.to_numpy()].dropna().std() * np.sqrt(252))}
    return fit


def _positions(estimator: str, rule: str):
    def positions(data, params):
        vhat = _forecast(data, estimator, params["anchor"])
        if rule == "V1":
            return v1_binary(vhat, params["threshold"])
        return v2_target(vhat, params["vol_target"], cap=POSITION_CAP)
    return positions


def strategies():
    from gold.models.base import Strategy
    own, fam = "Vanessa", "volatility timing"
    out = []
    for est in ["ewma", "garch"]:
        out.append(Strategy(f"V1 {est.upper()}", own, fam, _fit(est), _positions(est, "V1"),
                            note="long when forecast vol is below its training median"))
        out.append(Strategy(f"V2 {est.upper()}", own, fam, _fit(est), _positions(est, "V2"),
                            note="weight min(1, training vol / forecast vol)"))
    return out
