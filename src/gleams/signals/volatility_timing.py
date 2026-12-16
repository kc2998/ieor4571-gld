"""Vanessa's volatility timing strategy for GLD (moved from
studies/volatility_timing/estimators.py and rules.py; code unchanged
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
The GLEAMS signals at the bottom keep that alignment: the weight decided at the close of
day t uses vol_hat.loc[t], exactly as in Vanessa's backtest.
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


# GLEAMS signals: "volatility_filter" (V1) and "volatility_target" (V2)
# The vol forecast is also used by gleams.portfolio's vol_target sizing.

GARCH_ANCHOR = "2008-12-31"
"""GLEAMS fits GARCH once on 2004-11 to 2008 (the first year end with 1,000 returns) and
refits every January on all earlier returns. Forecasts from 2009 on are then out of sample
under every protocol, and from 2017 on they equal Vanessa's (her first fit ends 2016-12-31,
after which the yearly refits use the same data)."""

VOL_FILTER_DEFAULTS = dict(
    estimator="ewma",     # "ewma" | "garch"
    halflife=EWMA_HALFLIFE,  # EWMA half-life in days
    quantile=V1_QUANTILE,    # long when forecast vol <= this quantile of training forecasts
)
VOL_TARGET_DEFAULTS = dict(
    estimator="ewma",
    halflife=EWMA_HALFLIFE,
    vol_target=None,      # annual vol to aim for; None = GLD's realized vol on the training days
    cap=POSITION_CAP,     # largest weight (1.0 = no leverage)
)


def vol_forecast(data, estimator: str = "ewma", halflife: int = EWMA_HALFLIFE) -> pd.Series:
    """vol_hat.loc[t]: annualized vol forecast made at the close of day t-1 (Vanessa's alignment)."""
    key = ("vol", estimator, halflife)
    if key not in data.cache:
        returns = simple_returns(data.close)
        if estimator == "ewma":
            f = ewma_vol(returns, halflife=halflife)
        elif estimator == "garch":
            f = garch_vol(returns, train_end=GARCH_ANCHOR)
        else:
            raise ValueError(f"unknown vol estimator {estimator!r}")
        data.cache[key] = f.reindex(data.close.index)
    return data.cache[key]


def _filter_fit(data, train, estimator, halflife, quantile):
    vhat = vol_forecast(data, estimator, halflife)
    return {"threshold": float(vhat.loc[train.to_numpy()].dropna().quantile(quantile))}


def _filter_position(data, fitted, estimator, halflife, quantile):
    return v1_binary(vol_forecast(data, estimator, halflife), fitted["threshold"])


def _target_fit(data, train, estimator, halflife, vol_target, cap):
    if vol_target is None:
        r = data.close.pct_change().loc[train.to_numpy()].dropna()
        vol_target = float(r.std() * np.sqrt(TRADING_DAYS))
    return {"vol_target": float(vol_target)}


def _target_position(data, fitted, estimator, halflife, vol_target, cap):
    return v2_target(vol_forecast(data, estimator, halflife), fitted["vol_target"], cap=cap)


def make_volatility_filter(name=None, **params):
    from gleams.signals.base import Signal
    p = {**VOL_FILTER_DEFAULTS, **params}
    return Signal(name or f"V1 {p['estimator'].upper()}", "volatility_filter", "Vanessa",
                  "volatility", p, _filter_fit, _filter_position,
                  note="long when forecast vol is at or below its training quantile")


def make_volatility_target(name=None, **params):
    from gleams.signals.base import Signal
    p = {**VOL_TARGET_DEFAULTS, **params}
    return Signal(name or f"V2 {p['estimator'].upper()}", "volatility_target", "Vanessa",
                  "volatility", p, _target_fit, _target_position,
                  note="weight min(cap, target vol / forecast vol); as sizing, see gleams.portfolio")


KINDS = {"volatility_filter": (make_volatility_filter, VOL_FILTER_DEFAULTS),
         "volatility_target": (make_volatility_target, VOL_TARGET_DEFAULTS)}
PRESETS = {
    "v1_ewma": ("volatility_filter", dict(estimator="ewma"), "V1 EWMA"),
    "v2_ewma": ("volatility_target", dict(estimator="ewma"), "V2 EWMA"),
    "v1_garch": ("volatility_filter", dict(estimator="garch"), "V1 GARCH"),
    "v2_garch": ("volatility_target", dict(estimator="garch"), "V2 GARCH"),
}
