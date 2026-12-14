"""Volatility forecasts for the GLD volatility-based strategy.

Two estimators, both strictly causal (the forecast for day t+1 uses only returns up
to and including day t):

- E1: EWMA standard deviation with half-life 20 trading days, annualised.
- E2: GARCH(1,1) walk-forward. The model is refitted once per calendar year on an
  expanding window; between refits it keeps running one-step-ahead forecasts.

Returns are daily simple (percentage) returns, matching the convention of
`backtest.strategy_returns`. Forecasts are annualised by multiplying by
sqrt(TRADING_DAYS) and aligned so that vol_hat.loc[t] is the forecast made at
the close of day t-1, usable for the position taken on day t.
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
