"""Volatility-based position rules on GLD.

Each rule maps a one-step-ahead annualised volatility forecast into a daily
position in [0, 1]. The forecast at date t is the signal decided at the close of
day t-1; combining it with `backtest.strategy_returns` (which shifts the signal
by one day) places the trade on the day following each decision, so no
look-ahead is possible.

Three variants:

- V1: binary filter. Position = 1 when vol_hat <= threshold, else 0.
- V2: volatility targeting. Position = min(1, vol_target / vol_hat).
- V3: V1 gated with V2 inside the "in" regime.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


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

    Expects `estimators.py` to be importable (same folder on sys.path).
    """
    from estimators import ewma_vol, garch_vol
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
