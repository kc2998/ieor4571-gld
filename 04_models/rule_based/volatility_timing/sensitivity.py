"""V3 sensitivity: does lowering vol_target make V3 distinct from V1?

Baseline V3 uses `vol_target` = training realised volatility (~19.6%), which
sits above the V1 threshold (~16.8%). Under that choice the capped V2 scaling
is always 1 inside the V1 "in" regime, so V3 collapses to V1.

This script runs V3 with three alternative targets and reports the test-window
metrics against V1, V2, V3-baseline and buy-and-hold. The 15% target is the
handover's explicit alternative; 10% and 7% show how much a lower target has to
go before V3 behaves clearly differently.

Run from the repo root:
    uv run python 04_models/rule_based/volatility_timing/sensitivity.py
"""

from __future__ import annotations

import pandas as pd

from gold.backtest.engine import DEFAULT_COST, metrics, strategy_returns
from gold.data.gld import REPO_ROOT, load_gld_close

from estimators import simple_returns
from rules import (
    TEST, TRAIN, V1_QUANTILE, build_forecasts,
    training_threshold, training_vol_target,
    v1_binary, v2_target, v3_combined,
)

OUT_DIR = REPO_ROOT / "results" / "volatility_timing"
TARGETS_PCT = [0.15, 0.10, 0.07]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    close = load_gld_close()
    returns_full = simple_returns(close)
    forecasts = build_forecasts(returns_full, close)
    baseline_target = training_vol_target(returns_full, TRAIN[1])

    cols = {}
    for name in forecasts.columns:
        label = name.upper()
        vhat = forecasts[name]
        thr = training_threshold(vhat, TRAIN[1], V1_QUANTILE)
        cols[f"V1 {label}"] = v1_binary(vhat, thr)
        cols[f"V2 {label} (target {baseline_target:.3f})"] = v2_target(vhat, baseline_target)
        cols[f"V3 {label} baseline (target {baseline_target:.3f})"] = v3_combined(
            vhat, thr, baseline_target)
        for t in TARGETS_PCT:
            cols[f"V3 {label} target {t:.2f}"] = v3_combined(vhat, thr, t)
    bh = pd.Series(1.0, index=close.index, name="Buy-and-hold")
    signals = pd.concat(list(cols.values()) + [bh], axis=1)
    signals.columns = list(cols.keys()) + ["Buy-and-hold"]

    returns = strategy_returns(close, signals, cost=DEFAULT_COST)
    positions = signals.shift(1).fillna(0.0)
    m = metrics(returns.loc[TEST[0]:TEST[1]], positions.loc[TEST[0]:TEST[1]])

    show = ["mean_annual", "std_annual", "sharpe", "cumulative", "max_drawdown",
            "trades_per_year", "share_invested"]
    print("V3 sensitivity on test window 2017 to October 2026, after costs")
    print("Baseline vol target:", round(baseline_target, 4))
    print()
    print(m[show].round(4).to_string())
    m[show].to_csv(OUT_DIR / "v3_sensitivity.csv", float_format="%.4f")

    print()
    print("Signal difference against baseline V3 (share of days V3 variant differs):")
    base = cols[f"V3 EWMA baseline (target {baseline_target:.3f})"]
    for t in TARGETS_PCT:
        diff_e = (cols[f"V3 EWMA target {t:.2f}"] != base).mean()
        print(f"  EWMA target {t:.2f}: {diff_e:.1%} of days differ from baseline")


if __name__ == "__main__":
    main()
