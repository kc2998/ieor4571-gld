"""Significance tests for the volatility-timing rules against buy-and-hold GLD.

Three tests, all on the test-window daily return series produced by
`studies/volatility_timing/volatility_timing.py`:

1. Stationary bootstrap (Politis and Romano, 1994) on the daily excess-return
   series, with mean block lengths 10, 20 and 60 trading days. Reports two-sided
   p-values for mean excess return, Sharpe difference and max-drawdown
   difference against the null of equality to buy-and-hold.
2. Non-overlapping quarterly-block bootstrap. Resamples whole calendar quarters
   with replacement, recomputes each metric.
3. Hansen's SPA across the six rules, controlling family-wise luck of beating
   buy-and-hold on mean return.

Run from the repo root (after `studies/volatility_timing/volatility_timing.py` has produced the daily returns):
    uv run python studies/volatility_timing/significance.py

Outputs go to results/volatility_timing/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gleams.backtest.engine import max_drawdown
from gleams.data.gld import REPO_ROOT
from gleams.evaluate.significance import (_sharpe, bootstrap_metrics, quarterly_blocks,
                                          spa_pvalues, two_sided_pvalue)

OUT_DIR = REPO_ROOT / "results" / "volatility_timing"
TRADING_DAYS = 252
STATIONARY_BLOCKS = [10, 20, 60]
REPS = 5000
SEED = 20261201


def main():
    rng = np.random.default_rng(SEED)
    returns = pd.read_csv(OUT_DIR / "strategy_daily_returns_test.csv",
                          index_col=0, parse_dates=True)
    bench = returns["Buy-and-hold"]
    rules = [c for c in returns.columns if c != "Buy-and-hold"]

    observed = {}
    for name in rules:
        r_s = returns[name]
        observed[name] = {
            "mean_excess_annual": (r_s - bench).mean() * TRADING_DAYS,
            "sharpe_diff": _sharpe(r_s.to_numpy()) - _sharpe(bench.to_numpy()),
            "mdd_diff": max_drawdown(r_s) - max_drawdown(bench),
        }

    stationary_rows = []
    for mb in STATIONARY_BLOCKS:
        for name in rules:
            r_s = returns[name].to_numpy()
            r_b = bench.to_numpy()
            diff = r_s - r_b
            dist = bootstrap_metrics(diff, r_s, r_b, blocks=None, mean_block=mb,
                                     reps=REPS, rng=rng)
            obs = observed[name]
            row = {"rule": name, "mean_block": mb,
                   "mean_excess_annual_obs": obs["mean_excess_annual"],
                   "sharpe_diff_obs": obs["sharpe_diff"],
                   "mdd_diff_obs": obs["mdd_diff"],
                   "mean_excess_p": two_sided_pvalue(
                       dist["mean_excess_annual"].to_numpy(), obs["mean_excess_annual"]),
                   "sharpe_diff_p": two_sided_pvalue(
                       dist["sharpe_diff"].to_numpy(), obs["sharpe_diff"]),
                   "mdd_diff_p": two_sided_pvalue(
                       dist["mdd_diff"].to_numpy(), obs["mdd_diff"])}
            stationary_rows.append(row)
            dist.to_csv(
                OUT_DIR / f"bootstrap_stationary_{name.replace(' ', '_')}_block{mb}.csv",
                index=False, float_format="%.6g")
    stationary = pd.DataFrame(stationary_rows)
    stationary.to_csv(OUT_DIR / "significance_stationary_bootstrap.csv",
                      index=False, float_format="%.4f")

    qblocks = quarterly_blocks(returns.index)
    quarterly_rows = []
    for name in rules:
        r_s = returns[name].to_numpy()
        r_b = bench.to_numpy()
        diff = r_s - r_b
        dist = bootstrap_metrics(diff, r_s, r_b, blocks=qblocks, mean_block=None,
                                 reps=REPS, rng=rng)
        obs = observed[name]
        quarterly_rows.append({
            "rule": name,
            "n_quarters": len(qblocks),
            "mean_excess_annual_obs": obs["mean_excess_annual"],
            "sharpe_diff_obs": obs["sharpe_diff"],
            "mdd_diff_obs": obs["mdd_diff"],
            "mean_excess_p": two_sided_pvalue(
                dist["mean_excess_annual"].to_numpy(), obs["mean_excess_annual"]),
            "sharpe_diff_p": two_sided_pvalue(
                dist["sharpe_diff"].to_numpy(), obs["sharpe_diff"]),
            "mdd_diff_p": two_sided_pvalue(
                dist["mdd_diff"].to_numpy(), obs["mdd_diff"]),
        })
        dist.to_csv(OUT_DIR / f"bootstrap_quarterly_{name.replace(' ', '_')}.csv",
                    index=False, float_format="%.6g")
    quarterly = pd.DataFrame(quarterly_rows)
    quarterly.to_csv(OUT_DIR / "significance_quarterly_bootstrap.csv",
                     index=False, float_format="%.4f")

    spa_rows = []
    for mb in STATIONARY_BLOCKS:
        p = spa_pvalues(bench, returns[rules], block_size=mb, reps=REPS, seed=SEED)
        spa_rows.append({"block": mb, "spa_lower": p["lower"],
                         "spa_consistent": p["consistent"], "spa_upper": p["upper"]})
    pd.DataFrame(spa_rows).to_csv(OUT_DIR / "significance_spa.csv",
                                  index=False, float_format="%.4f")

    print("Stationary bootstrap (two-sided p-values):")
    print(stationary.round(3).to_string(index=False))
    print()
    print("Quarterly-block bootstrap (two-sided p-values):")
    print(quarterly.round(3).to_string(index=False))
    print()
    print("Hansen SPA across all rules:")
    print(pd.DataFrame(spa_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
