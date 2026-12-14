"""Significance tests for the volatility-timing rules against buy-and-hold GLD.

Three tests, all on the test-window daily return series produced by
`04_models/rule_based/volatility_timing/backtest.py`:

1. Stationary bootstrap (Politis and Romano, 1994) on the daily excess-return
   series, with mean block lengths 10, 20 and 60 trading days. Reports two-sided
   p-values for mean excess return, Sharpe difference and max-drawdown
   difference against the null of equality to buy-and-hold.
2. Non-overlapping quarterly-block bootstrap. Resamples whole calendar quarters
   with replacement, recomputes each metric.
3. Hansen's SPA across the six rules, controlling family-wise luck of beating
   buy-and-hold on mean return.

Run from the repo root (after `backtest.py` has produced the daily returns):
    uv run python 06_evaluation/volatility_timing_significance.py

Outputs go to results/volatility_timing/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch.bootstrap import SPA

from gold.backtest.engine import max_drawdown
from gold.data.gld import REPO_ROOT

OUT_DIR = REPO_ROOT / "results" / "volatility_timing"
TRADING_DAYS = 252
STATIONARY_BLOCKS = [10, 20, 60]
REPS = 5000
SEED = 20261201


def _sharpe(r: np.ndarray) -> float:
    s = r.std(ddof=1)
    return float("nan") if s == 0 else r.mean() / s * np.sqrt(TRADING_DAYS)


def _stationary_block_lengths(n: int, p: float, rng: np.random.Generator) -> np.ndarray:
    """Draw geometric block lengths until their sum covers n indices."""
    lengths = []
    total = 0
    while total < n:
        length = int(rng.geometric(p))
        lengths.append(length)
        total += length
    return np.array(lengths)


def stationary_bootstrap_indices(n: int, mean_block: int,
                                 rng: np.random.Generator) -> np.ndarray:
    """Politis and Romano stationary bootstrap indices of length n."""
    p = 1.0 / mean_block
    starts = rng.integers(0, n, size=n)
    lengths = _stationary_block_lengths(n, p, rng)
    out = np.empty(n, dtype=np.int64)
    i = 0
    for start, length in zip(starts, lengths):
        take = min(length, n - i)
        out[i:i + take] = (start + np.arange(take)) % n
        i += take
        if i >= n:
            break
    return out[:n]


def quarterly_blocks(index: pd.DatetimeIndex) -> list[np.ndarray]:
    """Index positions for each non-overlapping calendar quarter in the window."""
    quarters = index.to_period("Q")
    labels, inverse = np.unique(quarters, return_inverse=True)
    return [np.where(inverse == i)[0] for i in range(len(labels))]


def bootstrap_metrics(diff: np.ndarray, r_strategy: np.ndarray, r_bench: np.ndarray,
                      blocks: list[np.ndarray] | None, mean_block: int | None,
                      reps: int, rng: np.random.Generator) -> pd.DataFrame:
    """Resample positions and recompute mean excess, Sharpe difference and max
    drawdown difference.
    """
    n = len(diff)
    stats = np.empty((reps, 3), dtype=float)

    for b in range(reps):
        if blocks is not None:
            choice = rng.integers(0, len(blocks), size=len(blocks))
            positions = np.concatenate([blocks[c] for c in choice])[:n]
        else:
            positions = stationary_bootstrap_indices(n, mean_block, rng)
        d = diff[positions]
        rs = r_strategy[positions]
        rb = r_bench[positions]
        stats[b, 0] = d.mean() * TRADING_DAYS
        stats[b, 1] = _sharpe(rs) - _sharpe(rb)
        stats[b, 2] = max_drawdown(pd.Series(rs)) - max_drawdown(pd.Series(rb))

    return pd.DataFrame(stats, columns=["mean_excess_annual", "sharpe_diff", "mdd_diff"])


def two_sided_pvalue(sample: np.ndarray, observed: float) -> float:
    """Two-sided bootstrap p-value against H0 that the true value is zero."""
    if np.isnan(observed):
        return float("nan")
    centred = sample - sample.mean()
    return float((np.abs(centred) >= np.abs(observed)).mean())


def spa_pvalues(bench: pd.Series, models: pd.DataFrame,
                block_size: int = 10, reps: int = 1000,
                seed: int = SEED) -> pd.Series:
    """Hansen's SPA p-values. Returns are converted to losses (arch convention)."""
    spa = SPA(-bench, -models, block_size=block_size, reps=reps, seed=seed)
    spa.compute()
    return spa.pvalues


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
