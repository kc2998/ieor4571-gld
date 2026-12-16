"""Bootstrap and data snooping tests shared by the evaluation scripts and the benchmark.

Moved unchanged from 06_evaluation/volatility_timing_significance.py:

- stationary bootstrap (Politis and Romano) and quarterly block bootstrap of the
  difference in mean return, Sharpe and max drawdown against a benchmark
- Hansen's SPA p-values for "does any of these strategies beat the benchmark"
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch.bootstrap import SPA

from gold.backtest.engine import max_drawdown

TRADING_DAYS = 252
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
