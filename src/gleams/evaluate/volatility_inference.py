"""Paired block-bootstrap intervals for fixed volatility-timing return paths."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gleams.backtest.engine import TRADING_DAYS, max_drawdown
from gleams.evaluate.benchmark import BENCHMARK
from gleams.evaluate.significance import (
    _sharpe,
    bootstrap_metrics,
    quarterly_blocks,
    two_sided_pvalue,
)

STATIONARY_BLOCKS = (10, 20, 60)
REPS = 5000
SEED = 20261201
METRICS = ("mean_excess_annual", "sharpe_diff", "mdd_diff")


def differences(strategy: pd.Series, benchmark: pd.Series) -> dict[str, float]:
    """Strategy minus benchmark: annual arithmetic return, Sharpe and drawdown."""
    return {
        "mean_excess_annual": float((strategy - benchmark).mean() * TRADING_DAYS),
        "sharpe_diff": _sharpe(strategy.to_numpy()) - _sharpe(benchmark.to_numpy()),
        "mdd_diff": max_drawdown(strategy) - max_drawdown(benchmark),
    }


def paired_inference(returns: pd.DataFrame, reps: int = REPS, seed: int = SEED):
    """Marginal 95% percentile intervals and original centred two-sided p-values.

    Returns must contain the benchmark and strategies on identical, complete dates.
    Every draw resamples strategy and benchmark with the same block indices.
    Return and drawdown differences are fractions; Sharpe differences are unitless.
    Fits are held fixed. Intervals and p-values have no multiplicity adjustment.
    """
    if (BENCHMARK not in returns or returns.shape[1] < 2 or len(returns) < 2
            or not isinstance(returns.index, pd.DatetimeIndex)
            or not returns.index.is_unique or not returns.index.is_monotonic_increasing
            or not np.isfinite(returns.to_numpy()).all() or reps < 1):
        raise ValueError("Supply finite paired returns on unique, increasing common dates.")
    rng = np.random.default_rng(seed)
    benchmark = returns[BENCHMARK]
    rows, draws = [], {}
    schemes = [(f"stationary_{block}", None, block) for block in STATIONARY_BLOCKS]
    schemes.append(("quarterly", quarterly_blocks(returns.index), None))
    for scheme, blocks, mean_block in schemes:
        for rule in returns.columns.drop(BENCHMARK):
            strategy = returns[rule]
            observed = differences(strategy, benchmark)
            sample = bootstrap_metrics(
                (strategy - benchmark).to_numpy(), strategy.to_numpy(), benchmark.to_numpy(),
                blocks=blocks, mean_block=mean_block, reps=reps, rng=rng,
            )
            draws[(scheme, rule)] = sample
            for metric in METRICS:
                lower, upper = sample[metric].quantile([.025, .975])
                rows.append({
                    "scheme": scheme, "rule": rule, "metric": metric,
                    "observed": observed[metric], "ci_lower": lower, "ci_upper": upper,
                    "p_two_sided": two_sided_pvalue(sample[metric].to_numpy(), observed[metric]),
                    "reps": reps, "seed": seed, "days": len(returns),
                    "first": returns.index.min().date(), "last": returns.index.max().date(),
                })
    return pd.DataFrame(rows), draws
