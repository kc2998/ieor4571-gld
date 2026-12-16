"""Run every strategy under every protocol with one engine and one set of costs.

For each protocol fold, a strategy is fitted on the fold's training days and its
positions are scored on the fold's test days. Test days from all folds are stitched into
one out of sample return series per strategy, which is what the summary scores.

All strategies share:
- prices from GLD_daily_2004_2026_yfinance.csv
- timing from gold.backtest.engine.decision_returns (open by default, see there)
- 5 bp one way cost on every change in position, 0% on cash
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gold.backtest.engine import DEFAULT_COST, TRADING_DAYS, decision_returns, max_drawdown
from gold.data.market import MarketData
from gold.models.base import Strategy
from gold.validation.protocols import Window, folds
from gold.validation.significance import spa_pvalues

MIN_TRAIN_DAYS = 250
BENCHMARK = "Buy and hold"


def _scalar_params(params: dict) -> dict:
    return {k: v for k, v in params.items()
            if isinstance(v, (int, float, str, np.integer, np.floating)) or v is None}


def run_protocol(strategies: list[Strategy], data: MarketData, window: Window, protocol: str,
                 execution: str = "open", cost: float = DEFAULT_COST):
    """Out of sample daily returns and positions per strategy, plus one row per fit."""
    idx = data.close.index
    returns = pd.DataFrame(np.nan, index=idx, columns=[s.name for s in strategies])
    positions = returns.copy()
    fits = []
    for fold in folds(idx, window, protocol):
        for s in strategies:
            row = dict(protocol=protocol, fold=fold.label, strategy=s.name)
            if not data.has(s.needs):
                continue
            start = data.available_from(s.needs)
            train = fold.train & (idx >= start)
            test = fold.test & (idx >= start)
            if train.sum() < MIN_TRAIN_DAYS or test.sum() == 0:
                fits.append(row | dict(status="skipped: too little data"))
                continue
            pos, params = s.run(data, train)
            r = decision_returns(data.prices, pos, cost, execution).iloc[:, 0]
            keep = test & r.notna()
            returns.loc[keep, s.name] = r[keep]
            positions.loc[keep, s.name] = pos[keep]
            fits.append(row | dict(status="ok", train_days=int(train.sum()),
                                   test_days=int(keep.sum())) | _scalar_params(params))
    return returns, positions, pd.DataFrame(fits)


def _stats(r: pd.Series, pos: pd.Series | None = None) -> dict:
    r = r.dropna()
    years = len(r) / TRADING_DAYS
    wealth = (1 + r).prod()
    sd = r.std() * np.sqrt(TRADING_DAYS)
    out = dict(days=len(r), first=r.index.min().date(), last=r.index.max().date(),
               cagr=wealth ** (1 / years) - 1 if years > 0 else np.nan,
               mean_annual=r.mean() * TRADING_DAYS, vol_annual=sd,
               sharpe=r.mean() * TRADING_DAYS / sd if sd > 0 else np.nan,
               max_drawdown=max_drawdown(r))
    if pos is not None:
        p = pos.reindex(r.index)
        out |= dict(avg_weight=p.mean(), trades_per_year=p.diff().abs().gt(1e-12).sum() / years)
    return out


def summarize(returns: pd.DataFrame, positions: pd.DataFrame, protocol: str) -> pd.DataFrame:
    """Each strategy against buy and hold on exactly the same out of sample days."""
    rows = []
    bench = returns[BENCHMARK]
    for name in returns.columns:
        r = returns[name].dropna()
        if r.empty:
            continue
        b = bench.reindex(r.index)
        st = _stats(r, positions[name])
        bh = _stats(b)
        by_year = pd.DataFrame({"s": r, "b": b}).groupby(r.index.year).apply(
            lambda g: pd.Series({"s": (1 + g.s).prod() - 1, "b": (1 + g.b).prod() - 1}))
        rows.append(dict(protocol=protocol, strategy=name, **st,
                         bh_cagr=bh["cagr"], bh_sharpe=bh["sharpe"], bh_max_drawdown=bh["max_drawdown"],
                         cagr_minus_bh=st["cagr"] - bh["cagr"], sharpe_minus_bh=st["sharpe"] - bh["sharpe"],
                         years=len(by_year), years_beating_bh=int((by_year.s > by_year.b).sum())))
    return pd.DataFrame(rows)


def yearly(returns: pd.DataFrame, protocol: str) -> pd.DataFrame:
    out = returns.groupby(returns.index.year).apply(lambda g: (1 + g).prod(min_count=1) - 1)
    out.index.name = "year"
    return out.reset_index().melt(id_vars="year", var_name="strategy", value_name="return").assign(
        protocol=protocol).dropna()


def spa_table(returns: pd.DataFrame, protocol: str, reps: int = 2000) -> pd.DataFrame:
    """Hansen SPA: can any strategy beat buy and hold on mean daily return, after
    accounting for how many were tried? Uses days where every strategy has a return.
    Strategies whose returns equal buy and hold on those days are left out."""
    common = returns.dropna(axis=1, how="all").dropna()
    bench = common.pop(BENCHMARK)
    distinct = [c for c in common if (common[c] - bench).abs().max() > 1e-12]
    rows = []
    for block in [10, 20, 60]:
        p = spa_pvalues(bench, common[distinct], block_size=block, reps=reps)
        rows.append(dict(protocol=protocol, block=block, strategies=len(distinct), days=len(common),
                         first=common.index.min().date(), last=common.index.max().date(),
                         spa_lower=p["lower"], spa_consistent=p["consistent"], spa_upper=p["upper"]))
    return pd.DataFrame(rows)
