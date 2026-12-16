"""Siyuan's open to open GLD/cash executor, moved unchanged from
studies/macro_factors/run_macro_rule_backtest.py so other code can import it.

Unlike gleams.backtest.engine, it lets fractional weights drift between trading dates and
solves for the post cost target weight. studies/run_macro_*.py use it to reproduce
Siyuan's published numbers.
"""

import numpy as np
import pandas as pd

COST = 0.0005
TRADING_DAYS = 252


def evaluation_window(d):
    """Common calendar: complete non-overlapping five-session holding blocks.

    Return open prices, weekly signal dates and daily signal dates. Daily
    sensitivity uses the very same entry and terminal mark as weekly rules.
    """
    if not d.index.is_monotonic_increasing or d.index.has_duplicates:
        raise ValueError('Calendar must be sorted and unique')
    ready = np.flatnonzero(d['eligible_5d'].to_numpy())
    if len(ready) == 0:
        raise ValueError('No eligible five-session signals')
    first, last = int(ready[0]), int(ready[-1])
    weekly = np.arange(first, last + 1, 5)
    end = int(weekly[-1]) + 6
    if end >= len(d) or not d['eligible_5d'].iloc[weekly].all():
        raise ValueError('Incomplete weekly calendar; do not compress missing sessions')
    daily = np.arange(first, end - 1)
    if not d['eligible_1d'].iloc[daily].all():
        raise ValueError('Incomplete daily comparison calendar')
    for positions, h in [(weekly, 5), (daily, 1)]:
        if not np.array_equal(d['entry_date'].iloc[positions].to_numpy(),
                              d.index[positions + 1].to_numpy()):
            raise ValueError('Entry date mismatch')
        if not np.array_equal(d[f'exit_date_{h}d'].iloc[positions].to_numpy(),
                              d.index[positions + h + 1].to_numpy()):
            raise ValueError('Exit date mismatch')
    prices = d['gld_open'].iloc[first + 1:end + 1]
    return prices, d.index[weekly], d.index[daily]


def execute_targets(prices, targets, cost=COST):
    """Self-financing long-only GLD/cash portfolio, daily open-to-open marks.

    targets: Series indexed by execution open dates; no order on absent dates.
    Weights are post-cost target fractions. Cash earns zero. Pay entry and
    rebalance costs on actual traded notional, not simply target differences.
    The terminal open is marked to market without forced liquidation.
    """
    if not 0 <= cost < 1:
        raise ValueError('Invalid transaction cost')
    if len(prices) < 2 or not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError('Invalid price calendar')
    if not (np.isfinite(prices) & prices.gt(0)).all():
        raise ValueError('Invalid GLD opens')
    if (targets.index.has_duplicates or not targets.index.isin(prices.index[:-1]).all()
            or not (np.isfinite(targets) & targets.between(0, 1)).all()
            or prices.index[0] not in targets.index):
        raise ValueError('Invalid execution targets')
    nav, weight = 1.0, 0.0
    rows = []
    for start, end, p0, p1 in zip(prices.index[:-1], prices.index[1:],
                                  prices.iloc[:-1], prices.iloc[1:]):
        before = weight
        turnover = 0.0
        rebalanced = start in targets.index
        if rebalanced:
            weight = float(targets.loc[start])
            # Solve exact target weight after paying proportional trading cost.
            delta = weight - before
            turnover = delta / (1 + cost * weight) if delta >= 0 else -delta / (1 - cost * weight)
        fee = cost * turnover
        asset_return = float(p1 / p0 - 1)
        gross = 1 + weight * asset_return
        net = (1 - fee) * gross
        nav *= net
        rows.append({'entry_date': start, 'Date': end, 'gld_return': asset_return,
                     'weight_before': before, 'weight': weight, 'turnover': turnover,
                     'cost_fraction': fee, 'rebalanced': rebalanced,
                     'return': net - 1, 'wealth': nav})
        # Positions drift between actual trading dates, rather than implicitly
        # rebalancing a fractional portfolio every day without paying costs.
        weight = weight * (1 + asset_return) / gross
    out = pd.DataFrame(rows).set_index('Date')
    out['drawdown'] = out['wealth'] / out['wealth'].cummax().clip(lower=1) - 1
    return out


def ledger_metrics(ledger):
    r = ledger['return']
    n = len(r)
    mean, std = r.mean(), r.std(ddof=1)
    ann_mean, ann_vol = mean * TRADING_DAYS, std * np.sqrt(TRADING_DAYS)
    total = ledger['wealth'].iloc[-1] - 1
    cagr = (1 + total) ** (TRADING_DAYS / n) - 1
    mdd = -ledger['drawdown'].min()
    return {'sessions': n, 'mean_daily_return': mean, 'daily_std': std,
            'annualized_mean': ann_mean, 'annualized_vol': ann_vol,
            'cumulative_return': total, 'cagr': cagr, 'max_drawdown': mdd,
            'sharpe_rf0': ann_mean / ann_vol if ann_vol > 0 else np.nan,
            'calmar': cagr / mdd if mdd > 0 else np.nan,
            'annualized_turnover': ledger['turnover'].sum() * TRADING_DAYS / n,
            'avg_exposure': ledger['weight'].mean(),
            'trade_count': int(ledger['turnover'].gt(1e-10).sum())}


def self_test():
    idx = pd.date_range('2020-01-01', periods=4)
    p = pd.Series([100., 110., 99., 108.9], index=idx)
    full = execute_targets(p, pd.Series([1.], index=idx[:1]), 0)
    assert np.isclose(full['wealth'].iloc[-1], p.iloc[-1] / p.iloc[0])
    assert np.isclose(full['drawdown'].min(), -0.10)
    cash = execute_targets(p, pd.Series([0.], index=idx[:1]), COST)
    assert np.allclose(cash['wealth'], 1)
    half = execute_targets(p, pd.Series([0.5], index=idx[:1]), 0)
    assert np.isclose(half['wealth'].iloc[-1], 0.5 + 0.5 * p.iloc[-1] / p.iloc[0])
    assert half['turnover'].iloc[1:].eq(0).all()
    flat = pd.Series(100., index=idx)
    round_trip = execute_targets(flat, pd.Series([1., 0.], index=idx[:2]), COST)
    assert np.isclose(round_trip['wealth'].iloc[-1], (1 - COST) / (1 + COST))
    assert np.isclose(round_trip['turnover'].iloc[0], 1 / (1 + COST))
    assert np.isclose(round_trip['turnover'].iloc[1], 1)
    # A daily fractional target must pay to rebalance drifted exposure.
    daily = execute_targets(p, pd.Series(0.5, index=idx[:-1]), COST)
    assert daily['turnover'].iloc[1:].gt(0).all()
    print('Backtester self-tests: passed')
