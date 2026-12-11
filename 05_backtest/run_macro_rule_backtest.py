"""Validation-stage GLD rule strategies and reusable open-to-open backtester.

Place in 05_backtest/ and run from the repository root:
    uv run python 05_backtest/run_macro_rule_backtest.py

Only train and validation are evaluated. Test data are not evaluated.
Signals use day-t features, orders execute at the next session's open.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / '01_data/processed/technical_macro_features.parquet'
OUTPUT = ROOT / 'results/macro_rules_development'
COST = 0.0005
TRADING_DAYS = 252
REQUIRED = ['gld_open', 'split', 'features_ready', 'eligible_1d', 'eligible_5d',
            'entry_date', 'exit_date_1d', 'exit_date_5d', 'gld_ma_cross_50_200',
            'real_yield_chg_20d', 'uup_ret_20d', 'breakeven_inflation_chg_20d',
            'high_vix', 'gld_ret_20d']


def read_data(path):
    d = pd.read_csv(path) if path.suffix.lower() == '.csv' else pd.read_parquet(path)
    d['Date'] = pd.to_datetime(d['Date'], errors='raise')
    if d['Date'].isna().any() or d['Date'].duplicated().any():
        raise ValueError('Missing or duplicate dates')
    d = d.sort_values('Date').set_index('Date')
    if missing := set(REQUIRED) - set(d.columns):
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    for col in ['entry_date', 'exit_date_1d', 'exit_date_5d']:
        d[col] = pd.to_datetime(d[col], errors='raise')
    for col in ['features_ready', 'eligible_1d', 'eligible_5d']:
        if not pd.api.types.is_bool_dtype(d[col]):
            d[col] = d[col].astype(str).str.lower().map({'true': True, 'false': False})
        if d[col].isna().any():
            raise ValueError(f'Invalid eligibility flag: {col}')
        d[col] = d[col].astype(bool)
    # Do not evaluate test prices or signals in this development script.
    return d.loc[d['split'].isin(['train', 'validation'])].copy()


def rule_signals(d):
    """Return target GLD weights indexed by the signal date, not execution date."""
    cols = ['gld_ma_cross_50_200', 'real_yield_chg_20d', 'uup_ret_20d',
            'breakeven_inflation_chg_20d', 'high_vix', 'gld_ret_20d']
    if not np.isfinite(d[cols].to_numpy(dtype=float)).all():
        raise ValueError('Rule features are missing or nonfinite')
    if not d['high_vix'].isin([0, 1]).all():
        raise ValueError('Invalid VIX regime')
    trend = d['gld_ma_cross_50_200'].gt(0).astype(float)
    macro = (d['real_yield_chg_20d'].lt(0).astype(float)
             + d['uup_ret_20d'].lt(0).astype(float)) / 2
    # Training EDA hypothesis: reversal in low VIX; negative inflation-change
    # relationship in high VIX. Zero change is classified as no long signal.
    regime = np.where(d['high_vix'].eq(1),
                      d['breakeven_inflation_chg_20d'].lt(0), d['gld_ret_20d'].lt(0))
    return pd.DataFrame({'Buy_and_Hold': 1.0, 'Fixed_50pct': 0.5,
                         'MA_50_200': trend, 'Yield_USD': macro,
                         'MA_Macro': trend * macro,
                         'Regime_Aware': regime.astype(float)}, index=d.index)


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


def metrics(ledger):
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


def evaluate(d, cost):
    prices, weekly, daily = evaluation_window(d)
    ledgers, stats = {}, []
    for frequency, dates in [('weekly', weekly), ('daily', daily)]:
        signals = rule_signals(d.loc[dates])
        # Daily MA is a conventional benchmark; other daily rules are a
        # prespecified frequency sensitivity, not additional tuned strategies.
        if frequency == 'daily':
            signals = signals.drop(columns=['Buy_and_Hold'])
        for name in signals.columns:
            target = signals[name].copy()
            target.index = pd.DatetimeIndex(d.loc[dates, 'entry_date'])
            ledger = execute_targets(prices, target, cost)
            key = f'{name}_{frequency}'
            ledgers[key] = ledger
            stats.append({'strategy': key, 'frequency': frequency,
                          'first_open': prices.index[0], 'last_open': prices.index[-1],
                          **metrics(ledger)})
    return pd.DataFrame(stats).set_index('strategy'), ledgers


def plot_weekly(ledgers, path):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, d in ledgers.items():
        if name.endswith('_weekly'):
            curve = pd.concat([pd.Series([1.0], index=[d['entry_date'].iloc[0]]), d['wealth']])
            ax.plot(curve.index, curve, label=name.removesuffix('_weekly'))
    ax.set(title='GLD rule strategies (weekly rebalancing)', ylabel='Growth of $1', xlabel='Date')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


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


def main(path=INPUT, output=OUTPUT, cost=COST):
    self_test()
    d = read_data(path)
    output.mkdir(parents=True, exist_ok=True)
    combined = []
    for split in ['train', 'validation']:
        part = d.loc[d['split'].eq(split)]
        table, ledgers = evaluate(part, cost)
        table.to_csv(output / f'{split}_metrics.csv')
        combined.append(table.assign(split=split))
        pd.concat(ledgers, names=['strategy', 'Date']).reset_index().to_csv(
            output / f'{split}_daily_ledger.csv', index=False)
        pd.DataFrame({name: frame['wealth'] for name, frame in ledgers.items()}).to_csv(
            output / f'{split}_equity_curves.csv')
        plot_weekly(ledgers, output / f'{split}_weekly_equity.png')
        cols = ['cumulative_return', 'annualized_mean', 'annualized_vol', 'max_drawdown',
                'sharpe_rf0', 'avg_exposure', 'annualized_turnover']
        print(f'\n{split.upper()} | {table.first_open.iloc[0].date()} to '
              f'{table.last_open.iloc[0].date()} | {table.sessions.iloc[0]} return intervals')
        print(table[cols].round(4).to_string())
    pd.concat(combined).to_csv(output / 'all_development_metrics.csv')
    print(f'\nCost: {cost * 10000:g} bps per traded notional; cash earns 0%; no terminal liquidation.')
    print(f'No test performance calculated. Saved to {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--cost', type=float, default=COST)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        main(args.input, args.output, args.cost)
