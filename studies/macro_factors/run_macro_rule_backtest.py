"""Validation-stage GLD rule strategies and reusable open-to-open backtester.

Place in studies/ and run from the repository root:
    uv run python studies/macro_factors/run_macro_rule_backtest.py

Only train and validation are evaluated. Test data are not evaluated.
Signals use day-t features, orders execute at the next session's open.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# The rules, executor and metrics now live in src/gleams so the benchmark can share them.
from gleams.backtest.ledger import COST, evaluation_window, execute_targets, self_test
from gleams.backtest.ledger import ledger_metrics as metrics
from gleams.signals.macro_rules import rule_signals

from gleams.paths import REPO_ROOT as ROOT  # repo root, wherever the script lives
INPUT = ROOT / 'data/processed/technical_macro_features.parquet'
OUTPUT = ROOT / 'results/macro_rules_development'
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
