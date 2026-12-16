"""Frozen out-of-sample GLD evaluation. Place in studies/.
Run from the repository root: uv run python studies/macro_factors/run_macro_final_test.py
No hyperparameter or threshold search; all test results are reported.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier

from gleams.paths import REPO_ROOT as ROOT  # repo root, wherever the script lives
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gleams.signals.macro_gbdt import (  # noqa: E402
    GROUPS, HORIZONS, PARAMS, THRESHOLD, eligible, prediction_metrics, read_groups,
)
from run_macro_rule_backtest import (  # noqa: E402
    COST, REQUIRED, evaluation_window, execute_targets, metrics, rule_signals, self_test,
)

INPUT = ROOT / 'data/processed/technical_macro_features.parquet'
MANIFEST = ROOT / 'data/processed/technical_macro_feature_manifest.json'
VALIDATION = ROOT / 'results/macro_gbdt_development/validation_trading_metrics.csv'
OUTPUT = ROOT / 'results/macro_final_test'
COSTS = (0.0, COST, 0.001)
PRIMARY = 'GBDT_technical_only_5d'


def load_full(path):
    """The development reader intentionally drops test rows; do not use it here."""
    d = pd.read_csv(path) if path.suffix.lower() == '.csv' else pd.read_parquet(path)
    d['Date'] = pd.to_datetime(d['Date'], errors='raise')
    if d.Date.isna().any() or d.Date.duplicated().any():
        raise ValueError('Invalid date index')
    d = d.sort_values('Date').set_index('Date')
    if missing := set(REQUIRED) - set(d.columns):
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    for c in ('entry_date', 'exit_date_1d', 'exit_date_5d'):
        d[c] = pd.to_datetime(d[c], errors='raise')
    for c in ('features_ready', 'eligible_1d', 'eligible_5d'):
        if not pd.api.types.is_bool_dtype(d[c]):
            d[c] = d[c].astype(str).str.lower().map({'true': True, 'false': False})
        if d[c].isna().any():
            raise ValueError(f'Invalid flag: {c}')
        d[c] = d[c].astype(bool)
    expected = np.select([d.index < pd.Timestamp('2020-01-01'),
                          d.index < pd.Timestamp('2022-01-01')],
                         ['train', 'validation'], default='test')
    if not np.array_equal(expected, d.split.to_numpy()):
        raise ValueError('Unexpected split boundaries')
    return d


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def targets_at_entry(test, dates, weights):
    return pd.Series(np.asarray(weights, dtype=float),
                     index=pd.DatetimeIndex(test.loc[dates, 'entry_date']))


def run(path, manifest, validation_path, output):
    self_test()
    if COST != 0.0005 or THRESHOLD != 0.5 or tuple(HORIZONS) != (1, 5):
        raise ValueError('Development settings have changed')
    if PARAMS != dict(n_estimators=100, learning_rate=0.03, max_depth=2,
                      min_samples_leaf=40, subsample=1.0, random_state=42):
        raise ValueError('Development model parameters have changed')
    groups = read_groups(manifest)
    d = load_full(path)
    train, val, test = (d.loc[d.split.eq(s)] for s in ('train', 'validation', 'test'))
    if any(x.empty for x in (train, val, test)):
        raise ValueError('Missing split')
    prices, weekly, daily = evaluation_window(test)
    # Fixed exposure controls are specified by historical validation exposures,
    # never by average exposure observed in the test period.
    vstats = pd.read_csv(validation_path).set_index('strategy')
    targets, metadata, matched = {}, {}, {}
    pred_rows, pred_stats, importance = [], [], []
    for freq, dates in [('weekly', weekly), ('daily', daily)]:
        signals = rule_signals(test.loc[dates])
        if freq == 'daily':
            signals = signals.drop(columns='Buy_and_Hold')
        for rule in signals:
            name = f'{rule}_{freq}'
            targets[name] = targets_at_entry(test, dates, signals[rule])
            metadata[name] = dict(frequency=freq, model_group='rule_or_benchmark', horizon=0)
    for h in HORIZONS:
        # Retain the already-purged labels separately in both development splits.
        # No test labels enter the model; refit once on all eligible pre-2022 rows.
        fit = pd.concat([eligible(train, h, groups['technical_macro']),
                         eligible(val, h, groups['technical_macro'])])
        if not fit[f'exit_date_{h}d'].lt(test.index[0]).all():
            raise ValueError('Fit label crosses test boundary')
        test_h = eligible(test, h, groups['technical_macro'])
        dates = daily if h == 1 else weekly
        freq = 'daily' if h == 1 else 'weekly'
        if not dates.isin(test_h.index).all():
            raise ValueError('Missing eligible trading signals')
        target, forward = f'target_{h}d', f'forward_{h}d'
        y = fit[target].astype(int)
        for group in GROUPS:
            name = f'GBDT_{group}_{h}d'
            model = GradientBoostingClassifier(**PARAMS).fit(fit[groups[group]], y)
            p = pd.Series(model.predict_proba(test_h[groups[group]])[:, 1], index=test_h.index)
            for scope, rows in [('test_all_eligible', test_h),
                                ('test_traded_signals', test_h.loc[dates])]:
                pred_stats.append(dict(model=name, horizon=h, model_group=group, scope=scope,
                                       fit_n=len(fit), **prediction_metrics(rows[target], p.loc[rows.index], rows[forward])))
            targets[name] = targets_at_entry(test, dates, p.loc[dates].ge(THRESHOLD))
            metadata[name] = dict(frequency=freq, model_group=group, horizon=h)
            exposure = float(vstats.loc[name, 'avg_exposure'])
            if not np.isfinite(exposure) or not 0 <= exposure <= 1:
                raise ValueError('Invalid validation exposure')
            control = f'Fixed_validation_exposure_{group}_{h}d'
            targets[control] = targets_at_entry(test, dates, np.full(len(dates), exposure))
            metadata[control] = dict(frequency=freq, model_group='matched_control', horizon=h)
            matched[name] = dict(control=control, fixed_weight=exposure)
            pred_rows.append(pd.DataFrame(dict(model=name, horizon=h, model_group=group,
                signal_date=test_h.index, entry_date=test_h.entry_date.to_numpy(),
                exit_date=test_h[f'exit_date_{h}d'].to_numpy(), prob_up=p.to_numpy(),
                target=test_h[target].to_numpy(), forward_return=test_h[forward].to_numpy(),
                scheduled_trade=test_h.index.isin(dates))))
            importance.extend(dict(model=name, feature=c, impurity_importance=float(i))
                              for c, i in zip(groups[group], model.feature_importances_))
            print(f'{name}: refit {len(fit)} development rows; {len(test_h)} test signals; {len(dates)} scheduled trades')
    output.mkdir(parents=True, exist_ok=True)
    spec = dict(primary_candidate=PRIMARY, primary_comparison='5d combined versus technical',
        fit='train + validation, retaining original split purging', test='2022 onward',
        hyperparameters=PARAMS, threshold=THRESHOLD, feature_groups=groups,
        costs_bps=[round(c*10000) for c in COSTS], primary_cost_bps=5,
        cash_return=0, timing='next open, open-to-open, complete 5-session blocks',
        matched_controls=matched, input_sha256=sha256(path), manifest_sha256=sha256(manifest),
        validation_metrics_sha256=sha256(validation_path), sklearn_version=sklearn.__version__,
        pandas_version=pd.__version__)
    (output / 'final_experiment_spec.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
    all_stats, base_ledgers = [], {}
    for cost in COSTS:
        for name, weights in targets.items():
            ledger = execute_targets(prices, weights, cost)
            all_stats.append(dict(strategy=name, cost_bps=round(cost*10000),
                first_open=prices.index[0], last_open=prices.index[-1], **metadata[name], **metrics(ledger)))
            if cost == COST:
                base_ledgers[name] = ledger
    table = pd.DataFrame(all_stats)
    base = table.loc[table.cost_bps.eq(5)].copy()
    table.to_csv(output / 'test_cost_sensitivity.csv', index=False)
    base.to_csv(output / 'test_trading_metrics.csv', index=False)
    pm = pd.DataFrame(pred_stats)
    pm.to_csv(output / 'test_prediction_metrics.csv', index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(output / 'test_predictions.csv', index=False)
    pd.DataFrame(importance).to_csv(output / 'refit_feature_importance.csv', index=False)
    pd.concat([l.assign(strategy=n).reset_index() for n, l in base_ledgers.items()],
              ignore_index=True).to_csv(output / 'test_daily_ledger.csv', index=False)
    curves = pd.DataFrame({n: l.wealth for n, l in base_ledgers.items()})
    curves = pd.concat([pd.DataFrame(1., index=prices.index[:1], columns=curves.columns), curves])
    curves.to_csv(output / 'test_equity_curves.csv')
    # Report calendar-year contributions on the same daily mark convention.
    years = []
    for name, l in base_ledgers.items():
        for year, part in l.groupby(l.index.year):
            years.append(dict(strategy=name, year=year, sessions=len(part),
                              cumulative_return=(1+part['return']).prod()-1))
    pd.DataFrame(years).to_csv(output / 'test_calendar_year_returns.csv', index=False)
    for tag, names in [('rules', [n for n in curves if n.endswith('_weekly')]),
                       ('gbdt_5d', ['Buy_and_Hold_weekly', 'Fixed_50pct_weekly'] + [f'GBDT_{g}_5d' for g in GROUPS]),
                       ('gbdt_1d', ['Buy_and_Hold_weekly', 'Fixed_50pct_daily'] + [f'GBDT_{g}_1d' for g in GROUPS])]:
        fig, ax = plt.subplots(figsize=(11, 5))
        for n in names:
            ax.plot(curves.index, curves[n], label=n)
        ax.set(title=f'Out-of-sample GLD: {tag}, 5 bps', ylabel='Growth of $1', xlabel='Date')
        ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout()
        fig.savefig(output / f'test_equity_{tag}.png', dpi=160)
        plt.close(fig)
    print(f'\nTEST | {prices.index[0].date()} to {prices.index[-1].date()} | {len(prices)-1} return intervals')
    print('\nTEST PREDICTION METRICS (ALL ELIGIBLE SIGNALS)')
    print(pm.loc[pm.scope.eq('test_all_eligible'), ['model','n','accuracy','always_up_accuracy','roc_auc','spearman_ic','predicted_long_rate']].round(4).to_string(index=False))
    print('\nTEST TRADING METRICS (5 BPS)')
    print(base[['strategy','cumulative_return','annualized_mean','annualized_vol','max_drawdown','sharpe_rf0','avg_exposure','annualized_turnover']].round(4).to_string(index=False))
    print(f'\nSaved frozen test results to {output}')
    return base


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--validation-metrics', type=Path, default=VALIDATION)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.input, args.manifest, args.validation_metrics, args.output)
