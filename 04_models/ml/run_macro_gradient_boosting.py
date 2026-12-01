"""Train fixed-capacity GLD gradient boosting models; evaluate validation only.

Save in 04_models/ml/ and run from the project root:
    uv run python 04_models/ml/run_macro_gradient_boosting.py

All models train on the same eligible signal dates within each horizon.
Five-session labels overlap during training; actual five-session trades do not.
No fitting, ranking, prediction or performance evaluation on the test set.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '05_backtest'))
from run_macro_rule_backtest import (COST, evaluate, evaluation_window, execute_targets,
                                     metrics, read_data, self_test)

INPUT = ROOT / '01_data/processed/technical_macro_features.parquet'
MANIFEST = ROOT / '01_data/processed/technical_macro_feature_manifest.json'
OUTPUT = ROOT / 'results/macro_gbdt_development'
PARAMS = dict(n_estimators=100, learning_rate=0.03, max_depth=2,
              min_samples_leaf=40, subsample=1.0, random_state=42)
GROUPS = ('technical_only', 'macro_only', 'technical_macro')
HORIZONS = (1, 5)
THRESHOLD = 0.5


def read_groups(path):
    groups = json.loads(path.read_text(encoding='utf-8'))['feature_groups']
    a, b, both = (groups[g] for g in GROUPS)
    if (len(a), len(b), len(both)) != (12, 13, 25):
        raise ValueError('Unexpected feature counts')
    if set(a) & set(b) or both != a + b or len(set(both)) != 25:
        raise ValueError('Invalid feature groups')
    # Independent allowlist guards against accidentally adding targets or dates.
    allowed = {'gld_ret_1d', 'gld_ret_5d', 'gld_ret_20d', 'gld_ret_60d',
               'gld_ma_gap_20d', 'gld_ma_gap_60d', 'gld_ma_cross_50_200',
               'gld_volatility_20d', 'gld_volatility_60d', 'gld_drawdown_60d',
               'gld_rsi_14d', 'gld_volume_ratio_20d', 'real_yield_level',
               'real_yield_chg_5d', 'real_yield_chg_20d',
               'breakeven_inflation_chg_5d', 'breakeven_inflation_chg_20d',
               'breakeven_inflation_chg_60d', 'uup_ret_5d', 'uup_ret_20d',
               'spy_ret_5d', 'spy_ret_20d', 'vix_level', 'vix_chg_60d', 'high_vix'}
    if set(both) != allowed or not all(c.startswith('gld_') for c in a):
        raise ValueError('Manifest differs from the frozen factor library')
    return groups


def eligible(d, h, cols):
    """Audit features and executable labels on one split only."""
    rows = d.loc[d[f'eligible_{h}d']].copy()
    if rows.empty or not np.isfinite(rows[cols].to_numpy(float)).all():
        raise ValueError('Missing eligible features')
    exit_col, target_col, ret_col = f'exit_date_{h}d', f'target_{h}d', f'forward_{h}d'
    if not rows[target_col].isin([0, 1]).all() or not np.isfinite(rows[ret_col]).all():
        raise ValueError('Invalid labels')
    if not (rows['entry_date'].gt(rows.index.to_series()) &
            rows[exit_col].gt(rows['entry_date']) &
            rows[exit_col].le(d.index[-1])).all():
        raise ValueError('Label date crosses split or violates chronology')
    entries = d['gld_open'].reindex(pd.DatetimeIndex(rows['entry_date'])).to_numpy()
    exits = d['gld_open'].reindex(pd.DatetimeIndex(rows[exit_col])).to_numpy()
    expected = exits / entries - 1
    np.testing.assert_allclose(expected, rows[ret_col], atol=1e-10, rtol=1e-8)
    if not np.array_equal(expected > 0, rows[target_col].to_numpy() == 1):
        raise ValueError('Target does not match executable return')
    return rows


def prediction_metrics(y, prob, forward):
    y = y.astype(int)
    pred = (prob >= THRESHOLD).astype(int)
    return dict(n=len(y), positive_rate=y.mean(), always_up_accuracy=y.mean(),
                accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred) if y.nunique() == 2 else np.nan,
                roc_auc=roc_auc_score(y, prob) if y.nunique() == 2 else np.nan,
                brier=brier_score_loss(y, prob),
                pearson_ic=prob.corr(forward), spearman_ic=prob.corr(forward, method='spearman'),
                predicted_long_rate=pred.mean())


def run(input_path, manifest_path, output):
    self_test()
    groups = read_groups(manifest_path)
    d = read_data(input_path)  # shared reader drops test rows
    train = d.loc[d.split.eq('train')]
    val = d.loc[d.split.eq('validation')]
    if train.index.max() >= val.index.min() or d.split.eq('test').any():
        raise ValueError('Invalid development split')
    prices, weekly, daily = evaluation_window(val)
    benchmark_stats, benchmark_ledgers = evaluate(val, COST)
    ledgers = dict(benchmark_ledgers)
    trading_stats = benchmark_stats.reset_index().assign(model_group='benchmark', horizon=0)
    prediction_stats, model_stats, prediction_rows, importance = [], [], [], []
    for h in HORIZONS:
        train_h = eligible(train, h, groups['technical_macro'])
        val_h = eligible(val, h, groups['technical_macro'])
        target = f'target_{h}d'
        forward = f'forward_{h}d'
        trade_dates = daily if h == 1 else weekly
        freq = 'daily' if h == 1 else 'weekly'
        if not trade_dates.isin(val_h.index).all():
            raise ValueError('Incomplete validation trading calendar')
        y_train = train_h[target].astype(int)
        if y_train.nunique() != 2:
            raise ValueError('Training labels require both classes')
        for group in GROUPS:
            cols = groups[group]
            name = f'GBDT_{group}_{h}d'
            model = GradientBoostingClassifier(**PARAMS)
            model.fit(train_h[cols], y_train)
            prob = pd.Series(model.predict_proba(val_h[cols])[:, 1], index=val_h.index)
            train_prob = pd.Series(model.predict_proba(train_h[cols])[:, 1], index=train_h.index)
            for scope, rows, p in [('train_in_sample', train_h, train_prob),
                                    ('validation_all_eligible', val_h, prob),
                                    ('validation_traded_signals', val_h.loc[trade_dates],
                                     prob.loc[trade_dates])]:
                prediction_stats.append(dict(model=name, horizon=h, model_group=group,
                                             scope=scope, **prediction_metrics(rows[target], p, rows[forward])))
            target_weights = prob.loc[trade_dates].ge(THRESHOLD).astype(float)
            target_weights.index = pd.DatetimeIndex(val.loc[trade_dates, 'entry_date'])
            ledger = execute_targets(prices, target_weights, COST)
            ledgers[name] = ledger
            model_stats.append(dict(strategy=name, model_group=group, horizon=h, frequency=freq,
                                    first_open=prices.index[0], last_open=prices.index[-1], **metrics(ledger)))
            predictions = pd.DataFrame({'model': name, 'horizon': h, 'model_group': group,
                                        'signal_date': val_h.index, 'entry_date': val_h.entry_date.to_numpy(),
                                        'exit_date': val_h[f'exit_date_{h}d'].to_numpy(),
                                        'prob_up': prob.to_numpy(), 'target': val_h[target].to_numpy(),
                                        'forward_return': val_h[forward].to_numpy(),
                                        'scheduled_trade': val_h.index.isin(trade_dates)})
            prediction_rows.append(predictions)
            importance.extend(dict(model=name, feature=c, impurity_importance=float(i))
                              for c, i in zip(cols, model.feature_importances_))
            print(f'{name}: trained on {len(train_h)} rows; validation {len(val_h)} rows; '
                  f'{len(trade_dates)} scheduled signals')
    table = pd.concat([trading_stats, pd.DataFrame(model_stats)], ignore_index=True)
    pred_table = pd.DataFrame(prediction_stats)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / 'validation_trading_metrics.csv', index=False)
    pred_table.to_csv(output / 'prediction_metrics.csv', index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(output / 'validation_predictions.csv', index=False)
    pd.DataFrame(importance).to_csv(output / 'training_feature_importance.csv', index=False)
    pd.DataFrame({name: ledger.wealth for name, ledger in ledgers.items()}).to_csv(output / 'validation_equity_curves.csv')
    pd.concat([ledger.assign(strategy=name).reset_index() for name, ledger in ledgers.items()],
              ignore_index=True).to_csv(output / 'validation_daily_ledger.csv', index=False)
    spec = {'model': 'GradientBoostingClassifier', 'hyperparameters': PARAMS, 'feature_groups': groups,
            'horizons': list(HORIZONS), 'probability_threshold': THRESHOLD, 'cost': COST,
            'cash_return': 0, 'training': '2015-2019', 'validation': '2020-2021',
            'test_evaluated': False, 'weekly_schedule': 'every five sessions, common rule-backtest anchor',
            'training_labels': 'all eligible dates, overlapping for 5d'}
    (output / 'experiment_spec.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
    for h in HORIZONS:
        fig, ax = plt.subplots(figsize=(10, 5))
        names = ['Buy_and_Hold_weekly', 'Fixed_50pct_' + ('daily' if h == 1 else 'weekly')]
        names += [f'GBDT_{g}_{h}d' for g in GROUPS]
        for name in names:
            l = ledgers[name]
            curve = pd.concat([pd.Series([1.0], index=[prices.index[0]]), l.wealth])
            ax.plot(curve.index, curve, label=name)
        ax.set(title=f'Validation: {h}-session GLD prediction strategies', ylabel='Growth of $1', xlabel='Date')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(output / f'validation_equity_{h}d.png', dpi=160)
        plt.close(fig)
    pcols = ['model', 'n', 'positive_rate', 'accuracy', 'balanced_accuracy', 'roc_auc', 'spearman_ic', 'predicted_long_rate']
    print('\nVALIDATION PREDICTION METRICS (ALL ELIGIBLE SIGNALS)\n' +
          pred_table.loc[pred_table.scope.eq('validation_all_eligible'), pcols].round(4).to_string(index=False))
    tcols = ['strategy', 'cumulative_return', 'annualized_mean', 'annualized_vol', 'max_drawdown',
             'sharpe_rf0', 'avg_exposure', 'annualized_turnover']
    print('\nVALIDATION TRADING METRICS\n' + table[tcols].round(4).to_string(index=False))
    print(f'\nNo test performance calculated. Saved to {output}')
    return table, pred_table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.input, args.manifest, args.output)
