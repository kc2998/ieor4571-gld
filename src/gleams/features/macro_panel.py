"""Build causal GLD features and split-safe executable return labels.

Save in src/gleams/features/ and run from the repository root:
    uv run python src/gleams/features/macro_panel.py

No model fitting or validation/test performance inspection is performed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gleams.paths import REPO_ROOT as ROOT  # repo root, wherever the script lives
INPUT = ROOT / 'data/processed/macro_market_daily.parquet'
OUTPUT = ROOT / 'data/processed'
RESULTS = ROOT / 'results/macro_features_train'
MACRO = ['real_yield', 'nominal_yield', 'breakeven_inflation', 'vix', 'tbill_3m']
TECHNICAL = [f'gld_ret_{k}d' for k in (1, 5, 20, 60)] + [
    'gld_ma_gap_20d', 'gld_ma_gap_60d', 'gld_ma_cross_50_200',
    'gld_volatility_20d', 'gld_volatility_60d', 'gld_drawdown_60d',
    'gld_rsi_14d', 'gld_volume_ratio_20d',
]
MACRO_FEATURES = [
    'real_yield_level', 'real_yield_chg_5d', 'real_yield_chg_20d',
    'breakeven_inflation_chg_5d', 'breakeven_inflation_chg_20d',
    'breakeven_inflation_chg_60d', 'uup_ret_5d', 'uup_ret_20d',
    'spy_ret_5d', 'spy_ret_20d', 'vix_level', 'vix_chg_60d', 'high_vix',
]
FEATURES = TECHNICAL + MACRO_FEATURES
HORIZONS = (1, 5)


def read_panel(path):
    d = pd.read_csv(path) if path.suffix == '.csv' else pd.read_parquet(path)
    d['Date'] = pd.to_datetime(d['Date'], errors='raise')
    if d['Date'].isna().any() or d['Date'].duplicated().any():
        raise ValueError('Missing or duplicate signal dates')
    d = d.sort_values('Date').set_index('Date')
    required = ['gld_open', 'gld_close', 'gld_volume', 'uup_close', 'spy_close', *MACRO]
    for name in MACRO:
        required += [f'{name}_observation_date', f'{name}_vintage_date', f'{name}_age_days']
    if missing := set(required) - set(d.columns):
        raise ValueError(f'Missing columns: {sorted(missing)}')
    for col in ['gld_open', 'gld_close', 'gld_volume', 'uup_close', 'spy_close']:
        if not (np.isfinite(d[col]) & d[col].gt(0)).all():
            raise ValueError(f'Invalid or missing market value: {col}')
    for name in MACRO:
        obs = pd.to_datetime(d[f'{name}_observation_date'], errors='raise')
        vintage = pd.to_datetime(d[f'{name}_vintage_date'], errors='raise')
        signal = d.index.to_series()
        age = (signal - obs).dt.days
        valid = d[name].notna()
        ok = (obs.le(vintage) & vintage.lt(signal) & age.between(0, 7)
              & age.eq(d[f'{name}_age_days']) & np.isfinite(d[name]))
        if not ok[valid].all():
            raise ValueError(f'{name}: point-in-time audit failed')
    return d


def build_features(d):
    """All feature calculations depend only on current/past signal dates."""
    f = pd.DataFrame(index=d.index)
    p = d['gld_close']
    ret = p.pct_change(fill_method=None)
    for k in (1, 5, 20, 60):
        f[f'gld_ret_{k}d'] = p.pct_change(k, fill_method=None)
    for k in (20, 60):
        f[f'gld_ma_gap_{k}d'] = p / p.rolling(k).mean() - 1
        f[f'gld_volatility_{k}d'] = ret.rolling(k).std() * np.sqrt(252)
    f['gld_ma_cross_50_200'] = p.rolling(50).mean() / p.rolling(200).mean() - 1
    f['gld_drawdown_60d'] = p / p.rolling(60).max() - 1
    # Simple rolling-average RSI (not Wilder-smoothed RSI).
    delta = p.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    total = gain + loss
    f['gld_rsi_14d'] = (100 * gain / total).mask(total.eq(0), 50)
    f['gld_volume_ratio_20d'] = d['gld_volume'] / d['gld_volume'].rolling(20).mean()
    f['real_yield_level'] = d['real_yield']
    for k in (5, 20):
        f[f'real_yield_chg_{k}d'] = d['real_yield'].diff(k)
    for k in (5, 20, 60):
        f[f'breakeven_inflation_chg_{k}d'] = d['breakeven_inflation'].diff(k)
    spy = d['spy_adj_close'] if 'spy_adj_close' in d else d['spy_close']
    if not (np.isfinite(spy) & spy.gt(0)).all():
        raise ValueError('Invalid SPY prices')
    for k in (5, 20):
        f[f'uup_ret_{k}d'] = d['uup_close'].pct_change(k, fill_method=None)
        f[f'spy_ret_{k}d'] = spy.pct_change(k, fill_method=None)
    f['vix_level'] = d['vix']
    f['vix_chg_60d'] = d['vix'].diff(60)
    threshold = d['vix'].rolling(252, min_periods=126).median().shift(1)
    f['high_vix'] = d['vix'].gt(threshold).astype(float).where(threshold.notna() & d['vix'].notna())
    return f[FEATURES].replace([np.inf, -np.inf], np.nan)


def split_dates(index):
    return pd.Series(np.select([index < pd.Timestamp('2020-01-01'),
                                index < pd.Timestamp('2022-01-01')],
                               ['train', 'validation'], default='test'), index=index)


def build_dataset(d):
    f = build_features(d)
    split = split_dates(d.index)
    dates = d.index.to_series()
    # Store prices and cash proxy for later backtesting; not model inputs.
    out = pd.concat([d[['gld_open', 'gld_close', 'tbill_3m']], f], axis=1)
    out['split'] = split
    out['entry_date'] = dates.shift(-1)
    out['features_ready'] = f.notna().all(axis=1)
    for h in HORIZONS:
        end = dates.shift(-(h + 1))
        same_split = split.eq(split.shift(-(h + 1))) & split.eq(split.shift(-1))
        # Mask labels whose execution/exit crosses a split boundary.
        r = (d['gld_open'].shift(-(h + 1)) / d['gld_open'].shift(-1) - 1).where(same_split)
        out[f'exit_date_{h}d'] = end
        out[f'forward_{h}d'] = r
        out[f'target_{h}d'] = r.gt(0).where(r.notna()).astype('Int8')
        out[f'eligible_{h}d'] = out['features_ready'] & r.notna()
        eligible = out[f'eligible_{h}d']
        if not (out.loc[eligible, 'entry_date'] < end[eligible]).all():
            raise AssertionError('Invalid label timing')
        if not same_split[eligible].all():
            raise AssertionError('Cross-split label')
    return out


def run(path=INPUT, output=OUTPUT, results=RESULTS):
    d = read_panel(path)
    out = build_dataset(d)
    # Verify prefix invariance: constructing features on training alone must
    # reproduce the same training feature rows as constructing on all dates.
    train = out['split'].eq('train')
    pd.testing.assert_frame_equal(out.loc[train, FEATURES], build_features(d.loc[train]))
    output.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_parquet(output / 'technical_macro_features.parquet', index=False)
    out.to_csv(output / 'technical_macro_features.csv', index_label='Date')
    groups = {'technical_only': TECHNICAL, 'macro_only': MACRO_FEATURES,
              'technical_macro': FEATURES}
    manifest = {'feature_groups': groups, 'horizons': list(HORIZONS),
                'target_rule': 'positive next-open to h-session exit-open return',
                'split': {'train': 'through 2019-12-31', 'validation': '2020-2021',
                          'test': '2022 onward'},
                'eligibility': 'common complete features and label entirely within split',
                'excluded_from_features': ['gld_open', 'gld_close', 'tbill_3m', 'split',
                                           'entry_date', 'exit dates', 'labels', 'eligibility flags']}
    (output / 'technical_macro_feature_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    counts = out.groupby('split', sort=False).agg(sessions=('split', 'size'),
             features_ready=('features_ready', 'sum'), eligible_1d=('eligible_1d', 'sum'),
             eligible_5d=('eligible_5d', 'sum'))
    counts.to_csv(results / 'split_counts.csv')
    # Training-only diagnostics; never rank or evaluate validation/test labels here.
    summary = out.loc[train, FEATURES].describe().T
    summary['missing_rows'] = out.loc[train, FEATURES].isna().sum()
    summary.to_csv(results / 'training_feature_summary.csv')
    corr = out.loc[train & out['features_ready'], FEATURES].corr(method='spearman')
    corr.to_csv(results / 'training_feature_correlation.csv')
    print(f'Technical features: {len(TECHNICAL)}; macro/cross-market features: {len(MACRO_FEATURES)}')
    print(f'Final model feature count: {len(FEATURES)}')
    print('Point-in-time audit: passed; training prefix invariance: passed')
    print('\nSPLIT AND ELIGIBILITY SUMMARY\n' + counts.to_string())
    print('\nTRAINING FEATURE MISSINGNESS (warm-up included)\n' + summary['missing_rows'].to_string())
    print(f'\nSaved feature dataset to {output}')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT)
    args = parser.parse_args()
    run(args.input)
