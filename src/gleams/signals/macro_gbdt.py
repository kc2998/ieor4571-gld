"""Siyuan's gradient boosted direction classifiers for GLD (settings and helpers moved
unchanged from studies/macro_factors/run_macro_gradient_boosting.py).

Each model predicts whether GLD's open to open return over the next h sessions
(entry at the open of t+1, exit at the open of t+1+h) is positive, from one of three
feature groups. The strategy holds GLD when the predicted probability is at least 0.5.
Siyuan's five session models trade every five sessions; one session models trade daily.
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             roc_auc_score)

PARAMS = dict(n_estimators=100, learning_rate=0.03, max_depth=2,
              min_samples_leaf=40, subsample=1.0, random_state=42)
GROUPS = ('technical_only', 'macro_only', 'technical_macro')
HORIZONS = (1, 5)
THRESHOLD = 0.5

# Feature lists as in src/gleams/features/macro_panel.py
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
FEATURE_GROUPS = {'technical_only': TECHNICAL, 'macro_only': MACRO_FEATURES,
                  'technical_macro': TECHNICAL + MACRO_FEATURES}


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


# GLEAMS signal: "gbdt"

GBDT_DEFAULTS = dict(
    features="technical_macro",  # "technical_only" | "macro_only" | "technical_macro"
    horizon=5,                   # sessions ahead the classifier predicts (Siyuan: 1 or 5)
    threshold=THRESHOLD,         # long when P(up) >= threshold
    feature_rows="own",          # "own": rows where this group's features exist | "all": Siyuan's features_ready
    **PARAMS,                    # sklearn GradientBoostingClassifier settings (Siyuan's)
)


def _ready(data, cols, feature_rows="own") -> pd.Series:
    own = data.macro_ready(cols)
    return own & data.macro_ready() if feature_rows == "all" else own


def _labels(data, h):
    """Direction of the open t+1 to open t+1+h return, as Siyuan's target_{h}d."""
    o = data.open
    fwd = o.shift(-(h + 1)) / o.shift(-1) - 1
    return fwd.gt(0).astype(int), fwd


def _gbdt_fit(data, train, features, horizon, threshold, feature_rows, **gb):
    from sklearn.ensemble import GradientBoostingClassifier
    cols = FEATURE_GROUPS[features]
    y, fwd = _labels(data, horizon)
    t = train.astype(bool)
    # Purge: the decision day and every day its label spans must be training days.
    span_ok = (t.astype(float)[::-1].rolling(horizon + 2, min_periods=horizon + 2).min()[::-1]
               .fillna(0).astype(bool))
    rows = _ready(data, cols, feature_rows) & span_ok & fwd.notna()
    if y[rows].nunique() != 2:
        raise ValueError('Training labels require both classes')
    model = GradientBoostingClassifier(**gb).fit(data.macro.loc[rows, cols], y[rows])
    return {"model": model, "fit_rows": int(rows.sum())}


def _prob(data, fitted, features, horizon, feature_rows):
    from gleams.signals.base import hold_every
    cols = FEATURE_GROUPS[features]
    ready = _ready(data, cols, feature_rows)
    prob = pd.Series(np.nan, index=data.close.index)
    prob[ready] = fitted["model"].predict_proba(data.macro.loc[ready, cols])[:, 1]
    if horizon > 1:
        return hold_every(prob.where(ready), horizon, ready[ready].index.min()).where(lambda x: x > 0)
    return prob


def _gbdt_position(data, fitted, features, horizon, threshold, feature_rows, **gb):
    p = _prob(data, fitted, features, horizon, feature_rows)
    return p.ge(threshold).astype(float).where(p.notna()).fillna(0.0)


def _gbdt_score(data, fitted, features, horizon, threshold, feature_rows, **gb):
    return (2 * (_prob(data, fitted, features, horizon, feature_rows) - threshold)).fillna(0.0)


def make_gbdt(name=None, **params):
    from gleams.signals.base import Signal
    p = {**GBDT_DEFAULTS, **params}
    if p["features"] not in FEATURE_GROUPS:
        raise ValueError(f"unknown feature group {p['features']!r}")
    if p["feature_rows"] not in ("own", "all"):
        raise ValueError("feature_rows must be 'own' or 'all'")
    cols = tuple(FEATURE_GROUPS[p["features"]]) if p["feature_rows"] == "own" else None
    return Signal(name or f"GBDT {p['features']} {p['horizon']}d", "gbdt", "Siyuan", "macro", p,
                  _gbdt_fit, _gbdt_position, _gbdt_score, needs=("macro",),
                  note="gradient boosted direction classifier on technical and macro features",
                  extra={"macro_columns": cols})


KINDS = {"gbdt": (make_gbdt, GBDT_DEFAULTS)}
PRESETS = {f"gbdt_{g.split('_')[0]}_{h}d" if g != "technical_macro" else f"gbdt_both_{h}d":
           ("gbdt", dict(features=g, horizon=h), f"GBDT {g} {h}d")
           for h in HORIZONS for g in GROUPS}
