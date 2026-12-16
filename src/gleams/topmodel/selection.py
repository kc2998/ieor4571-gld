"""Stability selection inside a training fold, then a Bayesian fit on the kept features.

Each of B resamples draws whole rally episodes with replacement and fits an L1 logistic regression. A feature is kept if
it gets a nonzero weight in at least `thr` of the resamples, always with the same sign (at most `maxk` features).
Running this inside every training fold keeps the held-out fold out of feature choice.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .bayes import bayes_fit, bayes_predict


def select_features(X: pd.DataFrame, y: pd.Series, episode_ids, B: int = 60, thr: float = 0.6, maxk: int = 10,
                    C: float = 0.05, seed: int = 0) -> list[str]:
    mu, sd = X.mean(), X.std().replace(0, 1); Xs = ((X - mu) / sd).values; e = np.asarray(episode_ids)
    u = np.unique(e); rng = np.random.default_rng(seed); S = np.zeros(Xs.shape[1]); G = np.zeros(Xs.shape[1]); nb = 0
    for _ in range(B):
        idx = np.concatenate([np.where(e == k)[0] for k in rng.choice(u, len(u))])
        if y.values[idx].sum() < 3: continue
        with warnings.catch_warnings():          # scikit-learn >= 1.8 warns that `penalty` is deprecated; it still works
            warnings.simplefilter("ignore", category=FutureWarning); warnings.simplefilter("ignore", category=UserWarning)
            w = LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced",
                                   max_iter=3000).fit(Xs[idx], y.values[idx]).coef_[0]
        S += w != 0; G += np.sign(w); nb += 1
    freq = S / max(nb, 1); cons = np.abs(G) / np.maximum(S, 1)
    keep = [c for c, f, k in sorted(zip(X.columns, freq, cons), key=lambda z: -z[1]) if f >= thr and k >= 0.95][:maxk]
    return keep or list(X.columns[np.argsort(-freq)[:2]])


def nested_bayes(episode_ids: pd.Series, cols=None, log: list | None = None, **kw):
    """fit_predict for cv.cv_predict: select inside the training fold, fit, score the held-out fold."""
    def fit_predict(Xtr, ytr, Xte):
        Xc = Xtr[cols] if cols else Xtr
        keep = select_features(Xc, ytr, episode_ids.loc[Xtr.index].values, **kw)
        if log is not None: log.append(keep)
        return bayes_predict(bayes_fit(Xtr[keep], ytr), Xte[keep])
    return fit_predict
