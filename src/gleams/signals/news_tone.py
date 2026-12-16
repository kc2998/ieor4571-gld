"""Kevin's FinBERT news tone signal.

Daily tone = mean FinBERT (positive - negative) over gold headlines published for that
trading day, averaged over the last `window` sessions (days without gold news are skipped,
not counted as zero). Fit: the mean and standard deviation of tone on the training days.
Score = tanh(z), where z is tone in training standard deviations; the position is long when
z is above `threshold`.

Needs data.tone, built from data/processed/finbert/headlines_scores.parquet and the article
files (gleams.data.market.load_tone).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gleams.signals.base import Signal

NEWS_TONE_DEFAULTS = dict(
    window=5,          # sessions of tone to average
    min_articles=1,    # a session needs this many gold headlines to count
    threshold=0.0,     # long when tone z-score is above this
)


def _tone(data, window, min_articles) -> pd.Series:
    t = data.tone
    daily = t["tone"].where(t["n"] >= min_articles)
    return daily.rolling(window, min_periods=1).mean()


def _fit(data, train, window, min_articles, threshold):
    x = _tone(data, window, min_articles)[train.to_numpy()].dropna()
    return {"mean": float(x.mean()), "std": float(x.std()) if len(x) > 20 else float("nan")}


def _z(data, fitted, window, min_articles):
    sd = fitted["std"] if np.isfinite(fitted["std"]) and fitted["std"] > 0 else 1.0
    return (_tone(data, window, min_articles) - fitted["mean"]) / sd


def _position(data, fitted, window, min_articles, threshold):
    return _z(data, fitted, window, min_articles).gt(threshold).astype(float)


def _score(data, fitted, window, min_articles, threshold):
    return np.tanh(_z(data, fitted, window, min_articles) - threshold).fillna(0.0)


def make_news_tone(name=None, **params):
    p = {**NEWS_TONE_DEFAULTS, **params}
    return Signal(name or "News tone", "news_tone", "Kevin", "news", p, _fit, _position, _score,
                  needs=("tone",), note="FinBERT headline tone, z-scored on the training days")


KINDS = {"news_tone": (make_news_tone, NEWS_TONE_DEFAULTS)}
PRESETS = {"news_tone": ("news_tone", {}, "News tone")}
