"""Supervised GLD top detection and the accumulate/offload strategy.

Modules
    data       daily GLD, weekly bars, zigzag tops and bottoms, rally episodes
    features   weekly price, volume and candle features (all known at the Friday close)
    labels     top types (blow-off, rally, bear-market bounce), lead labels, candidate weeks
    bayes      Bayesian logistic regression (Laplace approximation)
    selection  stability selection inside a training fold
    cv         grouped, purged 5-fold CV over rally episodes; held-out top metrics; shift null
    news       weekly FinBERT headline embeddings and the contrastive news head
    strategy   walk-forward signals and the weekly accumulate/offload backtest

Run everything with: uv run python 04_models/top_detection/run_top_detection.py
"""
