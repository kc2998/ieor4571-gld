"""GLEAMS: one toolkit for the team's GLD trading research.

G  Siyuan   gradient boosting on macro factors
L  Jiayao   literature review
E  Vanessa  EWMA volatility timing (and moving average and news event rules)
A  Fei      ARIMA
M  Kevin    media: news sentiment and top detection
S  Yutong   silver ARIMAX and weighted XGBoost

Typical session:

    import gleams as gl
    data = gl.load()                                   # GLD plus whatever optional inputs exist
    gl.check(data)                                     # what is present, what is skipped
    trend = gl.signal("trend", rule="vote")            # one signal, any parameters
    res = gl.run(trend, data, protocol="walk_forward") # fit per fold, score out of sample
    res.table()
    ens = gl.portfolio(gl.suite("fast"), combine="factor")
    bench = gl.benchmark([trend, ens], data)           # every protocol, SPA, signal quality
    gl.tearsheet(bench, "MA vote")

Pipeline: data -> features -> signals -> portfolio (combine, size) -> risk -> evaluate.
Execution (trading) is not implemented; gl.today() returns the weight a strategy would hold.
"""

from __future__ import annotations

import pandas as pd

from gleams import plot
from gleams.config import config
from gleams.data.build import build, fetch
from gleams.data.check import check, write_manifest
from gleams.data.market import MarketData, load_market_data as load
from gleams.evaluate.attribution import attribution
from gleams.evaluate.benchmark import Result, benchmark as _benchmark
from gleams.evaluate.protocols import PROTOCOLS, WINDOWS
from gleams.portfolio import Portfolio, portfolio
from gleams.signals import GROUPS, KINDS, PRESETS, list_signals, signal, suite
from gleams.signals.base import Signal
from gleams.workflow import run_experiment

tearsheet = plot.tearsheet

__all__ = ["load", "check", "signal", "suite", "list_signals", "portfolio", "run", "benchmark",
           "today", "tearsheet", "attribution", "run_experiment", "config", "plot", "fetch", "build",
           "write_manifest", "Signal", "Portfolio", "MarketData", "Result", "PRESETS", "KINDS",
           "GROUPS", "PROTOCOLS", "WINDOWS"]


def _ev(window, execution, cost_bp, protocols, spa_reps):
    ev = config("evaluate")
    return (window or ev["window"], execution or ev["execution"],
            ev["cost_bp"] if cost_bp is None else cost_bp,
            protocols or ev["protocols"], ev["spa_reps"] if spa_reps is None else spa_reps)


def benchmark(objects, data: MarketData | None = None, protocols=None, window=None, execution=None,
              cost_bp=None, spa_reps=None, verbose=True) -> Result:
    """Fit and score signals and portfolios under every protocol, against buy and hold."""
    window, execution, cost_bp, protocols, spa_reps = _ev(window, execution, cost_bp, protocols, spa_reps)
    return _benchmark(objects, data or load(), protocols, window, execution, cost_bp, spa_reps,
                      verbose=verbose)


def run(obj, data: MarketData | None = None, protocol="walk_forward", window=None, execution=None,
        cost_bp=None, verbose=False) -> Result:
    """One signal or portfolio under one protocol (no SPA test)."""
    return benchmark([obj], data, [protocol], window, execution, cost_bp, spa_reps=0, verbose=verbose)


def today(obj, data: MarketData | None = None, window=None) -> dict:
    """The weight a strategy would hold after the latest close, fitted on every day of the window."""
    data = data or load()
    win = WINDOWS[window or config("evaluate.window")]
    idx = data.close.index
    train = pd.Series((idx >= pd.Timestamp(win.start)) & (idx >= data.available_from(obj.needs)), index=idx)
    weight, fitted = obj.run(data, train)
    score = obj.score(data, fitted)
    return {"strategy": obj.name, "as_of": idx[-1].date(), "weight": round(float(weight.iloc[-1]), 4),
            "score": round(float(score.iloc[-1]), 4),
            "fitted": {k: v for k, v in fitted.items() if isinstance(v, (int, float, str, dict, list))
                       and k not in ("score", "member_fitted")}}
