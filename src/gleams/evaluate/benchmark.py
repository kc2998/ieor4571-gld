"""Run signals and portfolios under the shared protocols with one engine and one set of costs.

For each protocol fold, every object (a Signal or a Portfolio) is fitted on the fold's
training days, and its weight and score are kept on the fold's test days only. Test days
from all folds are stitched into one out of sample series per object, which is what every
summary scores.

Shared conventions:
- prices from data/raw/GLD_daily_2004_2026_yfinance.csv
- timing from gleams.backtest.engine.decision_returns ("open" by default)
- cost_bp one way on every change in weight (5 bp by default), 0% on cash
- every object is compared with buy and hold on exactly the same days
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from gleams.backtest.engine import TRADING_DAYS, decision_returns, max_drawdown
from gleams.evaluate.protocols import PROTOCOLS, WINDOWS, Window, folds
from gleams.evaluate.significance import spa_pvalues

MIN_TRAIN_DAYS = 250
BENCHMARK = "Buy and hold"


def _record(fitted: dict) -> dict:
    out = {}
    for k, v in fitted.items():
        if isinstance(v, (int, float, str, bool, np.integer, np.floating)) or v is None:
            out[k] = v
        elif isinstance(v, (dict, list, tuple)) and k not in ("member_fitted",):
            try:
                out[k] = json.dumps(v, default=str)
            except TypeError:
                pass
    return out


def run_protocol(objects, data, window: Window, protocol: str, execution: str = "open",
                 cost_bp: float = 5.0):
    """Out of sample daily returns, weights and scores per object, plus one row per fit."""
    idx = data.close.index
    names = [o.name for o in objects]
    returns = pd.DataFrame(np.nan, index=idx, columns=names)
    positions, scores = returns.copy(), returns.copy()
    fits = []
    cost = cost_bp / 1e4
    for fold in folds(idx, window, protocol):
        for o in objects:
            row = dict(protocol=protocol, fold=fold.label, strategy=o.name)
            if not data.has(o.needs):
                continue
            start = data.available_from(o.needs)
            train = fold.train & (idx >= start)
            test = fold.test & (idx >= start)
            if train.sum() < MIN_TRAIN_DAYS or test.sum() == 0:
                fits.append(row | dict(status="skipped: too little data"))
                continue
            try:
                pos, fitted = o.run(data, train)
            except ValueError as e:
                fits.append(row | dict(status=f"skipped: {e}"))
                continue
            r = decision_returns(data.prices, pos, cost, execution).iloc[:, 0]
            keep = test & r.notna()
            returns.loc[keep, o.name] = r[keep]
            positions.loc[keep, o.name] = pos[keep]
            scores.loc[keep, o.name] = o.score(data, fitted)[keep]
            fits.append(row | dict(status="ok", train_days=int(train.sum()),
                                   test_days=int(keep.sum())) | _record(fitted))
    return returns, positions, scores, pd.DataFrame(fits)


def _stats(r: pd.Series, pos: pd.Series | None = None) -> dict:
    r = r.dropna()
    years = len(r) / TRADING_DAYS
    wealth = (1 + r).prod()
    sd = r.std() * np.sqrt(TRADING_DAYS)
    out = dict(days=len(r), first=r.index.min().date(), last=r.index.max().date(),
               cagr=wealth ** (1 / years) - 1 if years > 0 else np.nan,
               mean_annual=r.mean() * TRADING_DAYS, vol_annual=sd,
               sharpe=r.mean() * TRADING_DAYS / sd if sd > 0 else np.nan,
               max_drawdown=max_drawdown(r))
    if pos is not None:
        p = pos.reindex(r.index)
        out |= dict(avg_weight=p.mean(), trades_per_year=p.diff().abs().gt(1e-12).sum() / years)
    return out


def summarize(returns: pd.DataFrame, positions: pd.DataFrame, protocol: str,
              bench: pd.Series | None = None) -> pd.DataFrame:
    """Each object against buy and hold on exactly the same out of sample days."""
    rows = []
    if bench is None:
        bench = returns[BENCHMARK]
    for name in returns.columns:
        r = returns[name].dropna()
        if r.empty:
            continue
        b = bench.reindex(r.index)
        st = _stats(r, positions[name])
        bh = _stats(b)
        by_year = pd.DataFrame({"s": r, "b": b}).groupby(r.index.year).apply(
            lambda g: pd.Series({"s": (1 + g.s).prod() - 1, "b": (1 + g.b).prod() - 1}))
        rows.append(dict(protocol=protocol, strategy=name, **st,
                         bh_cagr=bh["cagr"], bh_sharpe=bh["sharpe"], bh_max_drawdown=bh["max_drawdown"],
                         cagr_minus_bh=st["cagr"] - bh["cagr"], sharpe_minus_bh=st["sharpe"] - bh["sharpe"],
                         years=len(by_year), years_beating_bh=int((by_year.s > by_year.b).sum())))
    return pd.DataFrame(rows)


def yearly(returns: pd.DataFrame, protocol: str) -> pd.DataFrame:
    out = returns.groupby(returns.index.year).apply(lambda g: (1 + g).prod(min_count=1) - 1)
    out.index.name = "year"
    return out.reset_index().melt(id_vars="year", var_name="strategy", value_name="return").assign(
        protocol=protocol).dropna()


def spa_table(returns: pd.DataFrame, protocol: str, reps: int = 2000) -> pd.DataFrame:
    """Hansen SPA: can any object beat buy and hold on mean daily return, after accounting
    for how many were tried? Uses days where every object has a return. Objects whose
    returns equal buy and hold on those days are left out."""
    common = returns.dropna(axis=1, how="all").dropna()
    if BENCHMARK not in common or common.shape[1] < 2:
        return pd.DataFrame()
    bench = common.pop(BENCHMARK)
    distinct = [c for c in common if (common[c] - bench).abs().max() > 1e-12]
    rows = []
    if not distinct:
        return pd.DataFrame()
    for block in [10, 20, 60]:
        p = spa_pvalues(bench, common[distinct], block_size=block, reps=reps)
        rows.append(dict(protocol=protocol, block=block, strategies=len(distinct), days=len(common),
                         first=common.index.min().date(), last=common.index.max().date(),
                         spa_lower=p["lower"], spa_consistent=p["consistent"], spa_upper=p["upper"]))
    return pd.DataFrame(rows)


def signal_quality(scores: pd.DataFrame, data, protocol: str, horizons=(1, 5, 20)) -> pd.DataFrame:
    """How well each out of sample score predicts GLD's next returns, before costs and sizing.

    corr_h   Spearman correlation of the score with the open-to-open return over the next h sessions
    hit_h    share of days the score's sign matches that return's sign (score != 0)
    """
    o = data.open
    rows = []
    for name in scores.columns:
        s = scores[name].dropna()
        if s.empty or name == BENCHMARK:
            continue
        row = dict(protocol=protocol, strategy=name, days=len(s))
        for h in horizons:
            fwd = (o.shift(-(h + 1)) / o.shift(-1) - 1).reindex(s.index)
            ok = fwd.notna() & s.notna()
            row[f"corr_{h}"] = s[ok].corr(fwd[ok], method="spearman") if s[ok].std() > 0 else np.nan
            nz = ok & (s != 0)
            row[f"hit_{h}"] = float((np.sign(s[nz]) == np.sign(fwd[nz])).mean()) if nz.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


class Result:
    """What gl.run and gl.benchmark return."""

    def __init__(self, window, execution, cost_bp, protocols, returns, positions, scores, fits,
                 summary, years, spa, quality, skipped):
        self.window, self.execution, self.cost_bp, self.protocols = window, execution, cost_bp, protocols
        self.returns, self.positions, self.scores = returns, positions, scores
        self.fits, self.summary, self.yearly, self.spa, self.quality = fits, summary, years, spa, quality
        self.skipped = skipped

    def table(self, protocol: str | None = None, cols=("cagr", "sharpe", "max_drawdown", "avg_weight",
                                                         "bh_cagr", "bh_sharpe", "years_beating_bh", "years")):
        s = self.summary if protocol is None else self.summary[self.summary.protocol == protocol]
        return s.set_index(["protocol", "strategy"])[list(cols)].round(3)

    def wealth(self, protocol: str) -> pd.DataFrame:
        return (1 + self.returns[protocol].fillna(0)).cumprod()

    def save(self, folder) -> None:
        from pathlib import Path
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        self.summary.to_csv(folder / "summary.csv", index=False, float_format="%.4f")
        self.yearly.to_csv(folder / "yearly.csv", index=False, float_format="%.4f")
        self.spa.to_csv(folder / "spa.csv", index=False, float_format="%.4f")
        self.quality.to_csv(folder / "signal_quality.csv", index=False, float_format="%.4f")
        self.fits.to_csv(folder / "fits.csv", index=False)
        pd.DataFrame(self.skipped, columns=["strategy", "reason"]).to_csv(folder / "skipped.csv", index=False)
        for p, r in self.returns.items():
            r.dropna(how="all").to_csv(folder / f"returns_{p}.csv", float_format="%.6g")
            self.positions[p].dropna(how="all").to_csv(folder / f"weights_{p}.csv", float_format="%.4g")

    def __repr__(self) -> str:
        n = self.summary.strategy.nunique() if len(self.summary) else 0
        return (f"Result({n} strategies, protocols {self.protocols}, window {self.window}, "
                f"{self.execution} fills, {self.cost_bp} bp; {len(self.skipped)} skipped)")


def benchmark(objects, data, protocols="all", window="recent", execution="open", cost_bp=5.0,
              spa_reps=2000, include_buy_and_hold=True, verbose=True) -> Result:
    """Fit and score every object under every protocol. Objects lacking data are skipped."""
    from gleams.signals import signal as make_signal
    objects = list(objects) if isinstance(objects, (list, tuple)) else [objects]
    if include_buy_and_hold and BENCHMARK not in [o.name for o in objects]:
        objects = [make_signal("buy_and_hold")] + objects
    protocols = PROTOCOLS if protocols == "all" else ([protocols] if isinstance(protocols, str) else protocols)
    win = WINDOWS[window] if isinstance(window, str) else window
    skipped = [(o.name, "needs " + ", ".join(data.missing(o.needs))) for o in objects if not data.has(o.needs)]
    if verbose:
        for name, why in skipped:
            print(f"skipped {name}: {why}")
    run = [o for o in objects if data.has(o.needs)]
    R, P, S, sums, years, spas, quals, fits = {}, {}, {}, [], [], [], [], []
    for protocol in protocols:
        r, pos, sc, fit = run_protocol(run, data, win, protocol, execution, cost_bp)
        R[protocol], P[protocol], S[protocol] = r, pos, sc
        sums.append(summarize(r, pos, protocol))
        years.append(yearly(r, protocol))
        if spa_reps:
            spas.append(spa_table(r, protocol, spa_reps))
        quals.append(signal_quality(sc, data, protocol))
        fits.append(fit)
        if verbose:
            print(f"{protocol}: done")
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()
    return Result(win.name, execution, cost_bp, protocols, R, P, S, cat(fits), cat(sums), cat(years),
                  cat(spas), cat(quals), skipped)
