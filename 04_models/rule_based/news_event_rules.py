"""Headline-factor event rules for GLD on the frozen news-regime split (no statistical model).

Run from the repo root after news_regimes.py:
    uv run --group ml python 04_models/rule_based/news_event_rules.py

Inputs: 01_data/raw GLD prices (through news_regimes.calendar_prices) and
01_data/processed/news_daily_features.parquet, the five-session headline factor shares
written by news_regimes.py. Outputs: results/news_regimes/event_*.csv and event_*.json, and
the figure results/news_regimes/figures/2026-12-08_news_event_rules.png. Use --figure-only to
redraw the figure from the saved event_rule_trials.csv.

A rule fires on decision date t when a factor's signal passes a threshold fixed on
2016-2019 training values: "change" is the five-session share minus the share of the
preceding, non-overlapping five sessions; "level" is the share itself. A "buy" rule is
in cash and goes long for the next H intervals after a firing; a "sell" rule is long and
goes to cash for the next H intervals. Each state is a long/cash position in [0, 1]
applied to the next-open to following-open return, as in news_regimes.py.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from arch.bootstrap import SPA

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "05_backtest"))
import news_regimes as nr

OUT = nr.OUT
FACTORS = nr.NEWS_FEATURES
SIGNALS = ["change", "level"]
DIRECTIONS = ["jump", "drop"]
QUANTILES = {"90/10": (.90, .10), "95/5": (.95, .05)}
ACTIONS = {"buy": (0., 1.), "sell": (1., 0.)}
HOLDS = [5, 20]
MIN_EVENTS = 10
REPS = 5000


# data

def prices():
    """Price frame and targets from news_regimes, without rewriting its calendar check."""
    keep = nr.save_json
    nr.save_json = lambda *a, **k: None
    try:
        p, _ = nr.calendar_prices()
    finally:
        nr.save_json = keep
    return p


def features(p):
    """Five-session factor shares; sessions whose window starts before 2016 are blanked."""
    f = pd.read_parquet(nr.DERIVED / "news_daily_features.parquet").reindex(p.index)
    first = p.index[p.index >= pd.Timestamp("2016-01-01")][4]
    f.loc[f.index < first, FACTORS] = np.nan
    return f


def masks(p):
    """Training, validation (completed labels only) and final-test decision dates."""
    idx = p.index
    train = (idx >= pd.Timestamp("2016-01-01")) & (idx <= pd.Timestamp("2019-12-31"))
    freeze = p.loc[idx < pd.Timestamp("2023-01-01"), "cutoff"].iloc[-1]
    valid = (idx >= pd.Timestamp("2020-01-01")) & (idx <= pd.Timestamp("2022-12-31")) & p.target.notna() & (p.target_end <= freeze)
    test = (idx >= pd.Timestamp("2023-01-01")) & p.target.notna()
    assert valid.sum() == 754 and test.sum() == 971
    return train, valid, test


# rules

def signal(f, factor, kind):
    s = f[factor]
    return s - s.shift(5) if kind == "change" else s


def trigger(sig, direction, hi, lo):
    fired = sig.gt(hi) if direction == "jump" else sig.lt(lo)
    return fired & sig.notna()


def onsets(fired, mask):
    starts = fired & ~fired.shift(1, fill_value=False)
    return int(starts.loc[mask].sum())


def position(fired, hold, base, on):
    """Event position for the H decision dates starting at each firing; base otherwise."""
    n = np.arange(len(fired))
    last = pd.Series(np.where(fired.to_numpy(), n, np.nan), index=fired.index).ffill()
    active = (n - last.to_numpy()) < hold
    return pd.Series(np.where(active, on, base), index=fired.index)


def rule_name(factor, kind, direction, q, action, hold):
    return f"{action}_{factor}_{kind}_{direction}_{q.replace('/', '-')}_h{hold}"


# inference

def paired_bootstrap(returns, comparisons):
    rng = np.random.default_rng(nr.SEED)
    actual = {n: nr.sample_statistics(returns[n].to_numpy()[None, :])[0] for n in returns}
    rows = []
    for label, block in [("stationary_10", 10), ("stationary_20", 20), ("stationary_60", 60), ("calendar_quarter", None)]:
        if block:
            ix = nr.bootstrap_indices(len(returns), REPS, block, rng)
        else:
            quarters = returns.index.to_period("Q")
            groups = [np.flatnonzero(quarters == q) for q in quarters.unique()]
            ix = np.empty((REPS, len(returns)), dtype=np.int32)
            for b in range(REPS):
                chosen = []
                while sum(len(z) for z in chosen) < len(returns):
                    chosen.append(groups[rng.integers(len(groups))])
                ix[b] = np.concatenate(chosen)[:len(returns)]
        samples = {n: nr.sample_statistics(returns[n].to_numpy()[ix]) for n in returns}
        for lhs, rhs in comparisons:
            point = actual[lhs] - actual[rhs]
            boot = samples[lhs] - samples[rhs]
            for j, metric in enumerate(["annual_mean_difference", "sharpe_difference", "max_drawdown_difference"]):
                lo, hi = np.quantile(boot[:, j], [.025, .975])
                pv = float((1 + np.sum(np.abs(boot[:, j] - point[j]) >= abs(point[j]))) / (REPS + 1))
                rows.append(dict(block=label, lhs=lhs, rhs=rhs, metric=metric, estimate=point[j], ci_low=lo, ci_high=hi, centered_bootstrap_p=pv, reps=REPS))
    return rows


def distinct_paths(returns, names, benchmark):
    """Rules whose return path differs from the benchmark and from every earlier rule."""
    keep, seen = [], set()
    for n in names:
        if (returns[n] - benchmark).std() < 1e-12:
            continue
        digest = hashlib.sha256(returns[n].to_numpy().tobytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            keep.append(n)
    return keep


def spa(returns, names, benchmark, period, family):
    other = distinct_paths(returns, names, benchmark)
    rows = []
    for block in [10, 20, 60]:
        test = SPA(-benchmark.to_numpy(), -returns[other].to_numpy(), block_size=block, reps=REPS, seed=nr.SEED)
        test.compute()
        rows.append(dict(period=period, family=family, block=block, registered_rules=len(names), distinct_rules=len(other), reps=REPS, **test.pvalues.to_dict()))
    return rows


def all_rules(f, train):
    """Thresholds (from training dates only) and positions of every rule in the grid."""
    thresholds, rules = [], {}
    for factor, kind in itertools.product(FACTORS, SIGNALS):
        sig = signal(f, factor, kind)
        values = sig.loc[train].dropna()
        for q, (qh, ql) in QUANTILES.items():
            hi, lo = float(values.quantile(qh)), float(values.quantile(ql))
            for direction in DIRECTIONS:
                fired = trigger(sig, direction, hi, lo)
                thresholds.append(dict(factor=factor, signal=kind, quantiles=q, direction=direction,
                                       threshold=hi if direction == "jump" else lo, training_values=len(values), fired=fired))
                for action, hold in itertools.product(ACTIONS, HOLDS):
                    base, on = ACTIONS[action]
                    rules[rule_name(factor, kind, direction, q, action, hold)] = dict(
                        factor=factor, signal=kind, direction=direction, quantiles=q, action=action, hold=hold,
                        fired=fired, pos=position(fired, hold, base, on))
    return thresholds, rules


def checks(p, f, train, thresholds, rules):
    """Look-ahead and bound checks on the rule grid; every check must pass."""
    rows = []
    for cut in ["2020-01-01", "2024-01-01"]:
        cut = pd.Timestamp(cut)
        f2 = f.copy()
        later = f2.index >= cut
        f2.loc[later, FACTORS] = 1 - f2.loc[later, FACTORS]
        t2, r2 = all_rules(f2, train)
        same_thresholds = all(a["threshold"] == b["threshold"] for a, b in zip(thresholds, t2))
        same_positions = all(rules[n]["pos"].loc[:cut - pd.Timedelta(days=1)].equals(r2[n]["pos"].loc[:cut - pd.Timedelta(days=1)]) for n in rules)
        rows.append(dict(check=f"factor shares changed from {cut.date()}: thresholds", passed=same_thresholds, detail="all thresholds identical"))
        rows.append(dict(check=f"factor shares changed from {cut.date()}: earlier positions", passed=same_positions, detail=f"positions of all {len(rules)} rules identical before the change"))
    values = np.concatenate([r["pos"].to_numpy() for r in rules.values()])
    rows.append(dict(check="position bounds", passed=bool(((values >= 0) & (values <= 1)).all()), detail="long or cash only"))
    rows.append(dict(check="no firing without news", passed=all(not r["fired"].loc[f.news_available.eq(False)].any() for r in rules.values()), detail="sessions with no headlines in the window never fire"))
    for row in rows:
        assert row["passed"], row["check"]
    return rows


# figure

def plot_trials(trials, bh_valid, bh_test):
    """Validation against test annual net mean return for every eligible rule."""
    from matplotlib import font_manager
    font = Path("/System/Library/Fonts/SFNS.ttf")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "legend.fontsize": 13})
    e = trials.loc[trials.eligible]
    fig, ax = plt.subplots(figsize=(7, 6.4), layout="constrained")
    colors = {"buy": "#2166ac", "sell": "#b8860b"}
    labels = {"buy": "Buy rules (cash, long after a firing)", "sell": "Sell rules (long, cash after a firing)"}
    for action in ["buy", "sell"]:
        g = e.loc[e.action.eq(action)]
        ax.scatter(g.validation_annual_mean_pct, g.test_annual_mean_pct, s=22, alpha=.6, color=colors[action], linewidths=0, label=labels[action])
    picks = e.loc[e.selected]
    ax.scatter(picks.validation_annual_mean_pct, picks.test_annual_mean_pct, s=110, facecolors="none", edgecolors="#1a1a1a", linewidths=1.8, label="Picked on validation")
    ax.axhline(bh_test, color="#555555", linewidth=1.2, linestyle="--")
    ax.axvline(bh_valid, color="#555555", linewidth=1.2, linestyle="--")
    box = dict(facecolor="white", edgecolor="none", alpha=.9, pad=1.5)
    ax.text(-9.6, 27.5, f"Buy-and-hold, test {bh_test:.1f}%", fontsize=13, color="#555555", va="center", bbox=box)
    ax.annotate("", xy=(-7.5, bh_test + .3), xytext=(-7.5, 26.3), arrowprops=dict(arrowstyle="-", color="#777777", lw=1))
    ax.text(bh_valid + .3, -9.4, f"Buy-and-hold,\nvalidation {bh_valid:.1f}%", fontsize=13, color="#555555", va="bottom", bbox=box)
    ax.set(xlabel="Validation 2020–2022, % a year", ylabel="Final test 2023–2026, % a year", xlim=(-10, 15), ylim=(-10, 30))
    ax.set_title("Validation return did not predict test return")
    fig.legend(loc="outside lower center", ncol=1, frameon=False, fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.16)
    ax.set_axisbelow(True)
    fig.savefig(nr.FIG / f"{nr.DATE}_news_event_rules.png", dpi=160)
    plt.close(fig)


# run

def main():
    p = prices()
    f = features(p)
    train, valid, test = masks(p)
    target = p.target
    thresholds, rules = all_rules(f, train)
    check_rows = checks(p, f, train, thresholds, rules)
    for row in thresholds:
        fired = row.pop("fired")
        row.update(training_fired_pct=fired.loc[train].mean() * 100, training_onsets=onsets(fired, train),
                   validation_onsets=onsets(fired, valid), test_onsets=onsets(fired, test))
    trials, paths = [], {}
    for name, rule in rules.items():
        fired, pos = rule["fired"], rule["pos"]
        rv, _ = nr.net_returns(pos.loc[valid], target.loc[valid])
        rt, turn = nr.net_returns(pos.loc[test], target.loc[test])
        paths[name] = dict(valid=rv, test=rt, pos=pos, turn=turn)
        m = nr.metrics(rt, pos.loc[test], turn)
        trials.append(dict(rule=name, **{k: rule[k] for k in ["action", "factor", "signal", "direction", "quantiles", "hold"]},
                           training_onsets=onsets(fired, train), validation_onsets=onsets(fired, valid), test_onsets=onsets(fired, test),
                           eligible=onsets(fired, train) >= MIN_EVENTS and onsets(fired, valid) >= MIN_EVENTS,
                           validation_annual_mean_pct=rv.mean() * 252 * 100,
                           validation_sharpe=rv.mean() / rv.std() * np.sqrt(252) if rv.std() > 0 else np.nan,
                           validation_exposure_pct=pos.loc[valid].mean() * 100,
                           **{f"test_{k}": v for k, v in m.items()}))
    trials = pd.DataFrame(trials)
    buy_hold = pd.Series(1., index=p.index)
    bh_valid, _ = nr.net_returns(buy_hold.loc[valid], target.loc[valid])
    bh_test, bh_turn = nr.net_returns(buy_hold.loc[test], target.loc[test])
    reference = pd.read_csv(OUT / "test_metrics.csv").set_index("method").loc["buy_hold"]
    bh_metrics = nr.metrics(bh_test, buy_hold.loc[test], bh_turn)
    assert np.isclose(bh_metrics["total_return_pct"], reference.total_return_pct) and np.isclose(bh_metrics["sharpe"], reference.sharpe)

    selected = {}
    trials["selected"] = False
    for action in ACTIONS:
        pool = trials.loc[trials.eligible & trials.action.eq(action)]
        best = pool.sort_values("validation_annual_mean_pct", ascending=False, kind="stable").iloc[0]
        trials.loc[trials.rule.eq(best.rule), "selected"] = True
        selected[action] = dict(rule=best.rule, criterion="validation net annual mean return, 754 completed 2020-2022 intervals",
                                eligible_candidates=len(pool), validation_annual_mean_pct=best.validation_annual_mean_pct,
                                validation_sharpe=best.validation_sharpe, validation_onsets=int(best.validation_onsets))
    trials["test_beats_buy_hold_mean"] = trials.test_annual_mean_pct > bh_metrics["annual_mean_pct"]
    trials["test_beats_buy_hold_sharpe"] = trials.test_sharpe > bh_metrics["sharpe"]
    nr.table("event_thresholds.csv", thresholds)
    nr.table("event_checks.csv", check_rows)
    nr.table("event_rule_trials.csv", trials)
    nr.save_json("event_selected_rules.json", dict(selected=selected, buy_hold_validation_annual_mean_pct=bh_valid.mean() * 252 * 100,
                                                   buy_hold_validation_sharpe=bh_valid.mean() / bh_valid.std() * np.sqrt(252)))

    picks = [selected["buy"]["rule"], selected["sell"]["rule"]]
    rows = [dict(method="buy_hold", **bh_metrics), dict(method="cash", **nr.metrics(pd.Series(0., index=bh_test.index), pd.Series(0., index=bh_test.index), pd.Series(0., index=bh_test.index)))]
    rows += [dict(method=n, **nr.metrics(paths[n]["test"], paths[n]["pos"].loc[test], paths[n]["turn"])) for n in picks]
    nr.table("event_test_metrics.csv", rows)
    zero = []
    for n in picks:
        r, turn = nr.net_returns(paths[n]["pos"].loc[test], target.loc[test], cost=0)
        zero.append(dict(method=n, **nr.metrics(r, paths[n]["pos"].loc[test], turn, cost=0)))
    nr.table("event_test_zero_cost.csv", zero)

    test_returns = pd.DataFrame({n: paths[n]["test"] for n in picks}).assign(buy_hold=bh_test)
    nr.table("event_paired_bootstrap.csv", paired_bootstrap(test_returns, [(n, "buy_hold") for n in picks]))

    eligible = trials.loc[trials.eligible]
    spa_rows = []
    for period, key, bench in [("validation", "valid", bh_valid), ("test", "test", bh_test)]:
        frame = pd.DataFrame({n: paths[n][key] for n in eligible.rule})
        for family in ["all", "buy", "sell"]:
            names = list(eligible.rule) if family == "all" else list(eligible.loc[eligible.action.eq(family), "rule"])
            spa_rows.extend(spa(frame, names, bench, period, family))
    nr.table("event_spa.csv", spa_rows)

    ledger = pd.concat([p.loc[test, ["cutoff", "fill_time", "target_end", "target"]],
                        pd.DataFrame({f"position_{n}": paths[n]["pos"].loc[test] for n in picks})], axis=1)
    ledger.to_parquet(OUT / "event_test_ledger.parquet")
    summary = dict(rules_tried=len(trials), eligible_rules=int(trials.eligible.sum()),
                   eligible_by_action=trials.loc[trials.eligible].action.value_counts().to_dict(),
                   eligible_beating_buy_hold_mean_test=int(eligible.test_beats_buy_hold_mean.sum()),
                   eligible_beating_buy_hold_sharpe_test=int(eligible.test_beats_buy_hold_sharpe.sum()))
    nr.save_json("event_run_manifest.json", dict(
        run_at_utc=datetime.now(timezone.utc), seed=nr.SEED, cost_per_unit_turnover=nr.COST, reps=REPS,
        code_sha256=nr.sha(Path(__file__)), news_regimes_code_sha256=nr.sha(Path(nr.__file__)),
        features_sha256=nr.sha(nr.DERIVED / "news_daily_features.parquet"),
        price_sha256=nr.sha(nr.RAW / "GLD_daily_2004_2026_yfinance.csv"),
        grid=dict(factors=FACTORS, signals=SIGNALS, directions=DIRECTIONS, quantiles=QUANTILES, actions=ACTIONS, holds=HOLDS, min_onsets_train_and_validation=MIN_EVENTS),
        training="2016-01-01 to 2019-12-31 (thresholds)", validation="2020-2022, 754 completed intervals (selection)",
        test="971 intervals, signals 2023-01-03 to 2026-11-13", strict_news_rows=0, **summary,
        dependencies={m: importlib.metadata.version(m) for m in ["pandas", "numpy", "arch", "pyarrow", "exchange-calendars"]}, python=sys.version))
    plot_trials(trials, bh_valid.mean() * 252 * 100, bh_metrics["annual_mean_pct"])
    print(json.dumps(dict(selected=selected, **summary), indent=2, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure-only", action="store_true")
    if ap.parse_args().figure_only:
        saved = json.loads((OUT / "event_selected_rules.json").read_text())
        bh = pd.read_csv(OUT / "event_test_metrics.csv").set_index("method").loc["buy_hold", "annual_mean_pct"]
        plot_trials(pd.read_csv(OUT / "event_rule_trials.csv"), saved["buy_hold_validation_annual_mean_pct"], bh)
    else:
        main()
