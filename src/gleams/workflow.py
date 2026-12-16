"""Runs defined in YAML files (experiments/*.yaml), each saved with a record of how it was made.

    gl.run_experiment("experiments/ensembles_recent.yaml")
    gleams run experiments/ensembles_recent.yaml

An experiment file names the signals and portfolios to run and the evaluation settings:

    name: ensembles_recent
    evaluate: {window: recent, protocols: all, execution: open, cost_bp: 5}
    signals: [ma_vote, {kind: trend, rule: fixed, fast: 5, slow: 20, name: MA 5-20}, {group: price}]
    portfolios:
      - {name: Trend sized by vol, signals: [ma_vote], sizing: vol_target}
      - {name: Ensemble factor, signals: {group: fast}, combine: factor, shrink: 0.5}

Each run writes results/<name>/<timestamp>/: the result tables (summary, yearly, spa,
signal_quality, fits, skipped, returns and weights per protocol), the Sharpe figure, and
run.json with the experiment file, the git commit, the data manifest status and package
versions, so any number can be traced to the exact code and data that made it.
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

from gleams.config import config
from gleams.paths import REPO_ROOT, RESULTS


def _signals(spec) -> list:
    from gleams.signals import Signal, signal, suite
    if spec is None:
        return []
    if isinstance(spec, (str, dict)):
        spec = [spec]
    out = []
    for item in spec:
        if isinstance(item, Signal):
            out.append(item)
        elif isinstance(item, str):
            out.append(signal(item))
        elif "group" in item:
            out += suite(item["group"])
        else:
            item = dict(item)
            kind = item.pop("kind", None) or item.pop("preset")
            out.append(signal(kind, **item))
    return out


def objects_from_spec(spec: dict) -> list:
    from gleams.portfolio import portfolio
    objs = _signals(spec.get("signals"))
    for p in spec.get("portfolios") or []:
        p = dict(p)
        members = _signals(p.pop("signals"))
        objs.append(portfolio(members, **p))
    names = [o.name for o in objs]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(f"names must be unique in an experiment: {sorted(dupes)}")
    return objs


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def run_experiment(path, data=None, out_dir=None, verbose=True):
    from gleams.data.check import check
    from gleams.data.market import load_market_data
    from gleams.evaluate.benchmark import benchmark
    from gleams.plot import sharpe_vs_buy_and_hold

    path = Path(path)
    spec = yaml.safe_load(path.read_text())
    ev = {**config("evaluate"), **(spec.get("evaluate") or {})}
    data = data or load_market_data()
    objs = objects_from_spec(spec)
    res = benchmark(objs, data, protocols=ev["protocols"], window=ev["window"], execution=ev["execution"],
                    cost_bp=ev["cost_bp"], spa_reps=ev["spa_reps"], verbose=verbose)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(out_dir) if out_dir else RESULTS / spec.get("name", path.stem) / stamp
    res.save(out)
    if len(res.summary):
        fig = sharpe_vs_buy_and_hold(res)
        fig.savefig(out / "sharpe_vs_buy_and_hold.png", dpi=200)
    import importlib.metadata as md
    versions = {}
    for pkg in ("pandas", "numpy", "scikit-learn", "statsmodels", "arch", "xgboost"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    record = dict(experiment=spec, evaluate=ev, run_at=stamp,
                  git_commit=_git("rev-parse", "HEAD"), git_dirty=bool(_git("status", "--porcelain")),
                  data=check(data, verbose=False)[["input", "present", "dates", "manifest"]].to_dict("records"),
                  python=platform.python_version(), versions=versions,
                  strategies=[o.describe() for o in objs], skipped=res.skipped)
    (out / "run.json").write_text(json.dumps(record, indent=2, default=str))
    if verbose:
        print(f"saved to {out}")
    res.folder = out
    return res
