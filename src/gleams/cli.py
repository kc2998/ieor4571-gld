"""Command line interface: `gleams <command>` (installed by uv sync).

    gleams check                         what data is present and which signals are skipped
    gleams list                          every signal preset with owner, kind and settings
    gleams params [kind]                 parameters and defaults of a signal kind (or portfolio)
    gleams run experiments/x.yaml        run an experiment file, save a recorded result
    gleams benchmark [--window recent] [--group all] [--execution open] [--cost-bp 5]
    gleams today ma_vote                 the weight a preset would hold after the latest close
    gleams fetch <source>                download raw data (gleams fetch --help lists sources)
    gleams build <step>                  macro_panel | news_factors | finbert | manifest
"""

from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gleams", description="GLEAMS: GLD trading research toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("list")
    p = sub.add_parser("params"); p.add_argument("kind", nargs="?")
    p = sub.add_parser("run"); p.add_argument("experiment")
    p = sub.add_parser("benchmark")
    p.add_argument("--window", choices=["full", "recent"])
    p.add_argument("--group", default="all", help="signal group: all, fast, price, macro, news, cross_asset, or a theme: direction_price, direction_outside, risk")
    p.add_argument("--only", nargs="*", help="preset names instead of a group")
    p.add_argument("--protocols", nargs="*", choices=["single_split", "walk_forward", "leave_one_year_out"],
                   help="evaluation protocols (default: evaluate.protocols in gleams.yaml)")
    p.add_argument("--execution", choices=["open", "close"])
    p.add_argument("--cost-bp", type=float)
    p.add_argument("--out")
    p = sub.add_parser("today"); p.add_argument("preset")
    from gleams.data.build import BUILD, FETCH
    p = sub.add_parser("fetch"); p.add_argument("source", choices=sorted(FETCH)); p.add_argument("args", nargs="*")
    p = sub.add_parser("build"); p.add_argument("step", choices=sorted(BUILD)); p.add_argument("args", nargs="*")
    a = ap.parse_args(argv)

    import pandas as pd
    import gleams as gl
    pd.set_option("display.width", 160)
    if a.cmd == "check":
        gl.check()
    elif a.cmd == "list":
        print(gl.list_signals().to_string(index=False))
    elif a.cmd == "params":
        from gleams.portfolio import PORTFOLIO_DEFAULTS
        if a.kind in (None, "portfolio"):
            if a.kind is None:
                print("signal kinds:", ", ".join(sorted(gl.KINDS)), "\n")
            print("portfolio:", PORTFOLIO_DEFAULTS)
        else:
            print(a.kind, gl.KINDS[a.kind][1])
        print("\nfull descriptions: docs/parameters.md")
    elif a.cmd == "run":
        res = gl.run_experiment(a.experiment)
        print(res.table().to_string())
    elif a.cmd == "benchmark":
        objs = gl.suite(a.only or a.group)
        res = gl.benchmark(objs, protocols=a.protocols or None, window=a.window, execution=a.execution, cost_bp=a.cost_bp)
        from pathlib import Path
        from gleams.paths import RESULTS
        out = Path(a.out) if a.out else RESULTS / "benchmark" / f"{res.window}_{res.execution}"
        res.save(out)
        gl.plot.sharpe_vs_buy_and_hold(res).savefig(out / "sharpe_vs_buy_and_hold.png", dpi=200)
        print(res.table().to_string())
        if len(res.spa):
            print("\nHansen SPA (any strategy beats buy and hold?)")
            print(res.spa[["protocol", "block", "strategies", "spa_consistent"]].round(3).to_string(index=False))
        print(f"\nsaved to {out}")
    elif a.cmd == "today":
        print(gl.today(gl.signal(a.preset)))
    elif a.cmd == "fetch":
        gl.fetch(a.source, *a.args)
    elif a.cmd == "build":
        gl.build(a.step, *a.args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
