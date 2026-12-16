"""Unified GLD benchmark: every team strategy, same data, costs, timing and splits.

Run from the repo root (scikit-learn comes from the ml dependency group):
    uv run --group ml python 05_backtest/run_benchmark.py                 # recent window
    uv run --group ml python 05_backtest/run_benchmark.py --window full
    uv run --group ml python 05_backtest/run_benchmark.py --execution close

Strategies come from gold.models.registry(); protocols and windows from
gold.validation.protocols. A strategy whose input file is missing (Siyuan's macro panel,
Vanessa's news factors) is listed as skipped instead of failing the run.

Outputs go to results/benchmark/<window>_<execution>/:
  summary.csv        out of sample metrics per strategy and protocol, with buy and hold
                     on the same days
  yearly.csv         calendar year return per strategy and protocol
  spa.csv            Hansen SPA p-values per protocol (low = some strategy beats buy and hold)
  fits.csv           what each fold fitted (chosen rule, threshold, rows used)
  returns_<protocol>.csv  stitched out of sample daily returns
  sharpe_vs_buy_and_hold.png
"""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from gold.data.market import load_market_data  # noqa: E402
from gold.models import registry  # noqa: E402
from gold.paths import RESULTS  # noqa: E402
from gold.validation.benchmark import (BENCHMARK, run_protocol, spa_table,  # noqa: E402
                                       summarize, yearly)
from gold.validation.protocols import PROTOCOLS, WINDOWS  # noqa: E402

LABELS = {"single_split": "Single split", "walk_forward": "Walk forward",
          "leave_one_year_out": "Leave one year out"}
COLORS = {"single_split": "#4c72b0", "walk_forward": "#dd8452", "leave_one_year_out": "#55a868"}


def plot(summary: pd.DataFrame, path, title: str):
    names = [n for n in summary.strategy.unique() if n != BENCHMARK]
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(names) + 2.0))
    for k, protocol in enumerate(PROTOCOLS):
        s = summary[summary.protocol == protocol].set_index("strategy").reindex(names)
        y = [i + (k - 1) * 0.22 for i in range(len(names))]
        ax.scatter(s.sharpe_minus_bh, y, s=22, color=COLORS[protocol], label=LABELS[protocol], zorder=3)
    ax.axvline(0, color="#333333", lw=1)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Out of sample Sharpe minus buy and hold Sharpe (same days)")
    ax.set_title(title, loc="left", fontsize=11, pad=24)
    ax.grid(axis="x", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3,
              borderaxespad=0.2, handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--window", choices=sorted(WINDOWS), default="recent")
    ap.add_argument("--execution", choices=["open", "close"], default="open")
    ap.add_argument("--only", nargs="*", help="strategy names to run (buy and hold is always added)")
    args = ap.parse_args()

    data = load_market_data()
    window = WINDOWS[args.window]
    strategies = registry()
    if args.only:
        strategies = [s for s in strategies if s.name in set(args.only) | {BENCHMARK}]
    skipped = [s for s in strategies if not data.has(s.needs)]
    strategies = [s for s in strategies if data.has(s.needs)]
    for s in skipped:
        print(f"skipped {s.name}: needs {', '.join(s.needs)} (input file not built)")

    out = RESULTS / "benchmark" / f"{window.name}_{args.execution}"
    out.mkdir(parents=True, exist_ok=True)
    summaries, years, spas, fits = [], [], [], []
    for protocol in PROTOCOLS:
        r, pos, fit = run_protocol(strategies, data, window, protocol, args.execution)
        r = r.dropna(axis=1, how="all")
        r.dropna(how="all").to_csv(out / f"returns_{protocol}.csv", float_format="%.6g")
        summaries.append(summarize(r, pos, protocol))
        years.append(yearly(r, protocol))
        spas.append(spa_table(r, protocol))
        fits.append(fit)
        print(f"{protocol}: done")

    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    pd.concat(years).to_csv(out / "yearly.csv", index=False, float_format="%.4f")
    spa = pd.concat(spas)
    spa.to_csv(out / "spa.csv", index=False, float_format="%.4f")
    pd.concat(fits).to_csv(out / "fits.csv", index=False)
    pd.DataFrame([dict(strategy=s.name, owner=s.owner, family=s.family, needs=" ".join(s.needs),
                       note=s.note, skipped=s in skipped) for s in strategies + skipped]).to_csv(
        out / "strategies.csv", index=False)
    plot(summary, out / "sharpe_vs_buy_and_hold.png",
         f"{window.name} window, {args.execution} execution")

    cols = ["cagr", "sharpe", "max_drawdown", "bh_cagr", "bh_sharpe", "years_beating_bh", "years"]
    pd.set_option("display.width", 160)
    for protocol in PROTOCOLS:
        print(f"\n{LABELS[protocol]}")
        print(summary[summary.protocol == protocol].set_index("strategy")[cols].round(3).to_string())
    print("\nHansen SPA (any strategy beats buy and hold?)")
    print(spa[["protocol", "block", "strategies", "spa_consistent"]].round(3).to_string(index=False))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
