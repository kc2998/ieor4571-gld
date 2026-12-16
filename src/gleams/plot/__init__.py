"""Standard plots for GLEAMS results. Each returns a matplotlib Figure.

    gl.plot.wealth(result, "walk_forward", ["MA vote", "Buy and hold"])
    gl.plot.sharpe_vs_buy_and_hold(result)
    gl.plot.weights(result, "walk_forward", "Ensemble factor (4)")
    gl.tearsheet(result, "MA vote")            one page: wealth, drawdown, weight, yearly excess

Colours follow gleams.plot.style (purple for the strategy, grey for buy and hold, green
for gains). The report's figures (docs/figure_plan.md) will be built from these functions.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from gleams.plot import style
from gleams.plot.style import GREEN, GREY, GRID, INK, PURPLE, PURPLE_DARK, PROTOCOL_COLORS as COLORS

style.apply()

LABELS = {"single_split": "Single split", "walk_forward": "Walk forward",
          "leave_one_year_out": "Leave one year out"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6)


def _log_dollars(ax):
    """Plain labels (1, 1.5, 2, 3, ...) on a log scale of wealth."""
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1, 1.5, 2, 3, 4, 5, 7)))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())


def wealth(result, protocol: str = "walk_forward", strategies=None, log: bool = True):
    R = result.returns[protocol]
    strategies = strategies or list(R.columns)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name in strategies:
        w = (1 + R[name].dropna()).cumprod()
        if name == "Buy and hold":   # the benchmark: grey, heavier, drawn on top
            ax.plot(w.index, w, color=GREY, lw=2.0, ls="-", zorder=5, label=name)
        else:
            ax.plot(w.index, w, lw=1.3, label=name)
    if log:
        ax.set_yscale("log")
        _log_dollars(ax)
    ax.set_ylabel("Growth of $1 (out of sample)")
    ax.set_title(f"{LABELS.get(protocol, protocol)}, {result.window} window", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _style(ax); fig.tight_layout()
    return fig


def sharpe_vs_buy_and_hold(result):
    s = result.summary
    names = [n for n in s.strategy.unique() if n != "Buy and hold"]
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(names) + 2.0))
    n = len(result.protocols)
    for k, protocol in enumerate(result.protocols):
        t = s[s.protocol == protocol].set_index("strategy").reindex(names)
        y = [i + (k - (n - 1) / 2) * 0.22 for i in range(len(names))]
        ax.scatter(t.sharpe_minus_bh, y, s=22, color=COLORS.get(protocol), label=LABELS.get(protocol, protocol), zorder=3)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Out of sample Sharpe minus buy and hold Sharpe (same days)")
    ax.set_title(f"{result.window} window, {result.execution} execution", loc="left", fontsize=11, pad=24)
    ax.grid(axis="x", color=GRID); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3,
              borderaxespad=0.2, handletextpad=0.2)
    fig.tight_layout()
    return fig


def weights(result, protocol: str, strategy: str):
    w = result.positions[protocol][strategy].dropna()
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.fill_between(w.index, 0, w, step="post", color=PURPLE, alpha=0.7, lw=0)
    ax.set_ylim(0, max(1.05, w.max() * 1.05)); ax.set_ylabel("GLD weight")
    ax.set_title(f"{strategy}: weight ({LABELS.get(protocol, protocol)})", loc="left", fontsize=11)
    _style(ax); fig.tight_layout()
    return fig


def tearsheet(result, strategy: str, protocol: str = "walk_forward"):
    """One page for one strategy: wealth and drawdown vs buy and hold, weight, yearly excess."""
    R = result.returns[protocol]
    r = R[strategy].dropna(); b = R["Buy and hold"].reindex(r.index)
    ws, wb = (1 + r).cumprod(), (1 + b).cumprod()
    fig, axes = plt.subplots(4, 1, figsize=(8, 9), height_ratios=[3, 1.4, 1.2, 1.6])
    ax = axes[0]
    ax.plot(ws.index, ws, color=PURPLE, lw=1.5, label=strategy)
    ax.plot(wb.index, wb, color=GREY, lw=1.1, label="Buy and hold")
    ax.set_yscale("log"); _log_dollars(ax); ax.set_ylabel("Growth of $1"); ax.legend(frameon=False, fontsize=8)
    row = result.summary.query("protocol == @protocol and strategy == @strategy").iloc[0]
    ax.set_title(f"{strategy}, {LABELS.get(protocol, protocol)} ({result.window} window): "
                 f"CAGR {row.cagr:.1%} vs {row.bh_cagr:.1%}, Sharpe {row.sharpe:.2f} vs {row.bh_sharpe:.2f}",
                 loc="left", fontsize=10)
    ax = axes[1]
    for w, c, lab in ((ws, PURPLE, strategy), (wb, GREY, "Buy and hold")):
        ax.plot(w.index, w / w.cummax() - 1, color=c, lw=1)
    ax.set_ylabel("Drawdown")
    ax = axes[2]
    pos = result.positions[protocol][strategy].dropna()
    ax.fill_between(pos.index, 0, pos, step="post", color=PURPLE, alpha=0.6, lw=0); ax.set_ylabel("Weight")
    ax = axes[3]
    yr = pd.DataFrame({"s": r, "b": b}).groupby(r.index.year).apply(lambda g: (1 + g).prod() - 1)
    ex = yr.s - yr.b
    ax.bar(ex.index, ex, color=np.where(ex > 0, GREEN, PURPLE_DARK))
    ax.axhline(0, color=INK, lw=0.8); ax.set_ylabel("Excess return\nvs buy and hold")
    for a in axes:
        _style(a)
    fig.tight_layout()
    return fig
