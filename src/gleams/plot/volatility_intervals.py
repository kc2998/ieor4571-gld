"""Show paired volatility-timing differences from buy and hold with 95% intervals."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from gleams.plot import style


def volatility_intervals(table, path):
    """Draw stationary-block-20 intervals; return/drawdown axes use percentage points."""
    style.apply()
    selected = table.loc[table.scheme.eq("stationary_20")]
    rules = list(selected.rule.unique())
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 8.7))
    titles = ["Annual mean return", "Sharpe ratio", "Maximum drawdown"]
    for ax, metric, title in zip(axes, selected.metric.unique(), titles):
        scale = 1 if metric == "sharpe_diff" else 100
        for y, rule in enumerate(rules):
            row = selected.loc[selected.rule.eq(rule) & selected.metric.eq(metric)].iloc[0]
            color = style.PURPLE if "EWMA" in rule else style.GREEN
            ax.hlines(y, row.ci_lower * scale, row.ci_upper * scale, color=color, lw=2)
            ax.plot(row.observed * scale, y, "o", color=color, ms=5)
        ax.axvline(0, color=style.GREY, ls="--", lw=1)
        ax.set(title=title, xlabel="Difference" if scale == 1 else "Difference (pct. points)")
        ax.set_yticks(np.arange(len(rules)), rules)
        ax.invert_yaxis()
        ax.tick_params(labelsize=10)
        ax.title.set_fontsize(11)
        ax.xaxis.label.set_fontsize(10)
        ax.grid(axis="x", alpha=.4)
        ax.margins(x=.15)
    fig.suptitle("Volatility timing minus buy and hold", fontsize=14)
    fig.text(.5, .045, "Recent walk-forward, 2019 to Nov 2026; 95% paired percentile intervals",
             ha="center", fontsize=10)
    fig.text(.5, .02, "5,000 draws; stationary blocks averaging 20 sessions; no multiplicity adjustment",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .07, 1, .96), h_pad=1.5)
    fig.savefig(path, dpi=200)
    plt.close(fig)
