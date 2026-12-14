"""Bootstrap distribution plots for the volatility-timing significance tests.

Run after `volatility_timing_significance.py`:
    uv run python 06_evaluation/volatility_timing_bootstrap_plots.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from gold.data.gld import REPO_ROOT

OUT_DIR = REPO_ROOT / "results" / "volatility_timing"
RULES = ["V1 EWMA", "V2 EWMA", "V1 GARCH", "V2 GARCH"]
COLORS = {"V1 EWMA": "#1f5fa8", "V2 EWMA": "#2e8b57",
          "V1 GARCH": "#d9822b", "V2 GARCH": "#c0392b"}
METRICS = [("mean_excess_annual", "mean_excess", "Annualised mean excess return"),
           ("sharpe_diff", "sharpe_diff", "Sharpe ratio difference"),
           ("mdd_diff", "mdd_diff", "Max-drawdown difference")]


def load_distributions(kind: str, block: int | None) -> dict[str, pd.DataFrame]:
    """Load the stored bootstrap distributions for each rule."""
    data = {}
    for rule in RULES:
        rule_safe = rule.replace(" ", "_")
        if kind == "stationary":
            path = OUT_DIR / f"bootstrap_stationary_{rule_safe}_block{block}.csv"
        else:
            path = OUT_DIR / f"bootstrap_quarterly_{rule_safe}.csv"
        data[rule] = pd.read_csv(path)
    return data


def plot_distributions(kind: str, block: int | None, path: Path):
    """Grid of one small panel per (rule, metric): rules on rows, metrics on columns."""
    data = load_distributions(kind, block)
    if kind == "stationary":
        stationary = pd.read_csv(OUT_DIR / "significance_stationary_bootstrap.csv")
        observed = stationary[stationary.mean_block == block].set_index("rule")
    else:
        observed = pd.read_csv(OUT_DIR / "significance_quarterly_bootstrap.csv"
                               ).set_index("rule")

    n_rows = len(RULES)
    n_cols = len(METRICS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 1.5 * n_rows + 1.2),
                             sharex="col")

    for i, rule in enumerate(RULES):
        for j, (col, pkey, _title) in enumerate(METRICS):
            ax = axes[i, j]
            sample = data[rule][col].to_numpy()
            centred = sample - sample.mean()
            ax.hist(centred, bins=50, density=True, color=COLORS[rule], alpha=0.75)
            obs = float(observed.loc[rule, f"{col}_obs"])
            p = float(observed.loc[rule, f"{pkey}_p"])
            ax.axvline(0, color="#888888", lw=0.8)
            ax.axvline(obs, color="black", lw=1.4, ls="--")
            ax.text(0.98, 0.9, f"obs {obs:+.2f}\np {p:.2f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                    color="black", family="monospace")
            ax.set_yticks([])
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            if i == 0:
                ax.set_title(_title, loc="center", fontsize=10.5)
            if j == 0:
                ax.set_ylabel(rule, fontsize=10, rotation=0, ha="right", va="center",
                              labelpad=14)
            if i == n_rows - 1:
                ax.set_xlabel("Centred bootstrap value", fontsize=9)

    tag = f"stationary block {block}" if kind == "stationary" else "quarterly blocks"
    fig.suptitle(f"Bootstrap distributions, {tag}. "
                 "Dashed line: observed statistic. 'p' = two-sided p-value against "
                 "H0: equality to buy-and-hold.",
                 fontsize=10.5, y=0.99)
    fig.subplots_adjust(top=0.90, bottom=0.08, left=0.1, right=0.98,
                        hspace=0.35, wspace=0.15)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    plot_distributions("stationary", 20, OUT_DIR / "bootstrap_distributions_block20.png")
    plot_distributions("quarterly", None, OUT_DIR / "bootstrap_distributions_quarterly.png")
    print("Wrote bootstrap_distributions_block20.png and bootstrap_distributions_quarterly.png")


if __name__ == "__main__":
    main()
