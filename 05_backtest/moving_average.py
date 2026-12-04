"""Moving average layers A, B and C on GLD: metrics tables and exploratory timeline charts.

Run from the repo root:
    uv run python 04_models/rule_based/moving_average/explore.py

Outputs go to results/moving_average/.
"""

import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from gold.backtest.engine import metrics, strategy_returns
from gold.data.gld import REPO_ROOT, load_gld_close

_MA_DIR = Path(__file__).resolve().parent.parent / "04_models" / "rule_based" / "moving_average"
sys.path.insert(0, str(_MA_DIR))
from rules import (  # noqa: E402
    TEST, TRAIN, all_signals, build, ensemble_positions, rule_universe, window_pairs,
)

OUT_DIR = REPO_ROOT / "results" / "moving_average"
ROLL = 252
REGIME_LOOKBACK = 126
REGIME_THRESHOLD = 0.10
REGIME_MIN_DAYS = 21

BLUE, ORANGE, GREEN, PURPLE, GREY = "#1f5fa8", "#d9822b", "#2e8b57", "#7b4fa0", "#555555"
REGIME_COLORS = {"Uptrend": "#dcebf7", "Downtrend": "#f7dede", "Sideways": "#ffffff"}


def period_metrics(returns, positions, layer, start, end):
    """Metrics for one period, with each rule's layer."""
    m = metrics(returns.loc[start:end], positions.loc[start:end])
    m.insert(0, "layer", pd.Series(layer))
    return m


def regimes(close: pd.Series) -> pd.Series:
    """Regime label from GLD's past 6-month return: above +10%, below -10%, or between.

    Up or down stretches shorter than REGIME_MIN_DAYS trading days are shown as sideways.
    """
    past = close / close.shift(REGIME_LOOKBACK) - 1
    lab = pd.Series("Sideways", index=close.index)
    lab[past > REGIME_THRESHOLD] = "Uptrend"
    lab[past < -REGIME_THRESHOLD] = "Downtrend"
    seg_id = lab.ne(lab.shift()).cumsum()
    seg_len = lab.groupby(seg_id).transform("size")
    lab[(seg_len < REGIME_MIN_DAYS) & (lab != "Sideways")] = "Sideways"
    lab[past.isna()] = np.nan
    return lab


def shade(ax, lab: pd.Series):
    """Shade the background of ax by regime."""
    lab = lab.dropna()
    change = lab.ne(lab.shift()).cumsum()
    for _, seg in lab.groupby(change):
        color = REGIME_COLORS[seg.iloc[0]]
        if seg.iloc[0] != "Sideways":
            ax.axvspan(seg.index[0], seg.index[-1], color=color, lw=0, zorder=0)


def rolling_excess(returns: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Past-year compounded return of each column minus buy-and-hold's, in percentage points."""
    logw = np.log1p(returns[cols + ["Buy-and-hold"]]).rolling(ROLL).sum()
    growth = np.expm1(logw)
    return (growth[cols].sub(growth["Buy-and-hold"], axis=0)) * 100


def style_time_axis(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def mark_split(ax):
    ax.axvline(pd.Timestamp(TEST[0]), color=GREY, lw=1, ls="--", zorder=3)


def plot_rolling_lines(close, returns, lab, groups, path):
    """Price panel plus one panel per group of rules, rolling 1-year excess return, regime shading."""
    fig, axes = plt.subplots(len(groups) + 1, 1, figsize=(9, 2.6 + 2.8 * len(groups)), sharex=True,
                             gridspec_kw={"height_ratios": [0.8] + [1] * len(groups)})
    start = returns.index[ROLL + 60]
    ax = axes[0]
    shade(ax, lab.loc[start:])
    ax.plot(close.loc[start:], color="#b8860b", lw=1.2)
    ax.set_yscale("log")
    ax.set_yticks([50, 100, 200, 400])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel("GLD close\n(US$, log scale)")
    ax.set_title("GLD price, with regimes from its past 6-month return", loc="left", fontsize=11)
    mark_split(ax)
    style_time_axis(ax)
    for ax, (title, cols) in zip(axes[1:], groups):
        ex = rolling_excess(returns, list(cols)).loc[start:]
        shade(ax, lab.loc[start:])
        for (col, color) in cols.items():
            ax.plot(ex[col], color=color, lw=1.3, label=col)
        ax.axhline(0, color="black", lw=0.8)
        lo, hi = np.nanmin(ex.to_numpy()), np.nanmax(ex.to_numpy())
        ax.set_ylim(lo - 3, hi + 0.35 * (hi - lo))
        ax.set_ylabel("Past-year return minus\nbuy-and-hold (pct. points)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.legend(loc="upper left", fontsize=8.5, ncol=2, frameon=False)
        mark_split(ax)
        style_time_axis(ax)
    handles = [Patch(color=REGIME_COLORS["Uptrend"], label="Uptrend: past 6-month GLD return > +10%"),
               Patch(color=REGIME_COLORS["Downtrend"], label="Downtrend: past 6-month GLD return < -10%"),
               plt.Line2D([], [], color=GREY, ls="--", label="Start of test period (2017)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_heatmap(returns, lab, path):
    """Rolling 1-year excess return of the 45 layer A rules, sorted by slow then fast window."""
    from matplotlib.colors import ListedColormap, TwoSlopeNorm
    names = [f"{f}-{s}" for f, s in sorted(window_pairs(), key=lambda p: (p[1], p[0]))]
    ex = rolling_excess(returns, names).iloc[ROLL + 60:]
    monthly = ex.resample("ME").last()
    x = mdates.date2num(monthly.index)
    fig = plt.figure(figsize=(9, 9.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.05, 1, 0.035], hspace=0.08)
    ax0, ax, cax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    reg = lab.reindex(monthly.index, method="ffill")
    reg_num = reg.map({"Downtrend": 0, "Sideways": 1, "Uptrend": 2}).to_numpy(dtype=float)[None, :]
    ax0.pcolormesh(x, [0, 1], reg_num[:, :-1], shading="flat", vmin=0, vmax=2,
                   cmap=ListedColormap(["#e8a3a3", "#f2f2f2", "#9fc5e8"]))
    ax0.set_yticks([0.5])
    ax0.set_yticklabels(["Regime"], fontsize=8)
    ax0.set_xticks([])
    ax0.set_title("Layer A rules: past-year return minus buy-and-hold, month-end values", loc="left",
                  fontsize=11)
    lim = 30
    mesh = ax.pcolormesh(x, np.arange(len(names) + 1), monthly[names].to_numpy().T[:, :-1],
                         cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim), shading="flat")
    ax.set_yticks(np.arange(len(names)) + 0.5)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_ylabel("Rule (fast-slow window, trading days)")
    ax.axvline(mdates.date2num(pd.Timestamp(TEST[0])), color="black", lw=1, ls="--")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax0.set_xlim(ax.get_xlim())
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="both")
    cax.xaxis.set_label_position("bottom")
    cb.set_label("Percentage points. Blue: rule beat buy-and-hold over the past year. "
                 "Regime strip: blue up, red down (past 6-month GLD return beyond +/-10%). "
                 "Dashed line: start of test period.", fontsize=8.5, wrap=True)
    pos = cax.get_position()
    cax.set_position([pos.x0 + 0.15, pos.y0 - 0.035, pos.width - 0.3, pos.height])
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_wealth(returns, lab, cols, start, end, title, path):
    """Growth of $1 for selected strategies and buy-and-hold over one period."""
    r = returns.loc[start:end, list(cols) + ["Buy-and-hold"]]
    wealth = (1 + r).cumprod()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    shade(ax, lab.loc[start:end])
    ax.plot(wealth["Buy-and-hold"], color="black", lw=1.6, label="Buy-and-hold GLD")
    for col, color in cols.items():
        ax.plot(wealth[col], color=color, lw=1.2, label=col)
    ax.set_ylabel(r"Value of \$1 invested (US\$)")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    style_time_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    close = load_gld_close()
    signals, positions, returns, layer, ls_returns = build(close)

    train = period_metrics(returns, positions, layer, *TRAIN)
    test = period_metrics(returns, positions, layer, *TEST)
    best_a = train[train.layer == "A"].sharpe.idxmax()
    best_b = train[train.layer == "B"].sharpe.idxmax()
    train.to_csv(OUT_DIR / "metrics_train_2005_2016.csv", float_format="%.6g")
    test.to_csv(OUT_DIR / "metrics_test_2017_2026.csv", float_format="%.6g")
    ls = pd.concat({"train": metrics(ls_returns.loc[TRAIN[0]:TRAIN[1]]),
                    "test": metrics(ls_returns.loc[TEST[0]:TEST[1]])}, axis=1)
    ls.to_csv(OUT_DIR / "metrics_long_short_layer_A.csv", float_format="%.6g")

    lab = regimes(close)
    a_cols = {"1-10": BLUE, "5-20": ORANGE, "1-50": GREEN, f"{best_a} (best A, train)": PURPLE}
    returns = returns.rename(columns={best_a: f"{best_a} (best A, train)",
                                      best_b: f"{best_b} (best B, train)"})
    bc_cols = {"1-10 band 1%": BLUE, f"{best_b} (best B, train)": PURPLE,
               "C vote": ORANGE, "C fraction": GREEN}
    plot_rolling_lines(close, returns, lab,
                       [("Layer A: plain rules", a_cols), ("Layers B and C: filtered rules and ensembles", bc_cols)],
                       OUT_DIR / "rolling_excess_lines.png")
    plot_heatmap(returns.rename(columns={f"{best_a} (best A, train)": best_a}), lab,
                 OUT_DIR / "rolling_excess_heatmap_layer_A.png")
    sel = {"1-10": BLUE, f"{best_b} (best B, train)": PURPLE, "C vote": ORANGE, "C fraction": GREEN}
    plot_wealth(returns, lab, sel, *TEST, r"Test period 2017 to Oct 2026: growth of \$1, after 0.05% costs",
                OUT_DIR / "wealth_test.png")

    show = ["Buy-and-hold", "1-10", "5-20", "1-50", best_a, "1-10 band 1%", best_b, "C vote", "C fraction"]
    cols = ["mean_annual", "std_annual", "sharpe", "cumulative", "max_drawdown", "trades_per_year",
            "share_invested"]
    summary = pd.concat({"train": train.loc[show, cols], "test": test.loc[show, cols]})
    summary.to_csv(OUT_DIR / "summary_selected.csv", float_format="%.4f")
    print(summary.round(3).to_string())
    print("best A:", best_a, " best B:", best_b)
    print("rules beating BH Sharpe in test:", (test.sharpe > test.loc["Buy-and-hold", "sharpe"]).sum(),
          "of", len(test) - 1)
    print("regime shares:", lab.value_counts(normalize=True).round(2).to_dict())


if __name__ == "__main__":
    main()
