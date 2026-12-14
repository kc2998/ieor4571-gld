"""Walk-forward back-test of the volatility-timing rules V1, V2 and V3 on GLD.

Two volatility estimators (EWMA half-life 20, GARCH(1,1) refit yearly on an
expanding window) feed three rules each, giving six strategies. All six, plus
the buy-and-hold GLD benchmark, are evaluated on the same train / test split
used in the moving-average family so the results slot alongside it.

Run from the repo root:
    uv run python 04_models/rule_based/volatility_timing/backtest.py

Outputs go to results/volatility_timing/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from gold.backtest.engine import DEFAULT_COST, metrics, strategy_returns
from gold.data.gld import REPO_ROOT, load_gld_close

_VOL_DIR = Path(__file__).resolve().parent.parent / "04_models" / "rule_based" / "volatility_timing"
sys.path.insert(0, str(_VOL_DIR))
from estimators import simple_returns  # noqa: E402
from rules import TEST, TRAIN, build_forecasts, build_positions  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "volatility_timing"

STRATEGY_COLORS = {
    "V1 EWMA": "#1f5fa8",
    "V2 EWMA": "#2e8b57",
    "V3 EWMA": "#7b4fa0",
    "V1 GARCH": "#d9822b",
    "V2 GARCH": "#c0392b",
    "V3 GARCH": "#6b4e16",
    "Buy-and-hold": "#000000",
}


def period_metrics(returns: pd.DataFrame, positions: pd.DataFrame,
                   start: str, end: str) -> pd.DataFrame:
    """Metrics for one period."""
    m = metrics(returns.loc[start:end], positions.loc[start:end])
    m.insert(0, "estimator", m.index.to_series().str.extract(r"V\d (\w+)", expand=False))
    m.loc["Buy-and-hold", "estimator"] = "BH"
    return m


def plot_equity(returns: pd.DataFrame, positions: pd.DataFrame, path: Path,
                rules: tuple[str, ...] = ("V1", "V2")):
    """One figure per rule in `rules`: equity curves vs buy-and-hold with position shading."""
    fig, axes = plt.subplots(len(rules), 1, figsize=(9, 3.4 * len(rules)), sharex=True)
    if len(rules) == 1:
        axes = [axes]
    r = returns.loc[TEST[0]:TEST[1]]
    pos = positions.loc[TEST[0]:TEST[1]]
    bh_wealth = (1 + r["Buy-and-hold"]).cumprod()

    for ax, rule in zip(axes, rules):
        ax.plot(bh_wealth, color="black", lw=1.5, label="Buy-and-hold")
        for est in ("EWMA", "GARCH"):
            col = f"{rule} {est}"
            if col not in r.columns:
                continue
            w = (1 + r[col]).cumprod()
            ax.plot(w, color=STRATEGY_COLORS[col], lw=1.2, label=col)
        rule_pos = pos[[c for c in pos.columns if c.startswith(rule)]].mean(axis=1)
        ax2 = ax.twinx()
        ax2.fill_between(rule_pos.index, 0, rule_pos.to_numpy(),
                         color="#cccccc", alpha=0.3, step="pre")
        ax2.set_ylim(0, 3.5)
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(["cash", "GLD"], fontsize=8)
        ax2.set_ylabel("Avg position", fontsize=8)
        for s in ("top",):
            ax2.spines[s].set_visible(False)
        ax.set_ylabel("Growth of $1")
        ax.set_title(f"{rule}: equity vs buy-and-hold, test window {TEST[0]} to {TEST[1]}",
                     loc="left", fontsize=11)
        ax.legend(loc="upper left", fontsize=8.5, frameon=False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_vol_forecasts(forecasts: pd.DataFrame, path: Path):
    """The two volatility forecasts side by side with the test-window boundary."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(forecasts["ewma"] * 100, color="#1f5fa8", lw=1.0, label="EWMA half-life 20")
    ax.plot(forecasts["garch"] * 100, color="#d9822b", lw=1.0, label="GARCH(1,1)")
    ax.axvline(pd.Timestamp(TEST[0]), color="#555555", lw=1, ls="--", label="Train/test split")
    ax.set_ylabel("Annualised volatility (%)")
    ax.set_title("GLD volatility forecasts", loc="left", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    close = load_gld_close()
    returns_full = simple_returns(close)

    forecasts = build_forecasts(returns_full, close)
    positions_strategies, params = build_positions(forecasts, returns_full)

    bh_signal = pd.Series(1.0, index=close.index, name="Buy-and-hold")
    signals = pd.concat([positions_strategies, bh_signal], axis=1)

    returns = strategy_returns(close, signals, cost=DEFAULT_COST)
    returns_free = strategy_returns(close, signals, cost=0.0)
    positions_held = signals.shift(1).fillna(0.0)

    train_metrics = period_metrics(returns, positions_held, *TRAIN)
    test_metrics = period_metrics(returns, positions_held, *TEST)
    test_metrics_free = period_metrics(returns_free, positions_held, *TEST)

    train_metrics.to_csv(OUT_DIR / "metrics_train_2005_2016.csv", float_format="%.6g")
    test_metrics.to_csv(OUT_DIR / "metrics_test_2017_2026.csv", float_format="%.6g")
    test_metrics_free.to_csv(OUT_DIR / "metrics_test_2017_2026_zerocost.csv", float_format="%.6g")

    forecasts.to_csv(OUT_DIR / "vol_forecasts.csv", float_format="%.6g")
    returns.loc[TEST[0]:TEST[1]].to_csv(OUT_DIR / "strategy_daily_returns_test.csv",
                                        float_format="%.8g")
    pd.Series(params).to_csv(OUT_DIR / "fit_parameters.csv", header=["value"],
                             float_format="%.6g")

    plot_equity(returns, positions_held, OUT_DIR / "wealth_test.png")
    plot_vol_forecasts(forecasts, OUT_DIR / "vol_forecasts.png")

    cols = ["estimator", "mean_annual", "std_annual", "sharpe", "cumulative",
            "max_drawdown", "trades_per_year", "share_invested"]
    summary = pd.concat({"train": train_metrics[cols], "test": test_metrics[cols]})
    summary.to_csv(OUT_DIR / "summary_selected.csv", float_format="%.4f")
    print(summary.round(3).to_string())
    print()
    print("Parameters:")
    for k, v in params.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
