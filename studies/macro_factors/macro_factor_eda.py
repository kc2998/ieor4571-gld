"""Explore GLD and available-at-signal macro data on the training period only.

Save as studies/macro_factors/macro_factor_eda.py and run from the repository root:
    uv run python studies/macro_factors/macro_factor_eda.py

No model fitting or test-period performance evaluation is performed.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gleams.paths import REPO_ROOT as ROOT  # repo root, wherever the script lives
INPUT = ROOT / "data" / "processed" / "macro_market_daily.parquet"
OUTPUT = ROOT / "results" / "macro_eda_train"
TRAIN_START = "2015-01-02"
TRAIN_END = "2019-12-31"
MACRO = ["real_yield", "nominal_yield", "breakeven_inflation", "vix", "tbill_3m"]
HORIZONS = (1, 5)


def load_training(path: Path) -> pd.DataFrame:
    panel = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
    panel["Date"] = pd.to_datetime(panel["Date"], errors="raise")
    if panel["Date"].isna().any() or panel["Date"].duplicated().any():
        raise ValueError("Missing or duplicate signal dates")
    panel = panel.sort_values("Date").set_index("Date")
    # Restrict before constructing features or forward labels.
    d = panel.loc[TRAIN_START:TRAIN_END].copy()
    if d.empty:
        raise ValueError("No observations in training period")
    required = ["gld_open", "gld_close", "uup_close", "slv_close", "spy_close", *MACRO]
    for name in MACRO:
        required += [f"{name}_observation_date", f"{name}_vintage_date", f"{name}_age_days"]
    if missing := set(required) - set(d.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    for name in MACRO:
        obs = pd.to_datetime(d[f"{name}_observation_date"], errors="raise")
        vintage = pd.to_datetime(d[f"{name}_vintage_date"], errors="raise")
        valid = d[name].notna()
        age = (d.index.to_series() - obs).dt.days
        recorded_age = d[f"{name}_age_days"]
        if not (obs[valid].le(vintage[valid]) & vintage[valid].lt(d.index.to_series()[valid])
                & age[valid].between(0, 7) & age[valid].eq(recorded_age[valid])).all():
            raise ValueError(f"{name}: point-in-time audit failed")
    return d


def build_research_data(d: pd.DataFrame):
    """Return exploratory features, executable forward labels and daily changes."""
    f = pd.DataFrame(index=d.index)
    daily = pd.DataFrame(index=d.index)
    # Use adjusted SPY close for historical return calculations if provided.
    prices = {"gld": "gld_close", "uup": "uup_close", "slv": "slv_close",
              "spy": "spy_adj_close" if "spy_adj_close" in d else "spy_close"}
    for ticker, col in prices.items():
        p = d[col]
        if (p.dropna() <= 0).any():
            raise ValueError(f"Invalid prices: {col}")
        daily[f"{ticker}_ret_1d"] = p.pct_change(fill_method=None)
        for k in (1, 5, 20, 60):
            f[f"{ticker}_ret_{k}d"] = p.pct_change(k, fill_method=None)
    for name in MACRO:
        f[f"{name}_level"] = d[name]
        daily[f"{name}_chg_1d"] = d[name].diff()
        for k in (1, 5, 20, 60):
            # Rates are in percentage points; VIX is in index points.
            f[f"{name}_chg_{k}d"] = d[name].diff(k)
    p = d["gld_close"]
    f["gld_ma_gap_20d"] = p / p.rolling(20).mean() - 1
    f["gld_ma_gap_60d"] = p / p.rolling(60).mean() - 1
    f["gld_ma_cross_50_200"] = p.rolling(50).mean() / p.rolling(200).mean() - 1
    f["gld_volatility_20d"] = daily["gld_ret_1d"].rolling(20).std() * np.sqrt(252)
    f["gld_drawdown_60d"] = p / p.rolling(60).max() - 1
    targets = pd.DataFrame(index=d.index)
    for h in HORIZONS:
        # Signal after close t, enter next open, exit h sessions after entry.
        targets[f"forward_{h}d"] = d["gld_open"].shift(-(h + 1)) / d["gld_open"].shift(-1) - 1
    return f.replace([np.inf, -np.inf], np.nan), targets, daily


def correlations(features, targets):
    rows = []
    for target_name in targets:
        for name in features:
            pair = pd.concat([features[name], targets[target_name]], axis=1).dropna()
            n = len(pair)
            pearson = spearman = np.nan
            if n >= 30 and pair.iloc[:, 0].nunique() > 1 and pair.iloc[:, 1].nunique() > 1:
                pearson = pair.iloc[:, 0].corr(pair.iloc[:, 1])
                spearman = pair.iloc[:, 0].rank().corr(pair.iloc[:, 1].rank())
            rows.append({"target": target_name, "feature": name, "n": n,
                         "pearson_ic": pearson, "spearman_ic": spearman})
    result = pd.DataFrame(rows)
    result["abs_spearman_ic"] = result["spearman_ic"].abs()
    return result.sort_values(["target", "abs_spearman_ic"], ascending=[True, False])


def save_plots(d, daily, f, targets, ic, out):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(d.index, d["gld_close"] / d["gld_close"].iloc[0], label="GLD")
    ax.plot(d.index, d["uup_close"] / d["uup_close"].iloc[0], label="UUP")
    ax.set(title="Normalized closing prices (training period)", ylabel="Start = 1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "normalized_prices.png", dpi=160)
    plt.close(fig)

    corr = daily.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Same signal-date changes: Pearson correlation")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / "daily_correlation.png", dpi=160)
    plt.close(fig)

    for h in HORIZONS:
        subset = ic.loc[ic["target"].eq(f"forward_{h}d")].dropna(subset=["spearman_ic"]).head(12)
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(subset["feature"].iloc[::-1], subset["spearman_ic"].iloc[::-1])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(title=f"Training-only top 12 exploratory rank ICs ({h}d)", xlabel="Spearman IC")
        fig.tight_layout()
        fig.savefig(out / f"rank_ic_{h}d.png", dpi=160)
        plt.close(fig)

    # Index the correlation by label completion date, not initial signal date.
    rolling = pd.DataFrame(index=d.index)
    for name in ("real_yield_chg_20d", "uup_ret_20d", "vix_level", "gld_ret_20d"):
        rolling[name] = f[name].rolling(252, min_periods=126).corr(targets["forward_1d"]).shift(2)
    rolling.to_csv(out / "rolling_ic_1d.csv", index_label="Date")
    fig, ax = plt.subplots(figsize=(11, 5))
    rolling.plot(ax=ax)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title="Rolling 252-session Pearson IC (1d forward return)", ylabel="IC", xlabel="Label completion date")
    fig.tight_layout()
    fig.savefig(out / "rolling_ic_1d.png", dpi=160)
    plt.close(fig)


def run(path=INPUT, out=OUTPUT):
    d = load_training(path)
    out.mkdir(parents=True, exist_ok=True)
    f, targets, daily = build_research_data(d)
    levels = d[["gld_close", "uup_close", "slv_close", "spy_close", *MACRO]]
    levels.describe().T.to_csv(out / "descriptive_statistics.csv")
    daily.describe().T.to_csv(out / "daily_change_statistics.csv")
    daily.corr().to_csv(out / "daily_correlation.csv")
    ic = correlations(f, targets)
    ic.to_csv(out / "predictive_ic.csv", index=False)
    # A causal regime threshold: trailing median of past available VIX levels.
    threshold = d["vix"].rolling(252, min_periods=126).median().shift(1)
    regime = pd.Series(index=d.index, dtype="object")
    valid = threshold.notna() & d["vix"].notna()
    regime.loc[valid] = np.where(d.loc[valid, "vix"] > threshold[valid], "high_vix", "low_vix")
    regime_results = []
    for name in ("low_vix", "high_vix"):
        mask = regime.eq(name)
        subset = correlations(f.loc[mask], targets.loc[mask])
        subset.insert(0, "regime", name)
        regime_results.append(subset)
    pd.concat(regime_results, ignore_index=True).to_csv(out / "regime_ic.csv", index=False)
    save_plots(d, daily, f, targets, ic, out)
    print(f"Training period: {d.index.min():%Y-%m-%d} to {d.index.max():%Y-%m-%d}; {len(d):,} sessions")
    print(f"Exploratory features: {f.shape[1]}")
    print("Point-in-time audit: passed")
    print("\nSAME SIGNAL-DATE CHANGE CORRELATION WITH GLD")
    print(daily.corr()["gld_ret_1d"].round(4).to_string())
    for h in HORIZONS:
        print(f"\nTOP 10 TRAINING RANK ICs: {h}-SESSION FORWARD RETURN")
        print(ic.loc[ic["target"].eq(f"forward_{h}d"),
                     ["feature", "n", "pearson_ic", "spearman_ic"]].head(10).round(4).to_string(index=False))
    print("\nVIX REGIME COUNTS (training only)")
    print(regime.value_counts(dropna=False).to_string())
    print(f"\nSaved results to {out}")


if __name__ == "__main__":
    run()
