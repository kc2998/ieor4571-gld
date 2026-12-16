"""Download SPY and build a conservative first-release daily research panel.

Run from the repository root:
    uv run python src/gleams/data/sources/build_macro_market_data.py

The row date is the signal date (after GLD closes). FRED observations are
eligible only when vintage_date < signal date. Market closes on the signal
date may be used for next-session execution. No future returns are built here.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from gleams.paths import REPO_ROOT as ROOT  # repo root, wherever the script lives
RAW = ROOT / "data" / "raw"
FRED = RAW / "fred"
PROCESSED = ROOT / "data" / "processed"
MARKET_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
SERIES = {
    "DFII10": "real_yield",
    "DGS10": "nominal_yield",
    "T10YIE": "breakeven_inflation",
    "VIXCLS": "vix",
    "DTB3": "tbill_3m",
}
MAX_AGE_DAYS = 7


def read_market(path: Path, ticker: str) -> pd.DataFrame:
    """Validate market data; do not forward-fill prices or volume."""
    df = pd.read_csv(path)
    required = ["Date", *MARKET_COLUMNS]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{ticker}: missing columns {sorted(missing)}")
    cols = required + (["Adj Close"] if "Adj Close" in df else [])
    df = df[cols].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="raise").dt.normalize()
    if df["Date"].isna().any() or df["Date"].duplicated().any():
        raise ValueError(f"{ticker}: missing or duplicate dates")
    for col in cols[1:]:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if not np.isfinite(df[cols[1:]].to_numpy(dtype=float)).all():
        raise ValueError(f"{ticker}: missing or nonfinite market values")
    prices = [col for col in cols[1:] if col != "Volume"]
    if (df[prices] <= 0).any().any() or (df["Volume"] < 0).any():
        raise ValueError(f"{ticker}: invalid price or volume")
    if ((df["High"] < df[["Open", "Close", "Low"]].max(axis=1)) |
        (df["Low"] > df[["Open", "Close", "High"]].min(axis=1))).any():
        raise ValueError(f"{ticker}: inconsistent OHLC values")
    return df.sort_values("Date").rename(columns={
        c: f"{ticker.lower()}_{c.lower().replace(' ', '_')}" for c in cols[1:]
    }).reset_index(drop=True)


def get_spy(start: pd.Timestamp, end: pd.Timestamp) -> Path:
    """Cache SPY OHLCV and adjusted close without overwriting team files."""
    path = RAW / f"SPY_daily_{start:%Y%m%d}_{end:%Y%m%d}.csv"
    if path.exists():
        print(f"Using cached {path.name}")
        return path
    import yfinance as yf

    df = yf.download(
        "SPY", start=start.strftime("%Y-%m-%d"),
        end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=False, progress=False,
    )
    if df.empty:
        raise RuntimeError("SPY download returned no data")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    cols = ["Date", *MARKET_COLUMNS, "Adj Close"]
    if not set(cols).issubset(df.columns):
        raise ValueError(f"Unexpected SPY columns: {list(df.columns)}")
    df[cols].to_csv(path, index=False)
    return path


def align_fred(dates: pd.Series, path: Path, name: str) -> tuple[pd.DataFrame, dict]:
    """Use the newest observation among eligible first-release records.

    An old observation archived late must never replace a newer observation.
    Vintage dates have day precision, so same-day vintage records are excluded.
    Source dates remain visible when a value is masked for staleness.
    This is a frozen first-release approximation, not a full revised-vintage panel.
    """
    raw = pd.read_csv(path, parse_dates=["observation_date", "vintage_date"])
    raw = raw[["observation_date", "vintage_date", "value"]].copy()
    raw["value"] = pd.to_numeric(raw["value"], errors="raise")
    if raw.empty or raw.isna().any().any() or not np.isfinite(raw["value"]).all():
        raise ValueError(f"{name}: empty or invalid FRED input")
    if raw["observation_date"].duplicated().any():
        raise ValueError(f"{name}: duplicate first-release observations")
    lag = (raw["vintage_date"] - raw["observation_date"]).dt.days
    if (lag < 0).any():
        raise ValueError(f"{name}: negative vintage lag")
    # Save an audit of long-lag records, but do not alter their availability dates.
    delayed = raw.loc[lag > MAX_AGE_DAYS].assign(release_lag_days=lag[lag > MAX_AGE_DAYS])
    delayed.to_csv(PROCESSED / f"{name}_delayed_observations.csv", index=False)

    # Sort release events, then retain only events that advance the latest observed date.
    events = raw.sort_values(["vintage_date", "observation_date"])
    events = events.drop_duplicates("vintage_date", keep="last").copy()
    newest = events["observation_date"].cummax()
    events = events.loc[events["observation_date"].eq(newest)].copy()
    events = events.rename(columns={
        "value": name,
        "observation_date": f"{name}_observation_date",
        "vintage_date": f"{name}_vintage_date",
    })
    obs_col = f"{name}_observation_date"
    vintage_col = f"{name}_vintage_date"
    age_col = f"{name}_age_days"
    joined = pd.merge_asof(
        pd.DataFrame({"Date": dates}).sort_values("Date"),
        events.sort_values(vintage_col),
        left_on="Date", right_on=vintage_col,
        direction="backward", allow_exact_matches=False,
    )
    joined[age_col] = (joined["Date"] - joined[obs_col]).dt.days
    stale = joined[age_col] > MAX_AGE_DAYS
    joined.loc[stale, name] = np.nan
    valid = joined[vintage_col].notna()
    if not (joined.loc[valid, vintage_col] < joined.loc[valid, "Date"]).all():
        raise AssertionError(f"{name}: future or same-day vintage used")
    if not (joined.loc[valid, obs_col] <= joined.loc[valid, vintage_col]).all():
        raise AssertionError(f"{name}: observation after vintage")
    if not joined.loc[valid, obs_col].is_monotonic_increasing:
        raise AssertionError(f"{name}: observation dates moved backward")
    report = {
        "variable": name,
        "missing_rows": int(joined[name].isna().sum()),
        "coverage_pct": round(100 * joined[name].notna().mean(), 2),
        "stale_rows": int(stale.sum()),
        "max_used_age_days": joined.loc[joined[name].notna(), age_col].max(),
        "long_lag_source_records": len(delayed),
    }
    return joined, report


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel = read_market(RAW / "GLD_daily_2015_2026.csv", "GLD")
    start, end = panel["Date"].min(), panel["Date"].max()
    print(f"GLD calendar: {start:%Y-%m-%d} to {end:%Y-%m-%d} ({len(panel):,} rows)")
    for ticker, path in [
        ("UUP", RAW / "UUP_daily_2015_2026.csv"),
        ("SLV", RAW / "SLV_daily_2015_2026.csv"),
        ("SPY", get_spy(start, end)),
    ]:
        market = read_market(path, ticker)
        panel = panel.merge(market, on="Date", how="left", validate="one_to_one")
        missing = int(panel[f"{ticker.lower()}_close"].isna().sum())
        print(f"{ticker}: {len(market):,} source rows; {missing:,} missing GLD sessions")

    reports = []
    for series_id, name in SERIES.items():
        aligned, report = align_fred(
            panel["Date"], FRED / f"{series_id}_first_available.csv", name
        )
        panel = panel.merge(aligned, on="Date", how="left", validate="one_to_one")
        reports.append(report)
    if len(panel) != panel["Date"].nunique() or not panel["Date"].is_monotonic_increasing:
        raise AssertionError("Invalid output calendar")
    summary = pd.DataFrame(reports)
    summary.to_csv(PROCESSED / "macro_alignment_summary.csv", index=False)
    missing = pd.DataFrame({
        "column": panel.columns,
        "missing_rows": panel.isna().sum().to_numpy(),
        "coverage_pct": (100 * panel.notna().mean()).round(2).to_numpy(),
    })
    missing.to_csv(PROCESSED / "macro_market_missingness.csv", index=False)
    panel.to_parquet(PROCESSED / "macro_market_daily.parquet", index=False)
    panel.to_csv(PROCESSED / "macro_market_daily.csv", index=False)
    print("\nMACRO ALIGNMENT SUMMARY")
    print(summary.to_string(index=False))
    print(f"\nFinal dataset: {len(panel):,} rows x {len(panel.columns)} columns")
    print("Saved to data/processed/")


if __name__ == "__main__":
    main()
