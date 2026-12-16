"""Download FRED/ALFRED vintage data for the GLD macro research project.

Run from the repository root:
    uv run --env-file .env python src/gleams/data/sources/download_macro_data.py
"""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from gleams.paths import REPO_ROOT as ROOT  # repo root, wherever the script lives
RAW = ROOT / "data" / "raw"
GLD_FILE = RAW / "GLD_daily_2015_2026.csv"
OUTPUT = RAW / "fred"
ENDPOINT = "https://api.stlouisfed.org/fred/series/observations"
OBS_START = "2014-01-01"
VINTAGE_START = "2013-12-01"

SERIES = {
    "DFII10": "real_yield",
    "DGS10": "nominal_yield",
    "T10YIE": "breakeven_inflation",
    # UUP is used as the USD proxy in the initial experiments.
    # DTWEXBGS has limited historical vintage coverage.
    "VIXCLS": "vix",
    "DTB3": "tbill_3m",
}


def vintage_windows(end: str):
    """Use bounded, non-overlapping vintage windows to limit API requests."""
    start = pd.Timestamp(VINTAGE_START)
    stop = pd.Timestamp(end)
    while start <= stop:
        window_end = min(pd.Timestamp(year=start.year + 2, month=12, day=31), stop)
        yield start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")
        start = window_end + pd.Timedelta(days=1)


def fetch_window(series_id: str, api_key: str, end: str, lo: str, hi: str):
    """Retrieve observations with their archived real-time intervals."""
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "output_type": 1,
        "observation_start": OBS_START,
        "observation_end": end,
        "realtime_start": lo,
        "realtime_end": hi,
        "limit": 100000,
        "offset": 0,
    }
    rows = []
    while True:
        try:
            with urlopen(f"{ENDPOINT}?{urlencode(params)}", timeout=60) as response:
                payload = json.load(response)

        except HTTPError as exc:
            try:
                error_body = json.loads(exc.read().decode("utf-8"))
                message = str(error_body.get("error_message", "Unknown error"))
                message = message.replace(api_key, "[REDACTED]")
            except (ValueError, UnicodeError):
                message = "Unable to parse FRED error response"

            raise RuntimeError(
                f"{series_id}: FRED HTTP {exc.code} "
                f"({lo} to {hi}): {message}"
            ) from None
        
        # except HTTPError as exc:
        #     # Avoid printing the request URL, which contains the API key.
        #     raise RuntimeError(f"{series_id}: FRED HTTP {exc.code} ({lo} to {hi})") from None
        except (URLError, TimeoutError):
            raise RuntimeError(f"{series_id}: network request failed") from None
        batch = payload["observations"]
        rows.extend(batch)
        params["offset"] += len(batch)
        if params["offset"] >= int(payload["count"]):
            break
        if not batch:
            raise RuntimeError(f"{series_id}: incomplete API pagination")
    return rows


# def first_available(raw: pd.DataFrame) -> pd.DataFrame:
#     """Keep the earliest archived nonmissing value for each observation date."""
#     df = raw.rename(columns={"date": "observation_date", "realtime_start": "vintage_date"})
#     df = df[["observation_date", "vintage_date", "value"]].copy()
#     df["observation_date"] = pd.to_datetime(df["observation_date"], errors="raise")
#     df["vintage_date"] = pd.to_datetime(df["vintage_date"], errors="raise")
#     df["value"] = pd.to_numeric(df["value"], errors="coerce")
#     df = df.dropna(subset=["value"])
#     df = df.sort_values(["observation_date", "vintage_date"])
#     df = df.drop_duplicates("observation_date", keep="first").reset_index(drop=True)
#     if df.empty:
#         raise ValueError("No numeric observations returned")
#     df["release_lag_days"] = (df["vintage_date"] - df["observation_date"]).dt.days
#     if (df["release_lag_days"] < 0).any():
#         raise ValueError("Vintage date precedes observation date; inspect the source")
#     return df

def first_available(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep the earliest chronologically valid archived value."""

    df = raw.rename(columns={
        "date": "observation_date",
        "realtime_start": "vintage_date"
    })

    df = df[["observation_date", "vintage_date", "value"]].copy()

    # Convert dates and numeric values.
    df["observation_date"] = pd.to_datetime(
        df["observation_date"], errors="raise"
    )
    df["vintage_date"] = pd.to_datetime(
        df["vintage_date"], errors="raise"
    )
    df["value"] = pd.to_numeric(
        df["value"], errors="coerce"
    )

    # Remove missing observations.
    df = df.dropna(subset=["value"])

    # Calculate archival lag before selecting the earliest vintage.
    df["release_lag_days"] = (
        df["vintage_date"] - df["observation_date"]
    ).dt.days

    # Identify chronologically invalid vintage records.
    invalid = df["release_lag_days"] < 0

    if invalid.any():
        print(
            f"  Warning: {invalid.sum():,} vintage records "
            "precede their observation dates."
        )

        print(df.loc[invalid].head(5).to_string(index=False))

    # Exclude invalid vintages to prevent look-ahead bias.
    df = df.loc[~invalid].copy()

    # Select the earliest valid vintage for each observation.
    df = df.sort_values(
        ["observation_date", "vintage_date"]
    )

    df = df.drop_duplicates(
        "observation_date", keep="first"
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid numeric observations returned")

    return df


def main():
    api_key = os.getenv("FRED_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("FRED_API_KEY is missing. Run uv with --env-file .env.")

    market = pd.read_csv(GLD_FILE, usecols=["Date"], parse_dates=["Date"])
    end = market["Date"].max().strftime("%Y-%m-%d")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print(f"Observation range: {OBS_START} to {end}", flush=True)
    print(f"GLD trading dates: {market['Date'].nunique():,}", flush=True)
    summary = []

    for series_id, name in SERIES.items():
        print(f"Downloading {series_id} ({name}) ...", flush=True)
        rows = []
        for lo, hi in vintage_windows(end):
            rows.extend(fetch_window(series_id, api_key, end, lo, hi))
        if not rows:
            raise RuntimeError(f"{series_id}: no archived observations returned")

        raw = pd.DataFrame(rows)

        # Save raw observations before performing validation.
        raw.to_csv(
            OUTPUT / f"{series_id}_vintages.csv",
            index=False
        )

        first = first_available(raw)
        # raw = pd.DataFrame(rows)
        # first = first_available(raw)
        # raw.to_csv(OUTPUT / f"{series_id}_vintages.csv", index=False)
        first.to_csv(OUTPUT / f"{series_id}_first_available.csv", index=False)
        lag = first["release_lag_days"]
        summary.append({
            "series": series_id,
            "name": name,
            "observations": len(first),
            "first_observation": first["observation_date"].min().date(),
            "last_observation": first["observation_date"].max().date(),
            "median_lag_days": float(lag.median()),
            "p95_lag_days": float(lag.quantile(0.95)),
            "max_lag_days": int(lag.max()),
        })

    report = pd.DataFrame(summary)
    print("\nFRED DATA QUALITY SUMMARY")
    print(report.to_string(index=False))
    report.to_csv(OUTPUT / "fred_download_summary.csv", index=False)
    print("\nSaved to data/raw/fred/")


if __name__ == "__main__":
    main()
