"""Download daily market controls for the news condition study (studies/news_signals/news_conditions.qmd).

Run once on the Mac (needs network):
    uv run python src/gleams/data/sources/download_market_controls.py

Writes data/raw/market_controls.csv with one row per calendar date and columns:
    vix       CBOE VIX close (Yahoo ^VIX)
    dxy       US dollar index close (Yahoo DX-Y.NYB)
    spx       S&P 500 close (Yahoo ^GSPC)
    tips10    10 year TIPS real yield, percent (FRED DFII10)
    ust10     10 year Treasury yield, percent (FRED DGS10)
    ust2      2 year Treasury yield, percent (FRED DGS2)
    bei10     10 year breakeven inflation, percent (FRED T10YIE)
Missing values are left as NaN (holidays differ across sources); the notebook aligns to GLD days.
"""

import io

import pandas as pd
import requests
import yfinance as yf

from gleams.paths import RAW

START, OUT = "2015-01-01", RAW / "market_controls.csv"
YAHOO = {"vix": "^VIX", "dxy": "DX-Y.NYB", "spx": "^GSPC"}
FRED = {"tips10": "DFII10", "ust10": "DGS10", "ust2": "DGS2", "bei10": "T10YIE"}


def fred(series: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={START}"
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), na_values=".")
    df.columns = ["date", series]
    return df.set_index(pd.to_datetime(df["date"]))[series]


def main() -> None:
    cols = {}
    for name, tic in YAHOO.items():
        px = yf.download(tic, start=START, auto_adjust=False, progress=False)["Close"]
        cols[name] = px.squeeze("columns") if isinstance(px, pd.DataFrame) else px
        print(f"{name:7s} {tic:9s} {cols[name].notna().sum():5d} days, last {cols[name].dropna().index.max():%Y-%m-%d}")
    for name, sid in FRED.items():
        cols[name] = fred(sid)
        print(f"{name:7s} {sid:9s} {cols[name].notna().sum():5d} days, last {cols[name].dropna().index.max():%Y-%m-%d}")
    out = pd.DataFrame(cols).sort_index()
    out.index.name = "date"
    out.to_csv(OUT)
    print(f"saved {len(out):,} rows -> {OUT}")


if __name__ == "__main__":
    main()
