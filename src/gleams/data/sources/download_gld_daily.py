"""Download daily GLD (Nov 2004 to today) for the top detection models.

Output: data/raw/GLD_daily_2004_2026_yfinance.csv (the team price file, gleams.data.gld.GLD_FILE), columns Date, Open, High, Low, Close, Volume.
Close is the raw close (GLD pays no dividends, so it matches the adjusted close).

Usage (repo root):
    uv run python src/gleams/data/sources/download_gld_daily.py
"""

from __future__ import annotations

import yfinance as yf


from gleams.data.gld import GLD_FILE as OUT  # the team price file


def main() -> None:
    d = yf.download("GLD", start="2004-11-18", auto_adjust=False, progress=False)
    if d.empty:
        raise SystemExit("yfinance returned no rows; check the network and try again")
    if hasattr(d.columns, "levels"):                     # newer yfinance returns (field, ticker) columns
        d.columns = d.columns.get_level_values(0)
    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
    d.index.name = "Date"; OUT.parent.mkdir(parents=True, exist_ok=True); d.to_csv(OUT)
    print(f"saved {len(d):,} rows {d.index[0].date()} to {d.index[-1].date()} -> {OUT}")


if __name__ == "__main__":
    main()
