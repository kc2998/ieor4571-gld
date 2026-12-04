"""Load GLD price data from 01_data/raw/."""

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "01_data" / "raw"
GLD_FILE = RAW_DIR / "GLD_daily_2004_2026_yfinance.csv"


def load_gld_close(path: Path = GLD_FILE) -> pd.Series:
    """Daily GLD closing price in US dollars per share, indexed by trading date."""
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    close = df["Close"].astype(float).round(2).sort_index()
    close.name = "GLD"
    return close
