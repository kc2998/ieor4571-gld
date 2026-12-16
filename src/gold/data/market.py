"""One container for everything the benchmark strategies read.

prices  GLD daily Open and Close from GLD_daily_2004_2026_yfinance.csv (the team file)
macro   Siyuan's technical and macro feature panel, if it has been built
        (01_data/processed/technical_macro_features.parquet, see 03_features/)
news    Vanessa's five session headline factor shares, if they have been built
        (01_data/processed/news_daily_features.parquet, see 05_backtest/news_regimes.py)

Optional inputs are None when their file is missing; strategies that need them are then
skipped by the benchmark rather than failing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from gold.data.gld import GLD_FILE
from gold.features.news_topics import NEWS_FEATURES
from gold.paths import PROCESSED

MACRO_FILE = PROCESSED / "technical_macro_features.parquet"
NEWS_FILE = PROCESSED / "news_daily_features.parquet"
NEWS_START = "2016-01-01"


@dataclass
class MarketData:
    prices: pd.DataFrame
    macro: pd.DataFrame | None = None
    news: pd.DataFrame | None = None
    cache: dict = field(default_factory=dict, repr=False)

    @property
    def close(self) -> pd.Series:
        """Close rounded to cents, as gold.data.gld.load_gld_close returns it."""
        return self.prices["Close"]

    @property
    def open(self) -> pd.Series:
        return self.prices["Open"]

    def has(self, needs: tuple[str, ...]) -> bool:
        return all(getattr(self, n) is not None for n in needs)

    def available_from(self, needs: tuple[str, ...]) -> pd.Timestamp:
        """First date on which every input a strategy needs exists."""
        start = self.close.index[0]
        if "macro" in needs and self.macro is not None:
            start = max(start, self.macro.index[self.macro["features_ready"]].min())
        if "news" in needs and self.news is not None:
            start = max(start, self.news.dropna(subset=NEWS_FEATURES, how="all").index.min())
        return start


def load_prices(path: Path = GLD_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="Date", parse_dates=True).sort_index()
    out = pd.DataFrame({"Open": df["Open"].astype(float), "Close": df["Close"].astype(float).round(2)})
    return out


def load_macro(path: Path = MACRO_FILE, index: pd.DatetimeIndex | None = None) -> pd.DataFrame | None:
    if not Path(path).is_file():
        return None
    d = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    d["Date"] = pd.to_datetime(d["Date"])
    d = d.set_index("Date").sort_index()
    for c in ["features_ready", "eligible_1d", "eligible_5d"]:
        if c in d and not pd.api.types.is_bool_dtype(d[c]):
            d[c] = d[c].astype(str).str.lower().map({"true": True, "false": False}).fillna(False)
    if index is not None:
        d = d.reindex(index)
        d["features_ready"] = d["features_ready"].fillna(False).astype(bool)
    return d


def load_news(path: Path = NEWS_FILE, index: pd.DatetimeIndex | None = None) -> pd.DataFrame | None:
    """Factor shares; sessions whose five session window starts before 2016 are blanked,
    as in Vanessa's news_event_rules.features()."""
    if not Path(path).is_file():
        return None
    f = pd.read_parquet(path)
    if index is not None:
        f = f.reindex(index)
    first = f.index[f.index >= pd.Timestamp(NEWS_START)][4]
    f.loc[f.index < first, NEWS_FEATURES] = np.nan
    if "news_available" in f:
        f["news_available"] = f["news_available"].fillna(False).astype(bool)
    return f


def load_market_data(prices_path: Path = GLD_FILE, macro_path: Path = MACRO_FILE,
                     news_path: Path = NEWS_FILE) -> MarketData:
    prices = load_prices(prices_path)
    return MarketData(prices=prices, macro=load_macro(macro_path, prices.index),
                      news=load_news(news_path, prices.index))
