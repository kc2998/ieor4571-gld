"""One container for everything the signals read: gl.load() returns a MarketData.

prices  GLD daily Open, High, Low, Close, Volume (data/raw/GLD_daily_2004_2026_yfinance.csv)
assets  SLV and UUP daily closes, 2015 onward (data/raw/{SLV,UUP}_daily_2015_2026.csv)
macro   Siyuan's technical and macro feature panel (data/processed/technical_macro_features.parquet)
news    Vanessa's five session headline factor shares (data/processed/news_daily_features.parquet)
tone    Kevin's daily FinBERT headline tone (data/processed/finbert/headlines_scores.parquet
        plus the article files)

Every input except prices is optional: when its file is missing it is None, and signals
that need it are skipped with a reason (gl.check shows which).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from gleams.data.gld import GLD_FILE
from gleams.features.news_topics import NEWS_FEATURES
from gleams.paths import PROCESSED, RAW

MACRO_FILE = PROCESSED / "technical_macro_features.parquet"
MACRO_MANIFEST = PROCESSED / "technical_macro_feature_manifest.json"
NEWS_FILE = PROCESSED / "news_daily_features.parquet"
TONE_FILE = PROCESSED / "finbert" / "headlines_scores.parquet"
ASSET_FILES = {"SLV": RAW / "SLV_daily_2015_2026.csv", "UUP": RAW / "UUP_daily_2015_2026.csv"}
NEWS_START = "2016-01-01"

# What each optional input is, where it comes from, and how to build it (used by gl.check)
INPUTS = {
    "prices": dict(file=GLD_FILE, source="yfinance GLD daily, tracked in git",
                   build="gleams fetch gld (download_gld_daily.py)"),
    "assets": dict(file=ASSET_FILES["SLV"], source="yfinance SLV and UUP daily, tracked in git",
                   build="tracked; Yutong's 2015-2026 download"),
    "macro": dict(file=MACRO_FILE, source="FRED first-release vintages + SPY, UUP (Siyuan)",
                  build="gleams fetch macro (needs FRED_API_KEY), then gleams build macro_panel"),
    "news": dict(file=NEWS_FILE, source="three article files -> topic shares (Vanessa)",
                 build="gleams build news_factors"),
    "tone": dict(file=TONE_FILE, source="FinBERT scores of gold headlines (Kevin)",
                 build="gleams build finbert (needs torch)"),
}


@dataclass
class MarketData:
    prices: pd.DataFrame
    assets: pd.DataFrame | None = None
    macro: pd.DataFrame | None = None
    news: pd.DataFrame | None = None
    tone: pd.DataFrame | None = None
    cache: dict = field(default_factory=dict, repr=False)

    @property
    def close(self) -> pd.Series:
        """Close rounded to cents, as gleams.data.gld.load_gld_close returns it."""
        return self.prices["Close"]

    @property
    def open(self) -> pd.Series:
        return self.prices["Open"]

    def has(self, needs: tuple[str, ...]) -> bool:
        return all(getattr(self, n) is not None for n in needs)

    def missing(self, needs: tuple[str, ...]) -> list[str]:
        return [n for n in needs if getattr(self, n) is None]

    def macro_ready(self, columns=None) -> pd.Series:
        """Days on which the given macro panel columns are all finite. Without columns,
        Siyuan's own flag: every feature of the panel is present (features_ready)."""
        m = self.macro
        if columns is None:
            return m["features_ready"]
        return pd.Series(np.isfinite(m[list(columns)].astype(float)).all(axis=1), index=m.index)

    def available_from(self, needs: tuple[str, ...], macro_columns=None) -> pd.Timestamp:
        """First date on which every input a signal needs exists. For macro signals,
        macro_columns narrows the check to the panel columns the signal reads."""
        start = self.close.index[0]
        if "macro" in needs and self.macro is not None:
            start = max(start, self.macro.index[self.macro_ready(macro_columns)].min())
        if "news" in needs and self.news is not None:
            start = max(start, self.news.dropna(subset=NEWS_FEATURES, how="all").index.min())
        if "assets" in needs and self.assets is not None:
            start = max(start, self.assets.dropna().index.min())
        if "tone" in needs and self.tone is not None:
            start = max(start, self.tone["tone"].first_valid_index())
        return start

    def start_of(self, obj) -> pd.Timestamp:
        """First date on which a signal or portfolio has its inputs."""
        cols = getattr(obj, "extra", {}).get("macro_columns") if hasattr(obj, "extra") else None
        return self.available_from(obj.needs, cols)

    def __repr__(self) -> str:
        parts = [f"prices {self.close.index[0].date()} to {self.close.index[-1].date()}"]
        for n in ("assets", "macro", "news", "tone"):
            parts.append(f"{n} {'yes' if getattr(self, n) is not None else 'missing'}")
        return "MarketData(" + ", ".join(parts) + ")"


def load_prices(path: Path = GLD_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="Date", parse_dates=True).sort_index()
    out = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    out["Close"] = out["Close"].round(2)
    return out


def load_assets(index: pd.DatetimeIndex) -> pd.DataFrame | None:
    if not all(p.is_file() for p in ASSET_FILES.values()):
        return None
    cols = {}
    for name, path in ASSET_FILES.items():
        df = pd.read_csv(path, index_col="Date", parse_dates=True).sort_index()
        cols[name] = df["Close"].astype(float)
    return pd.DataFrame(cols).reindex(index)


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
        d["features_ready"] = d["features_ready"].eq(True)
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


def load_tone(index: pd.DatetimeIndex, path: Path = TONE_FILE) -> pd.DataFrame | None:
    """Daily mean FinBERT tone (positive - negative) and count of gold headlines."""
    if not Path(path).is_file():
        return None
    try:
        from gleams.topmodel.news import load_gold_articles
        arts = load_gold_articles()
    except FileNotFoundError:
        return None
    s = pd.read_parquet(path, columns=["id", "sent"]).rename(columns={"id": "article_id"})
    a = arts[["article_id", "td"]].merge(s, on="article_id", how="inner")
    g = a.groupby("td")["sent"]
    out = pd.DataFrame({"tone": g.mean(), "n": g.size()})
    return out.reindex(index)


def load_market_data(prices_path: Path = GLD_FILE, macro_path: Path = MACRO_FILE,
                     news_path: Path = NEWS_FILE, tone_path: Path = TONE_FILE) -> MarketData:
    prices = load_prices(prices_path)
    return MarketData(prices=prices, assets=load_assets(prices.index),
                      macro=load_macro(macro_path, prices.index),
                      news=load_news(news_path, prices.index),
                      tone=load_tone(prices.index, tone_path))
