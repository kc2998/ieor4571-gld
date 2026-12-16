"""News features: shared loaders and helpers.

    from gleams.features.news import load_articles
    arts = load_articles()                 # 2016 to today, one row per story, atn_articles columns
    arts = load_articles(history=True)     # 2006 to today: adds src/gleams/data/sources/collect_news_history.py output
"""

from __future__ import annotations

import pandas as pd

from gleams.paths import PROCESSED

ATN_FILE = PROCESSED / "atn_articles.parquet"                # Jan 2016 to Apr 2020 (02_all_the_news_qc.qmd)
RECENT_FILE = PROCESSED / "news_2020_2026_articles.parquet"  # Apr 2020 to today (03_news_2020_2026.qmd)
HIST_FILE = PROCESSED / "news_2006_2015_articles.parquet"    # 2006 to 2015 (src/gleams/data/sources/collect_news_history.py)


def load_articles(columns: list[str] | None = None, history: bool = False) -> pd.DataFrame:
    """Stack the two article files into one table, 2016 to today (history=True: the 2006 to 2015 file in front).

    Adds `period` ("hist", "atn" or "2020+"). The 2020+ file starts the trading day after the All the
    News file ends; any overlap is dropped from the 2020+ side. Columns that exist only in the
    2020+ file (channel, trade_date_estimated, subsite) are empty for atn rows.
    """
    if columns is not None:                    # trade_date and publication are needed to stack and sort
        columns = list(dict.fromkeys([*columns, "trade_date", "publication"]))
    old = pd.read_parquet(ATN_FILE, columns=columns)
    new = pd.read_parquet(RECENT_FILE, columns=columns)
    old["period"], new["period"] = "atn", "2020+"
    old["trade_date"] = pd.to_datetime(old["trade_date"])
    new["trade_date"] = pd.to_datetime(new["trade_date"])
    new = new[new["trade_date"] > old["trade_date"].max()]
    parts = [old, new]
    if history and HIST_FILE.exists():                      # period "hist", only days before the All the News file
        hist = pd.read_parquet(HIST_FILE, columns=[c for c in columns if c != "period"] if columns is not None else None)
        hist["period"] = "hist"; hist["trade_date"] = pd.to_datetime(hist["trade_date"])
        parts.insert(0, hist[hist["trade_date"] < old["trade_date"].min()])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["trade_date", "publication"]).reset_index(drop=True)
