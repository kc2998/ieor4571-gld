"""Download and build steps, callable from Python or the command line.

    gleams fetch <source>    download raw data (most need network; some need API keys)
    gleams build <step>      turn raw data into the processed inputs the signals read

Every step is a teammate's original script, run unchanged. A step whose inputs are missing
stops with a message naming them; nothing else is affected.
"""

from __future__ import annotations

import runpy
import sys

from gleams.paths import REPO_ROOT

FETCH = {
    "gld": ("gleams.data.sources.download_gld_daily", "GLD daily prices 2004 on (yfinance)"),
    "market_controls": ("gleams.data.sources.download_market_controls",
                        "VIX, dollar, S&P, TIPS, Treasuries, breakevens (FRED public CSV, no key)"),
    "macro": ("gleams.data.sources.download_macro_data", "FRED first-release vintages (needs FRED_API_KEY)"),
    "macro_market": ("gleams.data.sources.build_macro_market_data", "SPY + FRED vintages -> macro_market_daily"),
    "all_the_news": ("gleams.data.sources.download_all_the_news_2", "All the News 2.0 (Hugging Face, 5 GB)"),
    "news_2020_2026": ("gleams.data.sources.collect_news_2020_2026", "Reuters, CNBC, Kitco 2020 on (hours)"),
    "reuters_archive": ("gleams.data.sources.collect_reuters_archive", "Reuters archive pages via the Wayback Machine"),
    "news_history": ("gleams.data.sources.collect_news_history", "Reuters 2006-2015 via the Wayback Machine (hours)"),
}

BUILD = {
    "macro_panel": "Siyuan's technical + macro features -> technical_macro_features.parquet",
    "news_factors": "Vanessa's topic shares -> news_daily_features.parquet",
    "finbert": "Kevin's FinBERT headline and body scores (needs torch)",
    "manifest": "hash every data file into data/manifest.csv",
}


def fetch(source: str, *args: str) -> None:
    if source not in FETCH:
        raise KeyError(f"unknown source {source!r}; options: {sorted(FETCH)}")
    _run_module(FETCH[source][0], args)


def build(step: str, *args: str) -> None:
    if step == "macro_panel":
        from gleams.features.macro_panel import run
        run()
    elif step == "news_factors":
        mod = runpy.run_path(str(REPO_ROOT / "studies" / "news_regimes" / "news_regimes.py"), run_name="gleams_build")
        missing = [f for f in mod["FILES"] if not mod["article_path"](f)]
        if missing:
            raise SystemExit("news_factors needs the article files: " + ", ".join(missing))
        for path in (mod["OUT"], mod["DERIVED"], mod["FIG"]):
            path.mkdir(parents=True, exist_ok=True)
        d, inv = mod["load_inventory"]()
        p, schedule = mod["calendar_prices"]()
        d, kept = mod["articles_daily"](d, schedule)
        mod["eda"](d, kept, p)
        print("wrote data/processed/news_daily_features.parquet")
    elif step == "finbert":
        _run_module("gleams.features.finbert_score", args)
    elif step == "manifest":
        from gleams.data.check import write_manifest
        m = write_manifest()
        print(f"data/manifest.csv: {len(m)} files")
    else:
        raise KeyError(f"unknown build step {step!r}; options: {sorted(BUILD)}")


def _run_module(module: str, args) -> None:
    old = sys.argv
    sys.argv = [module, *args]
    try:
        runpy.run_module(module, run_name="__main__")
    finally:
        sys.argv = old
