# data

Inputs only. Nothing here is committed except the four price files and the QC samples
already tracked, this README and `manifest.csv`. The repo is public: never commit other data.

`gleams check` shows what is present and which signals each missing input blocks.
`gleams build manifest` records the size and SHA-256 of every file below in `manifest.csv`,
so a teammate can confirm they have exactly the inputs a result was made from.

## raw/

| File | Source | Made by |
|---|---|---|
| `GLD_daily_2004_2026_yfinance.csv` | yfinance, GLD daily OHLCV from 2004-11-18 (tracked) | `gleams fetch gld` |
| `GLD_daily_2015_2026.csv`, `SLV_…`, `UUP_…` | yfinance, daily OHLCV from 2015 (tracked; adjustment setting unverified) | Yutong (download code in `archive/market_analysis_early.py`) |
| `market_controls.csv` | FRED public CSV and yfinance: VIX, dollar, S&P, TIPS, Treasuries, breakevens | `gleams fetch market_controls` |
| `fred/*_first_available.csv`, `*_vintages.csv` | FRED first-release vintages (ALFRED; needs `FRED_API_KEY` in `.env`) | `gleams fetch macro` (Siyuan) |
| `SPY_daily_<start>_<end>.csv` | yfinance | `gleams fetch macro_market` (Siyuan) |
| `news/all_the_news_2/` | All the News 2.0, Hugging Face (5 GB) | `gleams fetch all_the_news` |
| `news/collect_2020/` | Reuters, CNBC, Kitco listings and pages, 2020 on | `gleams fetch news_2020_2026` |
| `news/history/` | Reuters 2006 to 2015 via the Wayback Machine, plus labeled headlines | `gleams fetch news_history` |
| `news/gold_headline_labels/` | Sinha and Khandait labeled gold headlines (licence: analysis only, no redistribution) | downloaded by hand from Hugging Face |
| `news/discovery/`, `news/reuters_fill/` | source discovery and Reuters body fill | `studies/news_corpus/*.qmd` |

## processed/

| File | Made by | Read by |
|---|---|---|
| `atn_articles.parquet`, `atn_outlet_daily.parquet`, `atn_events_daily.parquet` | step QC7 of `studies/news_corpus/02_all_the_news_qc.qmd` | news signals, top detection |
| `news_2020_2026_articles.parquet`, `news_2020_2026_outlet_daily.parquet` | `studies/news_corpus/03_news_2020_2026.qmd` | news signals, top detection |
| `news_2006_2015_articles.parquet` | `gleams fetch news_history` then its `build` step | news factors, history mode of the top model |
| `reuters_filled_bodies.parquet` | `studies/news_corpus/fill_reuters_bodies.qmd` | the 2020+ article build |
| `news_daily_features.parquet` | `gleams build news_factors` (Vanessa) | `news_events` |
| `macro_market_daily.parquet` | `gleams fetch macro_market` (Siyuan) | `gleams build macro_panel` |
| `technical_macro_features.parquet` + `_manifest.json` | `gleams build macro_panel` (Siyuan) | `macro_rules`, `gbdt` |
| `news_conditions_daily.parquet` | `studies/news_signals/news_conditions.qmd` | Kevin's news studies |
| `finbert/*_scores.parquet`, `*_emb.npy` | `gleams build finbert` (Kevin; needs torch) | `news_tone`, top detection news head |
| `qc5_*`, `qc6_*` samples (tracked) | QC notebook | hand labeling |

## interim/

Caches (`interim/cache/`, ARIMA forecasts and the top model) and other rebuildable files.
Safe to delete.
