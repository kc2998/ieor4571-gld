# Data

This directory holds inputs only. Because the repository is public, the only data files
under version control are four small daily price files and the hand labeling samples of
the news quality control; every other file is distributed through the team drive. This
README and `manifest.csv` are also tracked.

`gleams check` reports which inputs are present, the dates they cover and which signals
each missing input blocks. `gleams build manifest` records the size and SHA-256 digest of
every file below in `manifest.csv`, so that a result can be traced to the exact inputs
that produced it.

## Raw inputs (`raw/`)

| File | Source | Produced by |
|---|---|---|
| `GLD_daily_2004_2026_yfinance.csv` | Yahoo Finance via yfinance, GLD daily OHLCV from 2004-11-18 (tracked) | `gleams fetch gld` |
| `GLD_daily_2015_2026.csv`, `SLV_…`, `UUP_…` | Yahoo Finance via yfinance, daily OHLCV from 2015 (tracked; the price adjustment setting is unverified) | Yutong Li |
| `market_controls.csv` | FRED public CSV files and yfinance: VIX, dollar index, S&P 500, TIPS, Treasury yields, breakeven inflation | `gleams fetch market_controls` |
| `fred/*_first_available.csv`, `*_vintages.csv` | FRED first release vintages from ALFRED (requires `FRED_API_KEY` in `.env`) | `gleams fetch macro` (Siyuan Yang) |
| `SPY_daily_<start>_<end>.csv` | Yahoo Finance via yfinance | `gleams fetch macro_market` (Siyuan Yang) |
| `news/all_the_news_2/` | All the News 2.0, Hugging Face (5 GB) | `gleams fetch all_the_news` |
| `news/collect_2020/` | Reuters, CNBC and Kitco listings and article pages, 2020 onward | `gleams fetch news_2020_2026` |
| `news/history/` | Reuters 2006 to 2015 through the Internet Archive Wayback Machine, and labeled headlines | `gleams fetch news_history` |
| `news/gold_headline_labels/` | Sinha and Khandait labeled gold headlines (licence permits analysis only, not redistribution) | manual download from Hugging Face |
| `news/discovery/`, `news/reuters_fill/` | Source discovery and Reuters body retrieval | `studies/news_corpus/*.qmd` |

## Processed inputs (`processed/`)

| File | Produced by | Read by |
|---|---|---|
| `atn_articles.parquet`, `atn_outlet_daily.parquet`, `atn_events_daily.parquet` | step QC7 of `studies/news_corpus/02_all_the_news_qc.qmd` | news signals, top detection |
| `news_2020_2026_articles.parquet`, `news_2020_2026_outlet_daily.parquet` | `studies/news_corpus/03_news_2020_2026.qmd` | news signals, top detection |
| `news_2006_2015_articles.parquet` | `gleams fetch news_history`, then its `build` step | news factors, history mode of the top model |
| `reuters_filled_bodies.parquet` | `studies/news_corpus/fill_reuters_bodies.qmd` | the 2020 to 2026 article build |
| `news_daily_features.parquet` | `gleams build news_factors` (Vanessa Zhong) | `news_events` |
| `macro_market_daily.parquet` | `gleams fetch macro_market` (Siyuan Yang) | `gleams build macro_panel` |
| `technical_macro_features.parquet` and `_manifest.json` | `gleams build macro_panel` (Siyuan Yang) | `macro_rules`, `gbdt` |
| `news_conditions_daily.parquet` | `studies/news_signals/news_conditions.qmd` | news condition studies |
| `finbert/*_scores.parquet`, `*_emb.npy` | `gleams build finbert` (Kevin Chen; requires torch) | `news_tone`, news head of the top model |
| `qc5_*`, `qc6_*` samples (tracked) | news quality control notebook | hand labeling |

## Coverage of the macro feature panel

`technical_macro_features.parquet` spans 2006-01-03 to the latest close, but its columns
enter at different dates. The GLD technical features are complete from the first row.
The macro columns depend on series whose history is shorter or was difficult to
reconstruct from first release vintages:

| Columns | First complete day | Constraint |
|---|---|---|
| GLD returns, moving average gaps, volatility, RSI, volume, SPY returns | 2006-01-03 | none |
| Real yield and breakeven inflation levels and changes | 2006-01-06 (60 day change: 2006-01-19) | FRED vintages |
| UUP returns (5 and 20 day) | 2007-03-29 | UUP began trading in February 2007 |
| VIX level and 60 day change | 2010-11-23 | VIX history in the panel begins in November 2010 |
| `high_vix` (VIX above its trailing 252 day median) | 2011-05-25 | 126 days of VIX history required |

The panel's own `features_ready` flag requires every column and is therefore true only from
2011-05-25. GLEAMS starts each macro signal on the first day its own inputs are complete
(parameter `feature_rows="own"`); `feature_rows="all"` reproduces the original restriction.
The two choices give materially different results on the full window. Walk forward from
2009, the real yield and dollar rule reaches a Sharpe ratio of 0.71 against 0.57 for buy
and hold; restricted to complete panel days (test years from 2013) it reaches 0.37 against
0.43. Its advantage comes from the 2009 to 2012 test years.

Two of these gaps could be narrowed. VIX is published daily from 1990 (FRED series
`VIXCLS`), so the November 2010 start reflects the construction of the panel rather than
the availability of the index. A broad trade weighted dollar index (FRED `DTWEXBGS`) covers
the period before UUP.

Values that overlap the earlier 2015 to 2026 version of the panel agree to floating point
precision, except `high_vix`, whose trailing median now draws on the longer VIX history.

## Intermediate files (`interim/`)

Caches (`interim/cache/`, holding ARIMA forecasts and top model scores) and other files
that can be rebuilt. The directory may be deleted at any time.
