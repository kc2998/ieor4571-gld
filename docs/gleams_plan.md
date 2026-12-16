# GLEAMS: plan and layout

GLEAMS is the team's GLD research toolkit. The name takes one letter from each member's
method:

| | Member | Method |
|---|---|---|
| **G** | Siyuan Yang | gradient boosting on macro factors |
| **L** | Jiayao Sun | literature review |
| **E** | Vanessa Zhong | EWMA volatility timing (also moving averages and news event rules) |
| **A** | Fei Xue | ARIMA |
| **M** | Kevin Chen | media: news sentiment and top detection |
| **S** | Yutong Li | silver ARIMAX and weighted XGBoost |

Status: built on branch `refactor/gleams` (December 2026). Trading through a broker and
the report figures are on hold.

## 1. Organizing principle

Each top-level folder answers one question; anything that answers none is in `archive/`
(kept locally, not in git; everything in it is also in the `pre-gleams` tag).

| Folder | Question |
|---|---|
| `src/gleams/` | How do I run it? (the package) |
| `data/` | What goes in, and where did it come from? |
| `studies/` | How did each person get to their method? (one folder per study) |
| `experiments/` | Which runs do we compare? (YAML files) |
| `report/` | What did we find? (the write-up and its figures) |
| `vignettes/` | How do I use the tool? |
| `docs/` | Why is it built this way? |
| `tests/` | Does it still work? |
| `results/` | Run outputs (not in git) |

## 2. Repo tree

```text
ieor4571-gld/
├── README.md  pyproject.toml  uv.lock  gleams.yaml  _quarto.yml
├── src/gleams/
│   ├── __init__.py        public functions: load, check, signal, suite, portfolio, run,
│   │                      benchmark, today, tearsheet, attribution, run_experiment
│   ├── config.py          defaults < gleams.yaml < call arguments
│   ├── data/              market.py (MarketData), check.py (inputs, manifest), build.py
│   │                      (fetch and build steps), sources/ (download scripts), loaders
│   ├── features/          macro_panel (Siyuan), news_topics (Vanessa), news, finbert_score (Kevin)
│   ├── signals/           base.py (Signal), one module per method, registry in __init__
│   ├── portfolio/         sizing and combine.py (equal, inverse_vol, factor, regime)
│   ├── risk/              weight limits, drawdown limit
│   ├── execution/         interface only (on hold)
│   ├── backtest/          engine.py (next open or close fills), ledger.py (Siyuan's executor)
│   ├── evaluate/          protocols, benchmark, significance (SPA, bootstrap), attribution
│   ├── plot/              wealth, Sharpe vs buy and hold, weights, tearsheet
│   ├── topmodel/          Kevin's top detection internals
│   ├── workflow.py        experiment files and run records
│   ├── cache.py           disk cache for slow signals
│   └── cli.py             the `gleams` command
├── data/                  README (every file's source), manifest.csv; raw/ interim/ processed/
├── studies/
│   ├── moving_average/    Vanessa    original backtest and significance tests
│   ├── volatility_timing/ Vanessa    backtest, significance, bootstrap plots, sensitivity
│   ├── news_regimes/      Vanessa    news regime switch and event rules
│   ├── macro_factors/     Siyuan     factor EDA, rule backtest, GBDT validation, final test
│   ├── arima/             Fei, Yutong  notebooks 01 to 07 and scripts
│   ├── news_corpus/       Kevin      source discovery, QC notebooks, Reuters fill
│   ├── news_signals/      Kevin      news conditions, text models, factor model
│   └── top_detection/     Kevin      full top detection run
├── experiments/           benchmark_recent, benchmark_full, ensembles_recent, trend_settings
├── report/                literature_review.md (Jiayao), sections/ (each method's results), figures/
├── vignettes/             01_getting_started, 02_signals_and_portfolios, 03_ensembles
├── docs/                  this plan, parameters.md, figure_plan.md, findings 01 to 10
└── tests/
```

## 3. Where everything moved

| Before | After |
|---|---|
| `00_docs/` | `docs/` |
| `01_data/raw`, `01_data/processed` | `data/raw`, `data/processed` |
| `01_data/*.py`, `scripts/*.py` (downloads) | `src/gleams/data/sources/`, run with `gleams fetch` |
| `01_data/*.qmd`, `02_eda/news/01-03` | `studies/news_corpus/` |
| `02_eda/news/04-06` | `studies/news_signals/` |
| `02_eda/market/macro_factor_eda.py` | `studies/macro_factors/` |
| `03_features/build_technical_macro_features.py` | `src/gleams/features/macro_panel.py` (`gleams build macro_panel`) |
| `03_features/finbert_score.py` | `src/gleams/features/finbert_score.py` (`gleams build finbert`) |
| `04_models/arima/elise1210/` | `studies/arima/` (outputs, data copy and .docx not committed) |
| `04_models/top_detection/` | `studies/top_detection/` |
| `05_backtest/`, `06_evaluation/` teammate scripts | `studies/<method>/` |
| `05_backtest/run_benchmark.py` | `gleams benchmark` |
| `07_report/` | `report/` (results write-ups in `report/sections/`) |
| `src/gold/` | `src/gleams/` (`models` became `signals`, `validation` became `evaluate`) |
| `02_eda/market/analysis.py`, `03_features/01_gold_news_sentiment.qmd`, `01_data/download_gold_drivers.py`, Fei's `requirements-eda.txt` | `archive/` |
| `configs/`, `02_eda/technical/` (empty) | removed |

## 4. Pipeline

```text
fetch (optional, keys) -> build -> features -> signals -> portfolio -> risk -> evaluate
                                    (MarketData)  (score)   (combine, size)     (protocols)
```

Ideas taken from public frameworks:

- **QuantConnect LEAN.** Signals and sizing are separate steps (alpha, portfolio construction,
  risk, execution). Vanessa's volatility targeting is therefore a sizing rule that can sit
  on any signal.
- **Microsoft Qlib.** Runs are defined in YAML (`experiments/`) and recorded with their
  config, git commit and data hashes. Signal quality (correlation with forward returns) is
  measured separately from trading results.
- **vectorbt.** One vectorized engine serves research and, later, any live use, so nothing
  gets rewritten.

## 5. Signals

Every method is a Signal with a daily score in [-1, 1] and a standalone weight in [0, 1]:

| Kind | Owner | Presets |
|---|---|---|
| `trend` | Vanessa | ma_1_10, ma_best_plain, ma_best_filtered, ma_vote, ma_fraction |
| `volatility_filter`, `volatility_target` | Vanessa | v1_ewma, v1_garch, v2_ewma, v2_garch |
| `news_events` | Vanessa | news_event_buy, news_event_sell |
| `macro_rules` | Siyuan | macro_ma_50_200, macro_yield_usd, macro_ma_macro, macro_regime_aware |
| `gbdt` | Siyuan | gbdt_{technical,macro,both}_{1d,5d} |
| `arima` | Fei | arima |
| `arimax`, `xgboost_weighted` | Yutong | arimax, arimax_silver, xgboost_weighted |
| `top_detection`, `news_tone` | Kevin | top_detection, spread_rule, news_tone |

Vanessa's news regime switch stays a study (`studies/news_regimes/news_regimes.py`): its
method menu runs its own year-by-year test, which needs her decision before it can follow
the shared protocols.

## 6. Portfolios and ensembles

`gl.portfolio(signals, combine=..., sizing=...)`: combine scores (`equal`, `inverse_vol`,
`factor`, `regime`), size the result (`long_cash`, `linear`, `vol_target`), then apply risk
limits. The `factor` and `regime` combiners are stacked: members are refit on the earlier
part of each training period and the combiner learns from their scores on the held-back
later part. Without that, a member that overfits its own training data gets the most weight;
in a first test, XGBoost took 50 to 75% of the weight unstacked.

Every ensemble is fitted inside each training fold and counted as one more strategy in the
SPA test.

## 7. Evaluation

Three protocols (single split, walk forward, leave one year out) on two windows (full: 2005
on; recent: 2016 on). Shared timing (next open), cost (5 bp) and data. Outputs: summary vs
buy and hold on the same days, yearly returns, Hansen SPA, signal quality, fitted settings
per fold, skipped strategies. See `docs/10_unified_benchmark.md` and `docs/parameters.md`.

## 8. On hold

- **Trading:** `src/gleams/execution/` defines the interface; `gl.today()` gives the target weight.
- **Report figures:** `docs/figure_plan.md`.

## 9. Open items

- **Siyuan:** upload `technical_macro_features.parquet` and its manifest to the shared Drive; his macro rules and GBDT signals are skipped until then.
- **Vanessa:** decide how the news regime switch fits the shared folds.
- **Fei:** agree to leaving outputs, the data copy and the .docx out of git.
- **Yutong:** her XGBoost notebook called `load_data` without defining it; a definition reading `data/raw/` was added. Please check it.
