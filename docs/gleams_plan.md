# GLEAMS: design and layout

GLEAMS is the research toolkit of the IEOR 4571 gold trading project. Its name takes one
letter from the method contributed by each team member:

| | Member | Method |
|---|---|---|
| **G** | Siyuan Yang | gradient boosting on macroeconomic factors |
| **L** | Jiayao Sun | literature review |
| **E** | Vanessa Zhong | EWMA volatility timing, moving average rules, news event rules |
| **A** | Fei Xue | ARIMA forecasting |
| **M** | Kevin Chen | media: news sentiment and top detection |
| **S** | Yutong Li | silver ARIMAX and weighted XGBoost |

The toolkit was assembled on the branch `refactor/gleams` in December 2026. Connection to
a broker and the figures of the written report are deferred.

## Organizing principle

Each top level directory answers a single question. Material that answers none of them is
moved to `archive/`, which is kept locally and excluded from version control; every
archived file remains available in the git history before the reorganization.

| Directory | Question answered |
|---|---|
| `src/gleams/` | How is a method run? (the package) |
| `data/` | What are the inputs, and where did each come from? |
| `studies/` | How did each member arrive at their method? (one directory per study) |
| `experiments/` | Which comparisons are run? (YAML specifications) |
| `report/` | What was found? (the written report and its figures) |
| `vignettes/` | How is the toolkit used? |
| `docs/` | Why is the toolkit built as it is? |
| `tests/` | Does it still work? |
| `results/` | Outputs of runs (not under version control) |

## Repository tree

```text
ieor4571-gld/
├── README.md  pyproject.toml  uv.lock  gleams.yaml  _quarto.yml
├── src/gleams/
│   ├── __init__.py        public functions: load, check, signal, suite, portfolio, run,
│   │                      benchmark, today, tearsheet, attribution, run_experiment
│   ├── config.py          defaults, overridden by gleams.yaml, overridden by call arguments
│   ├── data/              market.py (MarketData), check.py (inputs and manifest),
│   │                      build.py (fetch and build steps), sources/ (download scripts)
│   ├── features/          macro_panel (Siyuan), news_topics (Vanessa), news, finbert_score (Kevin)
│   ├── signals/           base.py (Signal), one module per method, registry in __init__.py
│   ├── portfolio/         sizing, and combine.py (equal, inverse_vol, factor, regime)
│   ├── risk/              weight limits and drawdown limit
│   ├── execution/         interface only (deferred)
│   ├── backtest/          engine.py (next open or same close fills), ledger.py (Siyuan's executor)
│   ├── evaluate/          protocols, benchmark, significance (SPA, bootstrap), attribution
│   ├── plot/              wealth, Sharpe against buy and hold, weights, tearsheet
│   ├── topmodel/          internals of the top detection model (Kevin)
│   ├── workflow.py        experiment files and run records
│   ├── cache.py           disk cache for slow signals
│   └── cli.py             the `gleams` command
├── data/                  README (provenance of every file), manifest.csv; raw/, interim/, processed/
├── studies/
│   ├── moving_average/    Vanessa      original backtest and significance tests
│   ├── volatility_timing/ Vanessa      backtest, significance, bootstrap figures, sensitivity
│   ├── news_regimes/      Vanessa      news regime switch and event rules
│   ├── macro_factors/     Siyuan       factor analysis, rule backtest, GBDT validation, final test
│   ├── arima/             Fei, Yutong  notebooks 01 to 07 and scripts
│   ├── news_corpus/       Kevin        source discovery, quality control, Reuters retrieval
│   ├── news_signals/      Kevin        news conditions, text models, factor model
│   └── top_detection/     Kevin        complete top detection run
├── experiments/           benchmark_recent, benchmark_full, ensembles_recent, trend_settings
├── report/                literature_review.md (Jiayao), sections/ (results by method), figures/
├── vignettes/             README (get started), essential_commands, three tutorials, gleams.css theme
├── docs/                  this document, parameters.md, SETUP.md, CONTRIBUTING.md, figure_plan.md,
│                          figures/ (README figures and their script), research notes 01 to 10
└── tests/
```

## Relocation of former files

| Former location | Current location |
|---|---|
| `00_docs/` | `docs/` |
| `01_data/raw`, `01_data/processed` | `data/raw`, `data/processed` |
| `01_data/*.py`, `scripts/*.py` (downloads) | `src/gleams/data/sources/`, run with `gleams fetch` |
| `01_data/*.qmd`, `02_eda/news/01-03` | `studies/news_corpus/` |
| `02_eda/news/04-06` | `studies/news_signals/` |
| `02_eda/market/macro_factor_eda.py` | `studies/macro_factors/` |
| `03_features/build_technical_macro_features.py` | `src/gleams/features/macro_panel.py` (`gleams build macro_panel`) |
| `03_features/finbert_score.py` | `src/gleams/features/finbert_score.py` (`gleams build finbert`) |
| `04_models/arima/elise1210/` | `studies/arima/` (outputs, the data copy and the .docx report are not tracked) |
| `04_models/top_detection/` | `studies/top_detection/` |
| `05_backtest/`, `06_evaluation/` (member scripts) | `studies/<method>/` |
| `05_backtest/run_benchmark.py` | `gleams benchmark` |
| `07_report/` | `report/` (results by method in `report/sections/`) |
| `src/gold/` | `src/gleams/` (`models` renamed `signals`, `validation` renamed `evaluate`) |
| `02_eda/market/analysis.py`, `03_features/01_gold_news_sentiment.qmd`, `01_data/download_gold_drivers.py`, `requirements-eda.txt` | `archive/` |
| `configs/`, `02_eda/technical/` (empty) | removed |

## Pipeline

```text
fetch (optional, API keys) → build → features → signals → portfolio → risk → evaluate
                                     MarketData   score     combine,          protocols
                                                            size
```

Three public frameworks informed the design:

- **QuantConnect LEAN** separates alpha generation, portfolio construction, risk
  management and execution. In GLEAMS, volatility targeting is accordingly a sizing rule
  that applies to any signal rather than a signal of its own.
- **Microsoft Qlib** defines runs in configuration files and records each run with its
  configuration, code version and data. GLEAMS follows both practices (`experiments/`,
  `run.json`) and, like Qlib, measures the predictive quality of a signal separately from
  its trading result.
- **vectorbt** uses a single vectorized engine for research and production, which avoids
  rewriting a strategy between the two.

## Signals

Every method is implemented as a `Signal` that produces a daily score in $[-1, 1]$ and a
standalone weight in $[0, 1]$. The methods are grouped by the question they test, and each group
is available as a suite (`gl.suite("direction_price")`, `"direction_outside"`, `"risk"`):

| Theme | Question | Presets |
|---|---|---|
| `direction_price` | Does the path of the GLD price say where it goes next? | moving averages, ARIMA, top detection, spread rule |
| `direction_outside` | Do rates, the dollar, silver or the news say where it goes next? | macro rules, boosted trees, ARIMAX, weighted XGBoost, news events, news tone |
| `risk` | If direction cannot be forecast, does holding less in turbulence help? | volatility filter and target, EWMA and GARCH |

By kind and owner:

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

Vanessa's news regime switch remains a study (`studies/news_regimes/news_regimes.py`). Its
method menu runs its own year by year test, and its integration with the shared protocols
awaits her design decision.

Macro signals start on the first day their own inputs are complete. The panel's columns
enter between January 2006 and May 2011 (see `data/README.md`); the parameter
`feature_rows` selects between this default and the original requirement that every
panel column be present.

## Portfolios and ensembles

`gl.portfolio(signals, combine=..., sizing=...)` combines member scores (`equal`,
`inverse_vol`, `factor`, `regime`), sizes the combined score (`long_cash`, `linear`,
`vol_target`) and then applies risk limits. The `factor` and `regime` combiners are
stacked: members are refit on the earlier part of each training period, and the combiner
is estimated from their scores on the later part. Without stacking, members that overfit
their own training data receive the largest weights; in an early test the XGBoost member
received between 50% and 75% of the weight.

Every ensemble is estimated inside each training fold and enters the SPA test as one
additional strategy.

## Evaluation

Three protocols (single split, walk forward, leave one year out) are applied on two
windows (full: from 2005; recent: from 2016), with common execution timing (next open),
transaction cost (5 basis points) and data. Each run reports summary statistics against
buy and hold on identical days, yearly returns, Hansen's SPA test, signal quality, the
fitted settings of every fold and the strategies skipped for lack of data. Details are in
`docs/10_unified_benchmark.md` and `docs/parameters.md`.

## Deferred work

- **Order execution.** `src/gleams/execution/` defines the interface, and `gl.today()`
  returns the target weight that an execution step would use.
- **Report figures.** Planned in `docs/figure_plan.md`.
- **Additional evaluation statistics.** Embargo at fold boundaries, rolling training
  windows, the deflated Sharpe ratio, the probability of backtest overfitting and cost
  sensitivity.

## Open items

- **Siyuan.** The macro panel now spans 2006 to 2026. VIX enters only in November 2010
  although the index is published from 1990, and UUP data begin in 2007; extending these
  two series would let every macro signal use the full window.
- **Vanessa.** Integration of the news regime switch with the shared folds.
- **Fei.** Agreement to exclude the study outputs, the data copy and the .docx report from
  version control.
- **Yutong.** The weighted XGBoost notebook called `load_data` without defining it; a
  definition that reads `data/raw/` has been added and awaits review.
