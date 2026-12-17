# Unified benchmark

> Superseded by GLEAMS (`docs/gleams_plan.md`): the benchmark now runs with
> `gleams benchmark` or `gl.benchmark`, strategies are `gleams.signals`, and file paths below
> have been updated to the new layout. The protocols, checks and first results are unchanged.

First proposed on branch `eval/unified-benchmark`.

## Motivation

Each method on `main` was tested its own way, so the numbers cannot be compared:

| Method | Owner | Train / select | Test | Fill | Price file |
|---|---|---|---|---|---|
| Moving average | Vanessa | 2005-2016 | 2017-2026 | close | 2004-2026 yfinance |
| Volatility timing | Vanessa | 2005-2016 | 2017-2026 | close | 2004-2026 yfinance |
| News regimes, event rules | Vanessa | 2016-2019 / 2020-2022 | 2023-2026 | next open | 2004-2026 yfinance |
| Macro rules, GBDT | Siyuan | 2015-2019 / 2020-2021 | 2022-2026 | next open | 2015-2026 |

Each test is also a single cut, so one good or bad stretch of years decides the result.

## Changes from the original studies

The core of every method now lives in `src/gleams/signals/`, one module per method. The rule
and model code was moved, not rewritten. Each teammate's experiment script imports it
from there and still reproduces their write-up (checks below).

| Before | After |
|---|---|
| `src/gleams/signals/moving_average.py` | `src/gleams/signals/moving_average.py` |
| `studies/volatility_timing/estimators.py`, `rules.py` | `src/gleams/signals/volatility_timing.py` |
| `studies/volatility_timing/sensitivity.py` | `studies/volatility_timing/sensitivity.py` |
| rule grid in `studies/news_regimes/news_event_rules.py` | `src/gleams/signals/news_events.py` (script now in `studies/`) |
| topic patterns in `studies/news_regimes/news_regimes.py` | `src/gleams/features/news_topics.py` |
| `rule_signals` in `studies/macro_factors/run_macro_rule_backtest.py` | `src/gleams/signals/macro_rules.py` |
| executor and metrics in `studies/macro_factors/run_macro_rule_backtest.py` | `src/gleams/backtest/ledger.py` |
| settings and helpers in `studies/macro_factors/run_macro_gradient_boosting.py` | `src/gleams/signals/macro_gbdt.py` (script now in `studies/`) |
| bootstrap and SPA helpers in `studies/volatility_timing/significance.py` | `src/gleams/evaluate/significance.py` |

Removed: the five `data/probe_*.py` scripts (one off source checks, also removed on
`top-detection`) and `.gitkeep` files in folders that now have content.

New: `src/gleams/signals/base.py` (interface), `src/gleams/data/market.py` (one data
container), `src/gleams/evaluate/protocols.py`, `src/gleams/evaluate/benchmark.py`,
`gleams benchmark` (was `05_backtest/run_benchmark.py`), `tests/test_benchmark.py`.

## Common interface

A strategy is two functions:

```python
fit(data, train) -> params          # learn from training days only
positions(data, params) -> Series   # GLD weight decided at each close, in [0, 1]
```

`train` is a True/False mask over trading days, so the same strategy works under any
protocol. What each method fits:

| Strategy | What `fit` learns |
|---|---|
| MA best plain / best filtered | the rule with the best training Sharpe (45 / 720 candidates) |
| MA 1-10, MA vote, MA fraction | nothing |
| V1 / V2, EWMA or GARCH | median forecast vol (V1 threshold), realized vol (V2 target) |
| Macro rules (4) | nothing; rebalanced every 5 sessions as in Siyuan's primary version |
| GBDT (3 feature groups x 1d, 5d) | the classifier, on training rows whose label window is all training days |
| News event buy / sell | thresholds on the first 4/7 of training days with news, the rule on eligible later training days with news; a three-session rolling purge ensures each two-session open-to-open selection return ends inside training, including across leave-one-year-out gaps |

To add a method (ARIMA, top detection, anything), write `strategies()` in a new module
and list it in `src/gleams/signals/__init__.py`.

## Protocols

Every strategy runs under all three, with the same costs and timing:

- **Single split**: fit before the cut, test after it.
- **Walk forward**: one fold per year; fit on all earlier years, test on that year. Never
  sees the future, so it is the closest to trading the rule for real.
- **Leave one year out**: fit on every year except the test year and its two neighbors
  (the purge stops indicators and labels from leaking across the boundary), test on that
  year. Uses future years to fit, so it asks whether a rule is good in general.

Two windows:

| Window | Days | Single split | Walk forward tests | Leave one out tests | Who has data |
|---|---|---|---|---|---|
| `full` | 2005-03 on | 2017 | 2009-2026 | 2009-2026 | price strategies |
| `recent` | 2016 on | 2022 | 2019-2026 | 2016-2026 | everyone |

Shared conventions:

- Prices: `data/raw/GLD_daily_2004_2026_yfinance.csv`.
- Timing: weight decided at the close of day t, filled at the open of t+1, held to the
  open of t+2 (`--execution close` switches to the team engine's close to close timing).
  Next open leaves room for headlines published after the close.
- Cost: 5 bp each way on every change in weight. Cash earns 0%.
- Every strategy is scored against buy and hold **on the same days**.
- Hansen SPA per protocol: the chance that the best strategy's edge over buy and hold
  is luck, after counting how many strategies were tried.

## Validation checks

- **Vanessa, moving average and volatility timing**: reran `studies/moving_average/moving_average.py`
  and `studies/volatility_timing/volatility_timing.py` on real data before and after the move. All 11
  output tables are identical.
- **Siyuan, macro rules and GBDT; Vanessa, event rules**: the FRED panel and the article
  files are not in the repo, so these were checked on synthetic inputs built from the real
  GLD prices. Siyuan's feature builder, rule backtest, GBDT validation and final test, and
  Vanessa's event rule script, were run before and after on identical inputs; outputs were
  compared file by file (results in the section below).
- `tests/test_benchmark.py`: the close timing equals the team engine, folds never overlap
  and walk forward never trains on later days, and no price strategy changes any earlier
  position when later prices are changed.
- The benchmark's single split with close timing lands near Vanessa's published table
  (V1 EWMA Sharpe 1.00 vs 0.99, V2 EWMA 0.87 vs 0.88; same best rules, 2-10 and
  2-5 band 0.5%). It is not exact: the test runs to the last day of data, and GARCH
  forecasts before 2017 are out of sample here (first fit ends 2008) so the GARCH
  threshold moves from 16.9% to 17.3%.

## Initial results, price based strategies

Out of sample, next open fills, buy and hold on the same days. CAGR in %.

**Recent window, walk forward (tests 2019 to 2026)**

| Strategy | CAGR | Sharpe | Max DD | Years beating B&H |
|---|---|---|---|---|
| Buy and hold | 14.5 | 0.87 | -30.5 | - |
| MA best plain | 13.2 | 0.93 | -25.8 | 3 of 8 |
| MA vote | 12.9 | 0.93 | -17.5 | 3 of 8 |
| V2 EWMA | 13.8 | 1.03 | -19.2 | 2 of 8 |
| V2 GARCH | 13.5 | 1.03 | -19.6 | 2 of 8 |
| V1 EWMA | 5.2 | 0.93 | -8.2 | 3 of 8 |

**Full window, walk forward (tests 2009 to 2026)**

| Strategy | CAGR | Sharpe | Max DD | Years beating B&H |
|---|---|---|---|---|
| Buy and hold | 8.4 | 0.57 | -45.3 | - |
| MA vote | 7.5 | 0.63 | -31.2 | 8 of 18 |
| V1 GARCH | 6.7 | 0.64 | -37.9 | 5 of 18 |
| V2 EWMA | 8.4 | 0.60 | -44.8 | 5 of 18 |
| MA best plain | 4.5 | 0.42 | -25.2 | 7 of 18 |

Hansen SPA p-values are 0.72 to 0.97 in every protocol and window: none of the price
strategies beats buy and hold by more than luck. Volatility targeting (V2) keeps buy and
hold's return with a smaller drawdown in the recent window, but that does not hold up
over 2009-2026.

## Outstanding work at the time of writing

1. **Siyuan**: build `data/processed/technical_macro_features.parquet` (needs the FRED
   key in `.env`), run `run_macro_final_test.py` to confirm the published table, then
   `gleams benchmark --window recent`.
2. **Vanessa**: put the three article files from the Drive in `data/raw/`, run
   `news_regimes.py` (writes `news_daily_features.parquet`) and `news_event_rules.py` to
   confirm the published numbers, then `gleams benchmark --window recent`.
3. **Vanessa**: the news regime switch is not in the benchmark yet. Its method menu runs
   its own walk forward with fixed years inside `forecast_methods`, which does not map
   onto the shared folds without a design choice. Options: a switch over the benchmark's
   own strategies, or leave it as a single split result.
4. **Fei**: the ARIMA work on `Fei-arima-gld` can go in as `src/gleams/signals/arima.py`.
5. **Everyone**: agree on the defaults above (next open fills, 5 bp, windows, purge of one
   year).
