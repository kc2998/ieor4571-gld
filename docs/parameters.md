# GLEAMS parameters

Every setting you can pass, with its default and what it changes. Settings are read in this
order, later winning:

1. defaults in the code (`src/gleams/config.py`, each module's `*_DEFAULTS`);
2. `gleams.yaml` at the repo root;
3. the arguments of the call (or the keys of an experiment file).

`gleams params <kind>` prints the defaults of one signal kind. `tests/test_benchmark.py`
fails if a parameter is added to the code without being listed here.

## 1. Evaluation settings

Used by `gl.run`, `gl.benchmark`, `gleams benchmark` and experiment files (`evaluate:`).

| Setting | Default | What it does |
|---|---|---|
| `window` | `"recent"` | Which stretch of history to fit and score. `"full"`: 2005 onward, where only price signals have data. `"recent"`: 2016 onward, where every input exists. |
| `protocols` | `"all"` | Which train/test schemes to run: `"single_split"`, `"walk_forward"`, `"leave_one_year_out"`, or a list. |
| `execution` | `"open"` | When a decision fills. `"open"`: decided at the close of day t, bought at the open of t+1, held to the open of t+2 (leaves room for news after the close). `"close"`: filled at the close of t (the original team engine). |
| `cost_bp` | `5` | One-way trading cost in basis points per unit change in weight. Going from cash to fully invested costs 5 bp. |
| `spa_reps` | `2000` | Bootstrap draws for the Hansen SPA test. 0 skips it (faster). |
| `cache` | `true` | Keep slow results (ARIMA forecasts, the top model) in `data/interim/cache/`. |

### Windows (`windows:` in `gleams.yaml`)

| Setting | full | recent | What it does |
|---|---|---|---|
| `start` | 2005-03-01 | 2016-01-01 | First day a strategy is fitted or scored. Indicators still warm up on earlier prices. |
| `split` | 2017-01-01 | 2022-01-01 | Single split: train before this date, test from it. |
| `first_walk_forward_year` | 2009 | 2019 | Walk forward: first test year (each test year trains on all earlier years). |
| `first_loyo_year` | 2009 | 2016 | Leave one year out: first test year. |
| `purge_years` | 1 | 1 | Leave one year out: years on each side of the test year left out of training. |
| `end` | none | none | Last day used (none = the latest price). |

## 2. Signals

Make one with `gl.signal(kind, **settings)` or a preset with `gl.signal("ma_vote")`. Every
signal gives a daily score in [-1, 1] and a standalone GLD weight in [0, 1].

### `trend` (Vanessa, moving averages)

| Setting | Default | What it does |
|---|---|---|
| `rule` | `"vote"` | `"fixed"`: one rule set by the settings below. `"best_plain"` / `"best_filtered"`: the plain (45) or filtered (720) rule with the best training Sharpe. `"vote"`: long when more than half of all 765 rules are long. `"fraction"`: weight = share of rules long. |
| `fast` | `1` | Fixed rule: fast moving average length in days (1 = the price itself). |
| `slow` | `10` | Fixed rule: slow moving average length in days. |
| `filter` | `"none"` | Fixed rule: `"band"` (fast must clear slow by a margin), `"delay"` (crossing must persist), `"hold"` (stay in a minimum time). |
| `filter_param` | `0.0` | Band: margin as a fraction (0.01 = 1%). Delay and hold: days. |

### `volatility_filter` (Vanessa, V1)

| Setting | Default | What it does |
|---|---|---|
| `estimator` | `"ewma"` | Volatility forecast: `"ewma"` (exponentially weighted) or `"garch"` (GARCH(1,1), refit each January). |
| `halflife` | `20` | EWMA half-life in days: smaller reacts faster. |
| `quantile` | `0.5` | Hold GLD when forecast vol is at or below this quantile of its training values (0.5 = the median). |

### `volatility_target` (Vanessa, V2)

| Setting | Default | What it does |
|---|---|---|
| `estimator` | `"ewma"` | As above. |
| `halflife` | `20` | As above. |
| `vol_target` | none | Annual volatility to aim for (0.15 = 15%). None: GLD's realized volatility on the training days. |
| `cap` | `1.0` | Largest weight; 1.0 means no leverage. Weight = min(cap, vol_target / forecast vol). |

### `news_events` (Vanessa, headline event rules)

| Setting | Default | What it does |
|---|---|---|
| `action` | `"buy"` | `"buy"`: in cash, long for H days after a headline factor fires. `"sell"`: long, in cash for H days after a firing. |
| `threshold_share` | `4/7` | Share of the training days with news used to set firing thresholds; the rest picks the best of 208 rules. |
| `min_events` | `10` | A rule must fire at least this many times in both parts of training to be eligible. |
| `min_news_days` | `250` | With fewer training days that have news, no rule is picked and the signal stays at its base position. |

### `macro_rules` (Siyuan)

| Setting | Default | What it does |
|---|---|---|
| `rule` | `"ma_macro"` | `"ma_50_200"`: long when the 50 day average is above the 200 day. `"yield_usd"`: half long for a falling real yield, half for a falling dollar. `"ma_macro"`: the two multiplied. `"regime_aware"`: in high VIX follow falling breakevens, in low VIX buy after a negative month. |
| `rebalance_every` | `5` | Sessions between rebalances (Siyuan's main version trades weekly). |

### `gbdt` (Siyuan, gradient boosting)

| Setting | Default | What it does |
|---|---|---|
| `features` | `"technical_macro"` | Inputs: `"technical_only"` (12 price features), `"macro_only"` (13), or both (25). |
| `horizon` | `5` | Sessions ahead the model predicts the direction of; with 5, the position also changes only every 5 sessions. |
| `threshold` | `0.5` | Long when the predicted probability of a rise is at least this. |
| `n_estimators` | `100` | Number of trees. |
| `learning_rate` | `0.03` | How much each tree adds; smaller is slower and smoother. |
| `max_depth` | `2` | Depth of each tree (2 = interactions of two features at most). |
| `min_samples_leaf` | `40` | Smallest group of days a tree may single out; larger resists overfitting. |
| `subsample` | `1.0` | Share of days each tree sees. |
| `random_state` | `42` | Seed, for repeatable results. |

### `arima` (Fei) and `arimax` (Yutong)

| Setting | Default | What it does |
|---|---|---|
| `order` | `"ARIMA(1,0,1)"` | Model: `"ARIMA(0,0,0)"`, `"ARIMA(1,0,0)"`, `"ARIMA(0,0,1)"`, `"ARIMA(1,0,1)"` or `"SARIMA weekly"`. |
| `refit_every` | `21` | Sessions between refits on all earlier data; between refits the model updates its state daily. |
| `threshold` | `0.0` | Long when the forecast return is above this (Fei picked 0 on validation data). |
| `target` | `"h2"` | Which forecast to act on: `"h1"` (close t to t+1), `"h2"` (close t+1 to t+2, Fei's choice), `"sum"`. |
| `cache` | `true` | Save forecasts in `data/interim/cache/` (they take minutes). |
| `predictors` | `("slv", "uup")` | ARIMAX only: lagged log returns of silver (`"slv"`), the dollar (`"uup"`) or both. |

### `xgboost_weighted` (Yutong)

| Setting | Default | What it does |
|---|---|---|
| `weights` | `"select"` | How much the model leans on each asset's features: `"select"` (pick among 8 configurations on held-back training days), a name such as `"Gold 60"`, or `(gld, slv, uup)` shares. |
| `threshold` | `"select"` | Long when P(rise) exceeds this; `"select"` picks from 0.45 to 0.55 with the weights. |
| `select_share` | `0.3` | Last share of training rows used for that selection. |
| `n_estimators` | `50` | Number of trees. |
| `max_depth` | `2` | Tree depth. |
| `learning_rate` | `0.03` | Step size per tree. |
| `subsample` | `0.8` | Share of days each tree sees. |
| `colsample_bytree` | `0.8` | Share of features each tree sees (drawn using the asset weights). |
| `random_state` | `42` | Seed. |

### `top_detection` (Kevin)

| Setting | Default | What it does |
|---|---|---|
| `use_model` | `true` | Use the walk-forward top model. False: the spread rule alone. |
| `q` | `0.90` | A top call fires when this week's top probability is at or above this percentile of its own past values. |
| `spread_threshold` | `0.12` | Also sell when the 21 week average is more than 12% above the 50 week average (an overstretched rally). |
| `sell_step` | `0.25` | Exposure cut in each sell week. |
| `accumulate` | `0.05` | Weekly add while the 21 week average is below the 50 week (buying weakness). |
| `drift` | `0.05` | Otherwise, weekly drift back toward full exposure. |
| `rebuy` | `true` | Return to full exposure after a new 4 week closing high (the top call failed). |
| `first_year` | `2011` | First year the top model scores. |
| `gap_weeks` | `13` | Labels must be known this many weeks before each yearly refit. |
| `cache` | `true` | Save the model's weekly probabilities. |

### `news_tone` (Kevin, FinBERT)

| Setting | Default | What it does |
|---|---|---|
| `window` | `5` | Sessions of headline tone to average. |
| `min_articles` | `1` | A session counts only with at least this many gold headlines. |
| `threshold` | `0.0` | Long when tone, in training standard deviations, is above this. |

### `buy_and_hold`

No settings: always 100% GLD.

## 3. Portfolios

`gl.portfolio(signals, **settings)` turns one or more signals into a weight. It runs
wherever a signal does.

| Setting | Default | What it does |
|---|---|---|
| `combine` | `"auto"` | How scores are combined: `"single"` (one signal), `"equal"` (average), `"inverse_vol"` (weight by 1 / volatility of each signal's returns), `"factor"` (ridge regression of next returns on the scores, non-negative weights), `"regime"` (factor model fitted separately in high and low volatility). `"auto"`: single for one signal, equal otherwise. |
| `sizing` | `"long_cash"` | Score to weight: `"long_cash"` (1 when the score is above `threshold`, else 0), `"linear"` ((score + 1) / 2), `"vol_target"` (long_cash times min(cap, target / forecast vol)). |
| `threshold` | `0.0` | Score above which the portfolio holds GLD (long_cash and vol_target). |
| `vol_target` | none | vol_target sizing: annual volatility to aim for. None: GLD's realized volatility on the training days. |
| `estimator` | `"ewma"` | vol_target sizing: `"ewma"` or `"garch"`. |
| `halflife` | `20` | EWMA half-life for vol_target sizing and the regime combiner. |
| `cap` | `1.0` | vol_target sizing: largest weight before risk limits. |
| `shrink` | `0.5` | factor and regime: ridge strength. 0 is plain least squares; larger pulls weights toward each other. |
| `stack_share` | `0.3` | factor and regime: last share of training days held back. Members are refit on the earlier days, and the combiner learns its weights from their scores on the held-back days (0 = no stacking; weights then reward members that overfit). |
| `execution` | `"open"` | Timing used when fitting the combiner and the drawdown limit. |
| `skip_missing` | `true` | Drop members whose data is missing (listed as `dropped` in fits.csv) instead of failing. |
| `max_weight` | `1.0` | Risk limit: largest weight. |
| `min_weight` | `0.0` | Risk limit: smallest weight (0 = no shorting). |
| `drawdown_limit` | none | Risk limit: when the portfolio's drawdown from its peak passes this (0.15 = 15%), hold `drawdown_weight` for `cooldown` sessions. |
| `drawdown_weight` | `0.0` | Weight held after the drawdown limit trips. |
| `cooldown` | `20` | Sessions the reduced weight is held. |

## 4. Functions

| Call | Arguments | Returns |
|---|---|---|
| `gl.load()` | | MarketData with prices and whatever optional inputs exist |
| `gl.check(data=None)` | | table of inputs, dates, manifest status and how to build each |
| `gl.signal(kind_or_preset, name=None, **settings)` | see section 2 | Signal |
| `gl.suite(names="all")` | a group (`"all"`, `"fast"`, `"price"`, `"macro"`, `"news"`, `"cross_asset"`) or a list | list of Signals |
| `gl.list_signals()` | | table of presets |
| `gl.portfolio(signals, name=None, **settings)` | see section 3 | Portfolio |
| `gl.run(obj, data=None, protocol="walk_forward", window=None, execution=None, cost_bp=None)` | one object, one protocol | Result |
| `gl.benchmark(objects, data=None, protocols=None, window=None, execution=None, cost_bp=None, spa_reps=None)` | | Result with `.table()`, `.summary`, `.yearly`, `.spa`, `.quality`, `.fits`, `.skipped`, `.save(folder)` |
| `gl.today(obj, data=None, window=None)` | | the weight and score after the latest close |
| `gl.tearsheet(result, strategy, protocol="walk_forward")` | | one-page figure |
| `gl.attribution(result, protocol)` | | alpha and beta to GLD per strategy |
| `gl.run_experiment(path)` | experiment file | Result, saved with a run record |
| `gl.fetch(source)`, `gl.build(step)` | see `gleams fetch --help`, `gleams build --help` | |

## 5. Experiment files (`experiments/*.yaml`)

| Key | What it holds |
|---|---|
| `name` | Folder name under `results/`. |
| `description` | Free text. |
| `evaluate` | Any setting from section 1. |
| `signals` | List of presets (`ma_vote`), groups (`{group: price}`) or signals with settings (`{kind: trend, rule: fixed, fast: 5, slow: 20, name: MA 5-20}`). |
| `portfolios` | List of `{name, signals, ...portfolio settings}`. |

## 6. Command line

| Command | Flags |
|---|---|
| `gleams check` | |
| `gleams list` | |
| `gleams params [kind]` | |
| `gleams run <experiment.yaml>` | |
| `gleams benchmark` | `--window full\|recent`, `--group <group>`, `--only <presets>`, `--protocols single_split walk_forward leave_one_year_out` (any subset), `--execution open\|close`, `--cost-bp <bp>`, `--out <folder>` |
| `gleams today <preset>` | |
| `gleams fetch <source>` | `gld`, `market_controls`, `macro`, `macro_market`, `all_the_news`, `news_2020_2026`, `reuters_archive`, `news_history` |
| `gleams build <step>` | `macro_panel`, `news_factors`, `finbert`, `manifest` |
