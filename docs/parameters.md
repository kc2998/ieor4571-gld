# GLEAMS parameter reference

This reference lists every setting accepted by GLEAMS, with its default value and its
effect. Settings are resolved in three layers, each overriding the one before:

1. defaults in the code (`src/gleams/config.py` and the `*_DEFAULTS` dictionary of each module);
2. `gleams.yaml` at the repository root;
3. the arguments of a call, or the keys of an experiment file.

`gleams params <kind>` prints the defaults of one signal kind. The test suite fails if a
parameter is added to the code without an entry in this reference.

## Evaluation settings

These settings apply to `gl.run`, `gl.benchmark`, `gleams benchmark` and the `evaluate:`
block of an experiment file.

| Setting | Default | Effect |
|---|---|---|
| `window` | `"recent"` | Period over which strategies are fitted and scored. `"full"`: from 2005, where only price based signals have complete data. `"recent"`: from 2016, where every input exists. |
| `protocols` | `"all"` | Train and test schemes to run: `"single_split"`, `"walk_forward"`, `"leave_one_year_out"`, or a list of these. |
| `execution` | `"open"` | Fill convention. `"open"`: a decision taken at the close of day $t$ is filled at the open of $t+1$ and held to the open of $t+2$, which leaves time to act on information released after the close. `"close"`: filled at the close of $t$, as in the original team engine. |
| `cost_bp` | `5` | One way transaction cost, in basis points per unit change in weight. A move from cash to full investment costs 5 basis points. |
| `spa_reps` | `2000` | Bootstrap replications for Hansen's SPA test; 0 omits the test. |
| `cache` | `true` | Stores slow results (ARIMA forecasts, top model scores) in `data/interim/cache/`. |

### Windows (`windows:` in `gleams.yaml`)

| Setting | full | recent | Effect |
|---|---|---|---|
| `start` | 2005-03-01 | 2016-01-01 | First day on which a strategy is fitted or scored. Indicators are computed from earlier prices where these exist. |
| `split` | 2017-01-01 | 2022-01-01 | Single split: training before this date, testing from it. |
| `first_walk_forward_year` | 2009 | 2019 | Walk forward: first test year. Each test year is trained on all earlier years of the window. |
| `first_loyo_year` | 2009 | 2016 | Leave one year out: first test year. |
| `purge_years` | 1 | 1 | Leave one year out: number of years on each side of the test year excluded from training. |
| `end` | none | none | Last day used; none denotes the latest available price. |

## Signals

A signal is created with `gl.signal(kind, **settings)`, or from a preset with
`gl.signal("ma_vote")`. Every signal produces a daily score in $[-1, 1]$ and a standalone
GLD weight in $[0, 1]$.

### `trend` (Vanessa Zhong, moving averages)

| Setting | Default | Effect |
|---|---|---|
| `rule` | `"vote"` | `"fixed"`: a single rule defined by the settings below. `"best_plain"`, `"best_filtered"`: the plain rule (of 45) or filtered rule (of 720) with the highest training Sharpe ratio. `"vote"`: long when more than half of all 765 rules are long. `"fraction"`: weight equal to the share of rules that are long. |
| `fast` | `1` | Fixed rule: length of the fast moving average in sessions; 1 denotes the price itself. |
| `slow` | `10` | Fixed rule: length of the slow moving average in sessions. |
| `filter` | `"none"` | Fixed rule: `"band"` (the fast average must exceed the slow average by a margin), `"delay"` (a crossing must persist), `"hold"` (a minimum holding period). |
| `filter_param` | `0.0` | Band: margin as a fraction (0.01 is 1%). Delay and hold: sessions. |

### `volatility_filter` (Vanessa Zhong, rule V1)

| Setting | Default | Effect |
|---|---|---|
| `estimator` | `"ewma"` | Volatility forecast: `"ewma"` (exponentially weighted moving average) or `"garch"` (GARCH(1,1), refitted each January). |
| `halflife` | `20` | EWMA half life in sessions; a shorter half life reacts faster. |
| `quantile` | `0.5` | GLD is held when the volatility forecast is at or below this quantile of its training values; 0.5 is the median. |

### `volatility_target` (Vanessa Zhong, rule V2)

| Setting | Default | Effect |
|---|---|---|
| `estimator` | `"ewma"` | As for `volatility_filter`. |
| `halflife` | `20` | As for `volatility_filter`. |
| `vol_target` | none | Annualized volatility target (0.15 is 15%). If none, the realized volatility of GLD over the training days. |
| `cap` | `1.0` | Maximum weight; 1.0 excludes leverage. The weight is $\min(\text{cap}, \sigma^{*}/\hat\sigma)$. |

### `news_events` (Vanessa Zhong, headline event rules)

| Setting | Default | Effect |
|---|---|---|
| `action` | `"buy"` | `"buy"`: in cash by default, long for $H$ sessions after a headline factor fires. `"sell"`: long by default, in cash for $H$ sessions after a firing. |
| `threshold_share` | `4/7` | Share of the training days with news used to set firing thresholds; the remainder selects the best of 208 candidate rules. |
| `min_events` | `10` | Minimum number of firings, in each part of the training data, for a rule to be eligible. Selection days must also have a complete open-to-open return within the fold's training mask; the final two training sessions are purged, including at gaps such as leave-one-year-out folds. |
| `min_news_days` | `250` | If fewer training days contain news, no rule is selected and the signal keeps its default position. |

### `macro_rules` (Siyuan Yang)

| Setting | Default | Effect |
|---|---|---|
| `rule` | `"ma_macro"` | `"ma_50_200"`: long when the 50 day average exceeds the 200 day average. `"yield_usd"`: half weight for a falling 20 day real yield, half for a falling 20 day dollar return. `"ma_macro"`: the product of the two. `"regime_aware"`: when VIX is high, long after a fall in breakeven inflation; when VIX is low, long after a negative 20 day GLD return. |
| `rebalance_every` | `5` | Sessions between rebalances; the original version trades weekly. |
| `feature_rows` | `"own"` | `"own"`: the rule starts on the first day its own inputs are complete. `"all"`: only days on which every column of the macro panel is complete (`features_ready`, from May 2011). See `data/README.md` for the coverage of each column. |

### `gbdt` (Siyuan Yang, gradient boosted classifiers)

| Setting | Default | Effect |
|---|---|---|
| `features` | `"technical_macro"` | Inputs: `"technical_only"` (12 price features), `"macro_only"` (13), or both (25). |
| `horizon` | `5` | Number of sessions over which the direction of GLD is predicted. With 5, the position also changes only every 5 sessions. |
| `threshold` | `0.5` | Long when the predicted probability of a rise is at least this value. |
| `feature_rows` | `"own"` | `"own"`: training and prediction on days where the chosen feature group is complete. `"all"`: only days on which every panel column is complete (`features_ready`). |
| `n_estimators` | `100` | Number of trees. |
| `learning_rate` | `0.03` | Contribution of each tree; smaller values give a slower, smoother fit. |
| `max_depth` | `2` | Depth of each tree; 2 allows interactions between at most two features. |
| `min_samples_leaf` | `40` | Minimum number of days in a leaf; larger values resist overfitting. |
| `subsample` | `1.0` | Share of days drawn for each tree. |
| `random_state` | `42` | Random seed. |

### `arima` (Fei Xue) and `arimax` (Yutong Li)

| Setting | Default | Effect |
|---|---|---|
| `order` | `"ARIMA(1,0,1)"` | Model: `"ARIMA(0,0,0)"`, `"ARIMA(1,0,0)"`, `"ARIMA(0,0,1)"`, `"ARIMA(1,0,1)"` or `"SARIMA weekly"`. |
| `refit_every` | `21` | Sessions between refits on all earlier data; between refits the model state is updated daily. |
| `threshold` | `0.0` | Long when the forecast return exceeds this value; 0 was selected on validation data. |
| `target` | `"h2"` | Forecast acted upon: `"h1"` (close $t$ to close $t+1$), `"h2"` (close $t+1$ to close $t+2$, the original choice) or `"sum"`. |
| `cache` | `true` | Stores forecasts in `data/interim/cache/`, since they take several minutes to compute. |
| `predictors` | `("slv", "uup")` | ARIMAX only: lagged log returns of silver (`"slv"`), the dollar fund (`"uup"`) or both. |

### `xgboost_weighted` (Yutong Li)

| Setting | Default | Effect |
|---|---|---|
| `weights` | `"select"` | Relative emphasis on each asset's features: `"select"` (chosen among 8 configurations on held back training days), a configuration name such as `"Gold 60"`, or explicit `(gld, slv, uup)` shares. |
| `threshold` | `"select"` | Long when the predicted probability of a rise exceeds this value; `"select"` chooses from 0.45 to 0.55 together with the weights. |
| `select_share` | `0.3` | Final share of training rows used for that selection. |
| `n_estimators` | `50` | Number of trees. |
| `max_depth` | `2` | Tree depth. |
| `learning_rate` | `0.03` | Step size of each tree. |
| `subsample` | `0.8` | Share of days drawn for each tree. |
| `colsample_bytree` | `0.8` | Share of features drawn for each tree, sampled according to the asset weights. |
| `random_state` | `42` | Random seed. |

### `top_detection` (Kevin Chen)

| Setting | Default | Effect |
|---|---|---|
| `use_model` | `true` | Uses the walk forward top model. If false, the spread rule alone. |
| `q` | `0.90` | A top call fires when the week's top probability is at or above this percentile of its own past values. |
| `spread_threshold` | `0.12` | A sell week also occurs when the 21 week average exceeds the 50 week average by more than 12%. |
| `sell_step` | `0.25` | Reduction in exposure in each sell week. |
| `accumulate` | `0.05` | Weekly increase in exposure while the 21 week average is below the 50 week average. |
| `drift` | `0.05` | Otherwise, weekly movement of exposure back toward full investment. |
| `rebuy` | `true` | Restores full exposure after a new 4 week closing high, which marks a failed top call. |
| `first_year` | `2011` | First year scored by the top model. |
| `gap_weeks` | `13` | Labels must be known this many weeks before each annual refit. |
| `cache` | `true` | Stores the weekly probabilities of the model. |

### `news_tone` (Kevin Chen, FinBERT)

| Setting | Default | Effect |
|---|---|---|
| `window` | `5` | Sessions of headline tone averaged. |
| `min_articles` | `1` | Minimum number of gold headlines for a session to count. |
| `threshold` | `0.0` | Long when tone, in training standard deviations, exceeds this value. |

### `buy_and_hold`

No settings; the weight is always 1.

## Portfolios

`gl.portfolio(signals, **settings)` converts one or more signals into a weight and can be
used wherever a signal can.

| Setting | Default | Effect |
|---|---|---|
| `combine` | `"auto"` | Combination of scores: `"single"` (one signal), `"equal"` (mean), `"inverse_vol"` (weights proportional to the inverse volatility of each member's standalone returns), `"factor"` (ridge regression of next period returns on the scores with non negative coefficients), `"regime"` (the factor model estimated separately for high and low volatility). `"auto"`: `"single"` for one signal, `"equal"` otherwise. |
| `sizing` | `"long_cash"` | Mapping from score to weight: `"long_cash"` (1 when the score exceeds `threshold`, otherwise 0), `"linear"` ($(s+1)/2$), `"vol_target"` (`long_cash` multiplied by $\min(\text{cap}, \sigma^{*}/\hat\sigma)$). |
| `threshold` | `0.0` | Score above which the portfolio holds GLD under `long_cash` and `vol_target` sizing. |
| `vol_target` | none | `vol_target` sizing: annualized volatility target. If none, the realized volatility of GLD over the training days. |
| `estimator` | `"ewma"` | `vol_target` sizing: `"ewma"` or `"garch"`. |
| `halflife` | `20` | EWMA half life for `vol_target` sizing and for the regime combiner. |
| `cap` | `1.0` | `vol_target` sizing: maximum weight before risk limits. |
| `shrink` | `0.5` | `factor` and `regime`: ridge penalty. 0 gives ordinary least squares; larger values pull the weights toward one another. |
| `stack_share` | `0.3` | `factor` and `regime`: final share of training days held back. Members are refitted on the earlier days, and the combiner is estimated from their scores on the held back days. With 0 there is no stacking, and the weights then favour members that overfit. |
| `execution` | `"open"` | Fill convention used when estimating the combiner and the drawdown limit. |
| `skip_missing` | `true` | Drops members whose inputs are missing, recording them as `dropped` in `fits.csv`, instead of failing. |
| `max_weight` | `1.0` | Risk limit: maximum weight. |
| `min_weight` | `0.0` | Risk limit: minimum weight; 0 excludes short positions. |
| `drawdown_limit` | none | Risk limit: when the drawdown from the running maximum exceeds this value (0.15 is 15%), the portfolio holds `drawdown_weight` for `cooldown` sessions. |
| `drawdown_weight` | `0.0` | Weight held after the drawdown limit is triggered. |
| `cooldown` | `20` | Number of sessions for which the reduced weight is held. |

## Volatility study inference

These settings belong to the separate [walk-forward study](../studies/volatility_timing/README.md#shared-walk-forward-significance-extension), not to `gl.benchmark` or `gleams.yaml`.

| Setting | Default | Effect |
|---|---|---|
| `reps` | `5000` | Paired bootstrap draws per rule and resampling scheme in `paired_inference`. |
| `seed` | `20261201` | One reproducible random stream, shared across schemes and rules in input column order. |
| Stationary mean blocks | `10, 20, 60` | Mean block lengths in sessions, fixed to the original study design. |
| Quarterly blocks | calendar quarters | Resample calendar quarters with replacement, retaining the shared bootstrap helper's truncation convention. |
| Intervals | 95% percentile | Marginal intervals for annual arithmetic return, Sharpe and drawdown differences. Fixed fits, no multiplicity adjustment. |
| `--output` | `results/volatility_timing/gleams/` | Output directory for `gleams_significance.py`. Native fold costs are retained; a separate stitched-cost diagnostic is saved. |

## Functions

| Call | Arguments | Returns |
|---|---|---|
| `gl.load()` | | `MarketData` holding prices and every optional input present |
| `gl.check(data=None)` | | table of inputs, coverage, manifest status and build commands; start dates of the macro signals |
| `gl.signal(kind_or_preset, name=None, **settings)` | see Signals | `Signal` |
| `gl.suite(names="all")` | a group (`"all"`, `"fast"`, `"price"`, `"macro"`, `"news"`, `"cross_asset"`), a theme (`"direction_price"`, `"direction_outside"`, `"risk"`) or a list | list of `Signal` |
| `gl.list_signals()` | | table of presets |
| `gl.portfolio(signals, name=None, **settings)` | see Portfolios | `Portfolio` |
| `gl.run(obj, data=None, protocol="walk_forward", window=None, execution=None, cost_bp=None)` | one object, one protocol | `Result` |
| `gl.benchmark(objects, data=None, protocols=None, window=None, execution=None, cost_bp=None, spa_reps=None)` | | `Result` with `.table()`, `.summary`, `.yearly`, `.spa`, `.quality`, `.fits`, `.skipped`, `.save(folder)` |
| `gl.today(obj, data=None, window=None)` | | weight and score after the latest close |
| `gl.tearsheet(result, strategy, protocol="walk_forward")` | | single page figure |
| `gl.attribution(result, protocol)` | | alpha and beta relative to GLD for each strategy |
| `gl.run_experiment(path)` | experiment file | `Result`, saved with a run record |
| `gl.fetch(source)`, `gl.build(step)` | see `gleams fetch --help`, `gleams build --help` | |
| `gleams.evaluate.volatility_inference.paired_inference(returns, reps=5000, seed=20261201)` | Complete, finite returns on identical increasing dates, benchmark column `Buy and hold` | Long interval table and bootstrap draws keyed by `(scheme, rule)` |
| `gleams.plot.volatility_intervals.volatility_intervals(table, path)` | Paired interval table and image destination | Saves the stationary-block-20 interval figure |

## Experiment files (`experiments/*.yaml`)

| Key | Content |
|---|---|
| `name` | Directory name under `results/`. |
| `description` | Free text. |
| `evaluate` | Any evaluation setting listed above. |
| `signals` | List of presets (`ma_vote`), groups (`{group: price}`) or signals with settings (`{kind: trend, rule: fixed, fast: 5, slow: 20, name: MA 5-20}`). |
| `portfolios` | List of `{name, signals, ...portfolio settings}`. |

## Command line

| Command | Options |
|---|---|
| `gleams check` | |
| `gleams list` | |
| `gleams params [kind]` | |
| `gleams run <experiment.yaml>` | |
| `gleams benchmark` | `--window full\|recent`, `--group <group or theme>`, `--only <presets>`, `--protocols single_split walk_forward leave_one_year_out` (any subset), `--execution open\|close`, `--cost-bp <bp>`, `--out <folder>` |
| `gleams today <preset>` | |
| `gleams fetch <source>` | `gld`, `market_controls`, `macro`, `macro_market`, `all_the_news`, `news_2020_2026`, `reuters_archive`, `news_history` |
| `gleams build <step>` | `macro_panel`, `news_factors`, `finbert`, `manifest` |
