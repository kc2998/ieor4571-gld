# Technical and Macroeconomic Signals for GLD: Strategy Development and Out-of-Sample Evaluation

*Individual contribution to the IEOR 4571 team project — draft for integration*

## 1. Objective

This study investigates whether macroeconomic and cross-market information provides incremental predictive and trading value beyond GLD technical indicators. It compares interpretable rule-based strategies with gradient-boosted classification models and evaluates both return and risk against a buy-and-hold GLD benchmark. The objective is not to assume that macroeconomic factors are useful, but to test their contribution empirically.

## 2. Data and feature engineering

The aligned daily dataset contains 2,983 GLD trading sessions from January 2, 2015 through November 11, 2026. The market data include GLD, UUP, SLV and SPY. Macroeconomic data are sourced from FRED/ALFRED: 10-year real Treasury yield (DFII10), nominal Treasury yield (DGS10), 10-year breakeven inflation (T10YIE), VIX (VIXCLS), and the three-month Treasury bill rate (DTB3). UUP serves as a tradable US dollar proxy; it is not identical to the broad trade-weighted dollar index. SLV and nominal yields were collected but excluded from the final model features. Cash earns zero in the base case.

The macroeconomic alignment uses the earliest chronologically valid archived numeric value for each observation. Only vintages strictly preceding the signal date are eligible; the latest available observation is selected, subject to a seven-calendar-day staleness limit. Late older observations do not replace newer observations. This is a conservative first-release approximation rather than a complete historical revision database. The aligned dataset achieved 100% coverage for each selected series.

The final feature library comprises 12 GLD technical features (lagged returns, moving-average gaps and crossover, realized volatility, rolling drawdown, RSI and relative volume) and 13 macro/cross-market features (real-yield levels and changes, breakeven inflation changes, UUP and SPY returns, VIX level and change, and a high-VIX regime indicator). The high-VIX indicator compares the available VIX with a trailing historical median. The final feature construction passed the point-in-time and training prefix-invariance checks.

## 3. Research and validation design

The development periods are 2015–2019 (training) and 2020–2021 (validation), with 2022–2026 reserved for final testing within this individual workflow. The 200-session moving average determines the common feature warm-up. Labels that cross split boundaries are excluded. Signals formed after close on day t are executed at the next session's open. A horizon-h target is the direction of the return from the open of t+1 to the open of t+1+h.

Exploratory analysis on training data found a same-signal-date correlation of -0.4425 between UUP and GLD daily returns and +0.7794 between SLV and GLD daily returns. These contemporaneous associations did not establish forecastability. The strongest exploratory five-session rank IC was -0.1346 for the 20-session change in breakeven inflation, compared with a maximum absolute one-session rank IC of 0.0552. The five-session rank IC of the 20-session GLD return was -0.1422 in low-VIX conditions and +0.0771 in high-VIX conditions. These findings motivated conditional rules and nonlinear modeling, but are in-sample associations subject to multiple testing and overlapping forward labels.

## 4. Trading strategies and backtesting

The rule-based experiments include a 50/200-session moving-average crossover; an equal-weight real-yield/USD signal that assigns 0%, 50%, or 100% GLD exposure according to whether 20-session changes in real yields and UUP returns are negative; a multiplicative combination of these two rules; and a regime-aware rule that uses negative 20-session GLD momentum in low-VIX periods and negative 20-session breakeven inflation changes in high-VIX periods. Buy-and-hold and periodically rebalanced 50% GLD/50% cash serve as benchmarks.

Six gradient boosting classifiers form a controlled feature-group ablation: technical only, macro only, and combined, each at one- and five-session horizons. All use 100 trees, learning rate 0.03, maximum depth 2, minimum leaf size 40, subsample 1.0, and random seed 42. The predicted probability of a positive return is converted to a 100% GLD position at or above 0.5 and zero otherwise. One-session models rebalance daily; five-session models rebalance every five trading sessions, without overlapping holdings. Positions drift between rebalances.

The base case charges 5 basis points per traded notional, including initial entry, assumes no leverage or short sales and no terminal liquidation. All strategies are evaluated on the same 1,215 open-to-open return intervals from January 4, 2022 through November 6, 2026. Daily arithmetic means and standard deviations are annualized using 252 and sqrt(252), respectively. CAGR is reported separately. Sharpe ratios use a zero risk-free rate. Drawdown is reported as a positive loss magnitude.

## 5. Development results and final model freeze

The regime-aware weekly strategy achieved a training Sharpe ratio of 0.8745 but only 0.3068 during validation. Adding the macro filter to the moving-average rule reduced validation Sharpe from 0.4468 to 0.1550. None of the active rule-based strategies exceeded buy-and-hold validation Sharpe.

The technical-only five-session GBDT was the primary candidate selected on validation, achieving AUC 0.5925, rank IC 0.1334, cumulative return 20.96% and Sharpe 0.7593, versus 16.12% cumulative return and 0.5174 Sharpe for buy-and-hold. The macro-only and combined five-session models returned 12.42% and 11.68%, respectively. Their validation Sharpe ratios were 0.6490 and 0.6170.

All six model configurations and the 0.5 threshold were frozen before this final evaluation. Models were refitted on the combined development periods using the existing purged samples (1,560 for one-session horizons and 1,552 for five-session horizons), then held fixed throughout the test period.

## 6. Final out-of-sample results

### 6.1 Prediction performance

All eligible test signals (overlapping five-session labels are included in this descriptive table):

| Model | N | Accuracy | Always-up accuracy | ROC-AUC | Rank IC |
| --- | --- | --- | --- | --- | --- |
| technical only 1d | 1218 | 49.34% | 54.35% | 0.4867 | -0.0136 |
| macro only 1d | 1218 | 47.78% | 54.35% | 0.4748 | -0.0201 |
| technical macro 1d | 1218 | 48.77% | 54.35% | 0.4866 | -0.0290 |
| technical only 5d | 1214 | 47.53% | 55.85% | 0.4788 | -0.0371 |
| macro only 5d | 1214 | 57.50% | 55.85% | 0.5223 | 0.0676 |
| technical macro 5d | 1214 | 50.58% | 55.85% | 0.4894 | 0.0076 |

The validation-selected technical-only five-session model deteriorated materially, with test AUC 0.4788 and rank IC -0.0371. The macro-only five-session model was the only model exceeding its always-up accuracy baseline, with AUC 0.5223 and rank IC 0.0676. Among the 243 actual scheduled five-session signals its accuracy was 57.61% versus 54.73% for always-up, AUC was 0.5390 and rank IC was 0.0438. These are modest predictive improvements, not evidence of statistically established alpha.

### 6.2 Risk and return at 5 bps

| Strategy | Daily mean | Daily std | Ann. mean | Ann. vol | Cumulative | CAGR | Max drawdown | Sharpe | Avg exposure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Buy and Hold weekly | 0.07117% | 1.1611% | 17.93% | 18.43% | 118.62% | 17.61% | 29.08% | 0.973 | 100.00% |
| Fixed 50pct weekly | 0.03565% | 0.5792% | 8.98% | 9.19% | 51.08% | 8.94% | 15.17% | 0.977 | 50.02% |
| MA 50 200 weekly | 0.05049% | 1.0564% | 12.72% | 16.77% | 72.49% | 11.97% | 28.40% | 0.759 | 77.37% |
| Yield USD weekly | 0.03713% | 0.7294% | 9.36% | 11.58% | 51.96% | 9.07% | 17.08% | 0.808 | 44.06% |
| MA Macro weekly | 0.02780% | 0.6851% | 7.00% | 10.88% | 36.20% | 6.62% | 16.27% | 0.644 | 36.02% |
| Regime Aware weekly | 0.01447% | 0.7216% | 3.65% | 11.46% | 15.50% | 3.03% | 19.76% | 0.318 | 43.62% |
| GBDT technical only 1d | 0.02397% | 0.9859% | 6.04% | 15.65% | 26.09% | 4.93% | 28.87% | 0.386 | 62.72% |
| GBDT macro only 1d | 0.00761% | 0.7992% | 1.92% | 12.69% | 5.49% | 1.12% | 35.89% | 0.151 | 49.14% |
| GBDT technical macro 1d | 0.01071% | 0.7546% | 2.70% | 11.98% | 10.02% | 2.00% | 28.50% | 0.225 | 41.65% |
| GBDT technical only 5d | 0.00284% | 0.8273% | 0.72% | 13.13% | -0.72% | -0.15% | 19.82% | 0.054 | 50.62% |
| GBDT macro only 5d | 0.07517% | 1.1092% | 18.94% | 17.61% | 131.16% | 18.98% | 28.54% | 1.076 | 85.60% |
| GBDT technical macro 5d | 0.02567% | 0.8623% | 6.47% | 13.69% | 30.56% | 5.69% | 21.56% | 0.473 | 57.61% |

The macro-only five-session model returned 131.16%, exceeding buy-and-hold (118.62%) by 12.53 percentage points, with Sharpe 1.0758 versus 0.9730. Its average GLD exposure was 85.60%, and it made 37 actual trades over 243 scheduled decisions. It was the strongest active strategy in the tested set, but was not the validation-selected primary candidate. The technical-only five-session model lost 0.72% cumulatively and achieved Sharpe 0.0545. The combined five-session model improved relative to technical-only on this test but underperformed both macro-only and buy-and-hold, so adding macro features did not produce a robust improvement across development and test periods.

### 6.3 Calendar-year performance

| Strategy | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | --- | --- | --- | --- |
| Buy-and-hold | 0.16% | 12.84% | 26.21% | 65.36% | -7.32% |
| Fixed 50% GLD | 0.37% | 6.42% | 12.64% | 29.11% | -2.74% |
| GBDT Technical 5D | 3.50% | 1.05% | 3.67% | 3.09% | -11.18% |
| GBDT Macro 5D | 8.85% | 10.80% | 26.09% | 57.74% | -3.64% |
| GBDT Combined 5D | -2.69% | -0.79% | 12.26% | 25.23% | -3.80% |
| Regime-aware weekly | 1.62% | 2.77% | 10.13% | 15.75% | -13.24% |
| Yield/USD weekly | 2.61% | 5.15% | 3.27% | 30.70% | 4.35% |
| MA 50/200 weekly | -8.21% | -3.27% | 26.21% | 65.36% | -6.92% |

The 2022 and 2026 periods are partial calendar years at the test boundaries. The macro-only five-session strategy's relative advantage was most evident in 2022 and the partial 2026 period; it lagged buy-and-hold in 2023–2025, including the strong 2025 rally. This pattern is consistent with selective avoidance of unfavorable periods, but does not establish the underlying causal mechanism.

### 6.4 Transaction cost sensitivity

| Strategy | 0 bps cumulative | 5 bps cumulative | 10 bps cumulative |
| --- | --- | --- | --- |
| Buy and Hold weekly | 118.73% | 118.62% | 118.51% |
| GBDT technical only 1d | 45.54% | 26.09% | 9.23% |
| GBDT macro only 1d | 25.80% | 5.49% | -11.53% |
| GBDT technical macro 1d | 28.40% | 10.02% | -5.73% |
| GBDT technical only 5d | 3.08% | -0.72% | -4.37% |
| GBDT macro only 5d | 135.47% | 131.16% | 126.92% |
| GBDT technical macro 5d | 36.91% | 30.56% | 24.51% |

Macro-only five-session remained ahead of buy-and-hold at each assumed cost level (126.92% versus 118.51% at 10 bps). In contrast, technical-only five-session changed from a positive 3.08% gross cumulative return to a negative 0.72% at 5 bps. Daily classifiers were more sensitive to costs.

## 7. Discussion and limitations

The experiment does not demonstrate a stable incremental advantage from combining technical and macro features. The ranking of the feature groups changed between validation and final testing. Potential explanations include time-varying economic relationships, distribution shifts, the limited effective sample size, and model overfitting; the experiment cannot isolate these mechanisms. The macro-only five-session model showed promising test-period timing, but its modest AUC, high long exposure, and post-test status as the strongest observed strategy warrant caution.

Validation-exposure controls were fixed before the test. The macro-only five-session model had 14% average validation exposure but 85.60% test exposure after refitting. Its 14% fixed-allocation comparator is therefore a pre-specified allocation control, not an actually exposure-matched test benchmark. Comparison with the fully invested and 50% benchmarks should remain primary.

Other limitations include overlapping training labels, a single ETF, conservative archived-data alignment rather than full point-in-time revision reconstruction, a fixed model during testing, zero cash yield, simplified execution costs, no explicit statistical significance tests or multiple-comparison-adjusted inference, and uncertainty over the price adjustment convention of the shared GLD data. The team should also confirm whether other research has already used the nominal test period before describing it as a team-wide untouched holdout.

## 8. Conclusion

Simple macroeconomic filters did not consistently outperform passive exposure or the moving-average benchmark. Gradient boosting produced heterogeneous results: the validation-selected technical-only model failed to generalize, while the macro-only five-session model delivered the highest observed final test return and Sharpe among the active strategies. The combined model did not establish a reliable incremental advantage from adding macro information. These findings emphasize the importance of realistic execution, temporal validation, feature-group ablation, and reporting negative as well as positive results. Further research could pre-specify walk-forward retraining, reduced factor sets, cash-yield modeling, and additional holdout periods without retroactively tuning the frozen test.

## Reproducibility

The individual workflow uses `src/gleams/data/sources/download_macro_data.py`, `src/gleams/data/sources/build_macro_market_data.py`, `studies/macro_factors/macro_factor_eda.py`, `src/gleams/features/macro_panel.py`, `studies/macro_factors/run_macro_rule_backtest.py`, `studies/macro_factors/run_macro_gradient_boosting.py`, and `studies/macro_factors/run_macro_final_test.py`. The final results are stored in `results/macro_final_test/`. Preserve the raw input data, feature manifest, final experiment specification, code and locked dependencies alongside the submitted report. Do not include API credentials. The dataset and code paths should be checked against the final shared repository before submission.
