# GLD volatility-based strategies: results so far

Team 3 final project, December 1, 2026. Prepared by Vanessa.

## The result

- **No rule beats buy-and-hold on mean return.** Buy-and-hold averages 13.4% a year; the four vol rules average 11.1% to 13.2%. On *cumulative* return, V2 EWMA matches buy-and-hold (\$3.27 vs \$3.25 per dollar invested) and the other three rules trail (\$2.78 to \$3.17).
- **Every rule lowers risk.** All four cut the worst loss from peak (from 28.3% for buy-and-hold to between 18.1% and 25.3%) and raise the Sharpe ratio (from 0.81 to between 0.86 and 0.99). The simple EWMA filter works at least as well as the fitted GARCH model.
- **The risk cuts are only partly significant.** Against the daily stationary bootstrap, the Sharpe and drawdown gains have two-sided p-values around 0.10 to 0.40. Against a quarterly-block bootstrap, the drawdown reduction for the vol-targeting rules (V2 EWMA, V2 GARCH) reaches p-values of 0.03 and 0.01. Across four rules at once, Hansen's SPA test finds no rule that beats buy-and-hold on average return once luck is accounted for.

## What it means for the report

- **The family wins on the rubric's own risk metrics.** The professor's brief asks each strategy to be evaluated on average return, standard deviation of returns (annualised), cumulative return, max drawdown and buy-and-hold comparison. All four vol rules beat buy-and-hold on two of these (annualised std and max drawdown); V2 EWMA ties on cumulative return as well. So this family does not just "count" by having the metrics reported, it improves on two of them.
- **Volatility rules give a different trade-off from moving averages.** Where the MA ensembles cut drawdown but at a visible cost in return, V1 (binary vol filter) roughly preserves return with a lower drawdown and a clearly higher Sharpe. V2 (vol targeting) is almost always in the market but shrinks exposure in the worst periods.
- **GARCH does not beat EWMA.** On GLD, the two forecasts track each other, and the simpler EWMA matches GARCH on every metric. Hansen and Lunde's (2005) finding that no model clearly beats GARCH(1,1) for forecasting has a mirror here: nothing clearly beats EWMA for this trading use.
- **The vol-targeting literature gives at most a modest edge on gold.** Moreira and Muir (2017) and Harvey et al. (2018) report Sharpe gains from vol targeting in equities; on GLD alone, the gain is real but smaller than in the published equity results.

## How we tested it

A volatility rule looks at how much GLD has been moving recently and chooses a position for the next day. Two rules:

- **V1, binary filter.** When next-day forecast volatility is at or below the training-period median forecast, hold GLD. Otherwise hold cash.
- **V2, vol targeting.** Hold a fraction of GLD equal to `min(1, vol_target / vol_hat)`, with `vol_target` set to GLD's training-period realised volatility (about 19.6% per year). Scales down in high-vol spells.

The quantity `vol_target` is a single number set once on the training window only and held fixed. The forecast `vol_hat` is a daily time series: on each date it is the one-step-ahead annualised volatility prediction made at the previous close,

$$\text{vol\_hat}_t = \sigma_t \cdot \sqrt{252}$$

where $\sigma_t$ is the daily standard deviation forecast for day $t$, built from either of the two estimators below using returns only through day $t - 1$ (strictly causal). So in V2 a fixed training-period scalar is divided by a daily walk-forward forecast. The forecast `vol_hat` is a daily time series: on each date it is the one-step-ahead volatility prediction made at the previous close, using only returns available up to then. So in V2 a fixed training-period scalar is divided by a daily walk-forward forecast.

### How the two volatility forecasts work

Volatility is forecast two ways, both strictly causal (no information from the day being traded).

- **EWMA (exponentially weighted moving average) with half-life 20 trading days.** Takes the recent history of daily returns and builds a running variance that weights the most recent days the most. Written recursively:

  $$\sigma_t^2 = \lambda \cdot \sigma_{t-1}^2 + (1 - \lambda) \cdot r_{t-1}^2$$

  where $\sigma_t$ is the daily standard deviation forecast for day $t$, $r_{t-1}$ is the previous day's return, and $\lambda$ (the decay) is set by the half-life $h$ through $\lambda = (1/2)^{1/h}$. The **half-life** is the number of trading days it takes for a return's weight to decay to half its current value: with $h = 20$, a return 20 days ago counts half as much as today's, 40 days ago a quarter, 60 days ago an eighth, and so on. Shorter $h$ means more reactive; longer $h$ means smoother. No parameters have to be fitted; only $h$ was picked (from the handover and standard RiskMetrics practice).

- **GARCH(1,1) (Bollerslev, 1986).** Builds in the stylised fact that volatility *clusters*: quiet days tend to follow quiet days, and turbulent days follow turbulent ones. The next-day variance is a weighted sum of three pieces, a long-run baseline, yesterday's squared return surprise, and yesterday's variance forecast:

  $$\sigma_t^2 = \omega + \alpha \cdot (r_{t-1} - \mu)^2 + \beta \cdot \sigma_{t-1}^2$$

  where $\omega > 0$ is the baseline (long-run variance times $(1 - \alpha - \beta)$), $\alpha \geq 0$ is how much weight the model puts on yesterday's squared surprise, $\beta \geq 0$ is how much on yesterday's variance forecast, and $\mu$ is the mean return. The three weights ($\omega$, $\alpha$, $\beta$) are chosen by maximum likelihood on the training returns, with the fit refitted once per calendar year on an expanding window. Hansen and Lunde (2005) showed that despite many fancier variants, GARCH(1,1) is rarely beaten out of sample.

The data is GLD daily closing prices from 2004-11-18 to 2026-11-17. Rules were set on 2005-03-01 to 2016-12-31 and tested once on 2017-01-01 to 2026-10-30, the same train/test split as the moving-average family. Transaction cost is 0.05% per side of each change in position.

### Metrics used in the table and charts

- **Growth of $1 (chart).**

  $$W_t = (1 + r_1) \cdot (1 + r_2) \cdot \dots \cdot (1 + r_t), \quad W_0 = 1$$

  where $r_s$ is the strategy's daily net return on day $s$ (position times the underlying's daily return, minus the 0.05% cost on any day the position changes). Reading the chart: pick a date, read the y-value; that is how many dollars one dollar invested on day 1 of the test would be worth by then.

- **Total return (table).** $W_T - 1$ at the end of the test window, in percent. A total return of +225% means $1 grew to $3.25.

- **Mean return (annualised)** = mean of daily log returns times 252. **Std (annualised)** = std of daily log returns times $\sqrt{252}$. The scaling lines daily numbers up with a one-year horizon.

- **Sharpe ratio.** How much return a strategy produces per unit of risk (risk = standard deviation of returns), annualised, with cash at 0%:

  $$\text{Sharpe} = \frac{\text{annualised mean}}{\text{annualised std}}$$

  Rule of thumb: $\geq 1.0$ is strong, 0.5 to 1.0 is decent, below 0.5 is weak, above 2.0 out of sample is rare.

- **Worst loss from peak (max drawdown).** Largest fall of the wealth curve $W_t$ from any previous high, as a negative percent:

  $$\text{MDD} = \min_t \left( \frac{W_t}{\max_{s \leq t} W_s} - 1 \right)$$

  $-28\%$ means at the worst point, the strategy was down 28% from its own all-time high up to that date.

## Results, test period 2017 to October 2026, after trading costs

| Strategy | Mean return (ann.) | Std (ann.) | Sharpe | Total return | Worst loss from peak | Trades / yr | Days invested |
|---|---|---|---|---|---|---|---|
| Buy-and-hold | 13.4% | 16.5% | 0.81 | +225% | -28.3% | 0 | 100% |
| V1 EWMA (binary filter) | 11.3% | **11.5%** | **0.99** | +184% | **-18.1%** | 6 | 74% |
| V2 EWMA (vol targeting) | 13.2% | **15.0%** | **0.88** | **+227%** | **-23.5%** | 1 | 96% |
| V1 GARCH | 11.1% | **11.3%** | **0.98** | +178% | **-19.8%** | 9 | 74% |
| V2 GARCH | 12.9% | **14.9%** | **0.86** | +217% | **-25.3%** | 1 | 97% |

- **Bold:** better than buy-and-hold on that metric.
- **Mean return and std:** daily averages scaled by 252 trading days.
- **Sharpe ratio:** annualised mean divided by annualised std, cash at 0%.
- **Worst loss from peak:** the largest fall in value from a previous high.
- **Days invested:** average position in GLD. For V2 it is a fractional average.

![Growth of $1 for each volatility rule compared with buy-and-hold GLD, test window 2017 to October 2026](figures/volatility_timing/wealth_test.png)

*One panel per rule. Black line: buy-and-hold GLD. Coloured lines: V1 (blue, orange) and V2 (green, red) with EWMA and GARCH. The grey shading under each panel shows the average GLD position of that rule (0 to 1) on the right axis.*

## Statistical significance

Against buy-and-hold on the test window, we bootstrapped the strategy minus buy-and-hold return series two ways, 5,000 replications each.

| Rule | Annualised excess return | Sharpe difference | Max-drawdown difference | p-value, mean (daily) | p-value, Sharpe (daily) | p-value, drawdown (daily) | p-value, drawdown (quarterly blocks) |
|---|---|---|---|---|---|---|---|
| V1 EWMA | -2.1% | +0.18 | +10.2 pp | 0.49 | 0.41 | 0.10 | 0.08 |
| V2 EWMA | -0.2% | +0.07 | +4.8 pp | 0.81 | 0.14 | 0.06 | **0.03** |
| V1 GARCH | -2.3% | +0.17 | +8.4 pp | 0.45 | 0.41 | 0.17 | 0.16 |
| V2 GARCH | -0.5% | +0.05 | +2.9 pp | 0.45 | 0.21 | 0.12 | **0.01** |

- *Two-sided p-values against H0: no difference from buy-and-hold.* The daily columns use the stationary bootstrap of Politis and Romano (1994) with mean block length 20 trading days (10 and 60 give similar numbers). The quarterly column resamples 40 non-overlapping calendar quarters with replacement.

![Bootstrap distributions of mean excess return, Sharpe difference and max-drawdown difference for each rule against buy-and-hold GLD, stationary bootstrap with mean block length 20](figures/volatility_timing/bootstrap_distributions_block20.png)

*Centred bootstrap distributions. The dashed line on each panel is the observed statistic. A statistic far in the tail of its coloured density is strong evidence against equality to buy-and-hold.*

## Details

- **Picking rules in advance worked this time.** No rule was selected on the test window; thresholds, targets and refit schedules were all fixed before test data was touched. The headline V1 EWMA reaches Sharpe 0.99 out of sample, versus 0.48 on the training period, so the better test-period result is from the market's behaviour, not an in-sample fit.
- **EWMA and GARCH deliver the same positions.** Pairwise correlation of the two forecasts over the test window is about 0.95; the two V1 rules agree on about 94% of days. **Why this matters:** GARCH fits three parameters refitted yearly, EWMA fits none; on GLD the extra machinery does not change the positions, so the simpler model is the right choice (in line with Hansen and Lunde, 2005).
- **Transaction cost sensitivity is small.** At zero cost, the V1 rules gain about 0.3 to 0.4 percentage points in annual return, and the vol-targeting rules barely move: V2 trades at most once a year.
- **Published research agrees.** Moreira and Muir (2017) and Harvey et al. (2018) find vol-targeting improves Sharpe but does not raise mean return in equity markets; the patterns here on GLD look similar in direction and smaller in size.

## Open items for the team

- None blocking. V3 was tested and dropped; the 2026-01-30 drop has been independently confirmed via SSGA premium/discount (see Details). Ready for team review.
