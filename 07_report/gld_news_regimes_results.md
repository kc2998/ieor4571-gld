# GLD news regimes and headline event rules: results so far

Team 3 final project, December 8, 2026. Prepared by Vanessa.

**Scope.** We tested whether gold, Fed and macro headlines help time GLD, in two ways: switching between trading methods by news "regime", and simple buy or sell rules on sudden moves in a headline topic, with no model. Data: the three article files on the team Drive (54,652 articles from 11 publishers, 2006 to November 2026; only headlines are used) and GLD daily prices. Rules and models were set on 2016 to 2022 and tested once on January 2023 to November 2026. Limitations: 97.5% of articles carry a date but no time, and the files cannot show when each headline version became public, so the news results assume each headline was available by the end of the day after its date. The test years were also seen in earlier project work.

## The result

- **News did not improve on buy-and-hold.** From January 2023 to November 2026, \$1 in GLD grew to \$2.05. The news-regime switch held GLD the whole time, so it equals buy-and-hold. The two headline event rules picked in advance ended at \$1.93 and \$2.06, and neither differs reliably from buy-and-hold.
- **No headline rule showed a significant advantage once the search is counted.** Of 416 event rules, the best in 2020 to 2022 earned 13.3% a year against 6.4% for buy-and-hold, but after accounting for all the rules tried, no statistically significant mean-return advantage was found. Rules that did well in 2020 to 2022 were hardly more likely to do well afterwards.
- **Headline topics drift and partly reflect which outlets were collected.** The share of dollar headlines fell from 14% before 2020 to 5% in the test, and the two news regimes partly follow which outlet dominates the week's headlines. Fixed thresholds and clusters therefore do not carry over well.

## What it means for the report

- **News-based timing was tested and showed no statistically significant advantage** in this data, under the timing assumption above. This does not prove that no edge exists.
- **The price-state and joint-state switches earned less than buy-and-hold** (\$1.36 and \$1.86), so switching between methods by regime did not help either.
- **A stricter news test would need time-stamped, versioned headlines.** Under a strict rule that admits only headlines provably public at the time, no article in these files qualifies.

## How we tested it

For each trading day, we measured the share of the past five trading days' headlines on each of 13 topics: Fed, dollar, inflation, geopolitics, trade, physical demand, equities, and words for uncertainty, the future, the past, gold rising, gold falling, and both at once (disagreement). A headline is used only after the end of the day following its date, and every trade happens at the next day's open.

- **Regime switching (news, price and joint states).** K-means groups days into two news states, roughly "lower" and "higher" share of Fed headlines. On 2020 to 2022, each state picks the method that earned the most among moving average rules, logistic and autoregressive forecasts, volatility rules and buy-and-hold. States built from prices only (price-state switch), and from news and prices together (joint-state switch), are run the same way for comparison.
- **Event rules, no model.** A rule fires when a topic's share, or its change from the previous five days, passes the 90th/10th or 95th/5th percentile of its 2016 to 2019 values. A **buy rule** holds cash and goes long for 5 or 20 days after a firing; a **sell rule** holds GLD and moves to cash for 5 or 20 days. That gives 416 rules; the best buy rule and the best sell rule on 2020 to 2022 go to the test.

The test ran once, on January 2023 to November 2026 (971 trading days). Trading cost is 0.05% per side of each change in position, cash earns nothing, and positions are long or cash only.

## Results

January 2023 to November 2026, after trading costs:

| Strategy | Mean % | Std % | Sharpe | Total % | Drawdown % | Invested % |
|---|---|---|---|---|---|---|
| Buy-hold / news switch | 20.5 | 19.4 | 1.06 | +105 | −30.5 | 100 |
| Price-state switch | 8.7 | 12.4 | 0.71 | +36 | −18.9 | 46 |
| Joint-state switch | 17.9 | 19.1 | 0.94 | +86 | −36.5 | 98 |
| Event buy rule | 18.9 | 19.1 | 0.99 | +93 | −30.5 | 92 |
| Event sell rule | 20.7 | 19.3 | 1.07 | +106 | −30.5 | 98 |
| EWMA volatility target | 19.5 | 13.2 | 1.48 | +105 | −18.9 | 80 |

- **Event rules:** the buy rule goes long for 20 days when the dollar share falls below 4.0%; the sell rule moves to cash for 20 days when it rises above 25.6%.
- **Mean and std:** daily mean return and its standard deviation, annualised over 252 trading days. **Sharpe:** mean over std, cash at 0%. **Total:** total return.
- **Drawdown:** maximum drawdown, the largest fall from a previous high, counting the starting value. **Trades** (position changes, including the first purchase): 1 for buy-and-hold, 141 price-state, 29 joint-state, 11 event buy, 3 event sell, 688 EWMA target. **Invested:** average position in GLD.

![Growth of $1 for buy-and-hold GLD, the price-state and joint-state switches, and the EWMA volatility target, January 2023 to November 2026](figures/news_regimes/wealth_test.png)

*Growth of \$1 on the test ("frozen": all rules fixed before it began). The news switch is identical to buy-and-hold.*

## Statistical significance

Against buy-and-hold on the test, we bootstrapped each strategy's return difference, 5,000 replications with 20-day blocks:

| Strategy | Mean return difference (pp a year) | 95% interval (pp a year) |
|---|---|---|
| Price-state switch | −11.7 | −26.8 to +1.6 |
| Joint-state switch | −2.5 | −7.9 to +1.2 |
| Event buy rule | −1.5 | −5.0 to +1.4 |
| Event sell rule | +0.2 | −1.7 to +2.2 |

- *pp: percentage points a year. Every interval includes zero, so none of these differs reliably from buy-and-hold.*

**Counting all the rules tried.** Hansen's SPA test asks whether any of many rules has a higher mean return than buy-and-hold once the search is counted; it does not test Sharpe ratios. For the 304 eligible event rules on 2020 to 2022, its p-value for mean return is 0.72 to 0.85 (blocks of 60 to 10 days), so the best rule's lead there is not statistically significant. On the test, 14 of the 304 beat buy-and-hold's mean return and 60 its Sharpe ratio (counts only, not tested), and the SPA p-value for mean return is 0.98 to 0.99. The best test Sharpe ratio, 1.82, came from a rule ranked 218th by 2020 to 2022 mean return. For the regime switches and their 67 distinct competing methods, the SPA p-value for mean return is 0.93 to 0.94.

![Validation against test return for each of the 304 eligible event rules](figures/news_regimes/event_rules.png)

*Each dot is one event rule that fired at least 10 times in both 2016 to 2019 and 2020 to 2022; circles mark the two picked on 2020 to 2022. Dashed lines: buy-and-hold in each period.*

## Details

- **The news-regime switch could not really be tested.** The higher-Fed state had only 75 days in 2020 to 2022, short of the 126 needed to pick its own method, so it fell back to the overall winner, buy-and-hold; the lower-Fed state also picked buy-and-hold.
- **The event picks stayed near buy-and-hold because of drift, not news.** With the dollar share at 5% in the test, the buy rule's "rare" condition (below 4.0%) held on 52% of test days and it was long 92% of the time. The sell rule fired once, in September 2023, and sat in cash for 20 days.
- **News states drift and follow the outlet mix.** On 42% of test days, the headline mix is farther from its state's centre than on 99% of 2016 to 2019 days, and all 365 higher-Fed test days are weeks dominated by CNBC headlines.
- **Headlines did not help forecasts.** A logistic forecast with headline topics called next-day direction right 47.7% of the time, below always predicting "up" (54.6%) and a price-only logistic forecast (53.2%).
- **Checks.** In tests that change prices or headlines after a cutoff, every earlier threshold, state and position stays the same, and all results rerun to identical numbers. Volatility targeting's higher Sharpe ratio comes from earlier work whose test years overlap these, and is not adjusted for the methods tried.
