# GLD moving average strategies: results so far

Team 3 final project, November 19, 2026. Prepared by Vanessa.

## The result

- **No moving average rule beats buy-and-hold GLD on return.** From 2017 to October 2026, \$1 in GLD grew to about \$3.25; the best of our selected rules reached about \$2.36.
- **No rule has a reliable edge.** We tried about 770 rules. Once that many tries are counted, the best results look like what luck alone would produce.
- **The rules do lower risk, mainly in falling markets.** They hold cash about 45% of the days, so they swing less, and the two ensemble strategies cut the worst loss from peak from 28% to about 18% to 20%.

This matches published research on gold, so it is a valid result for the report.

## What it means for the report

- **The moving average part is complete enough for the report.**
- **We would present three strategies:** the 1-10 rule and the two ensembles (all explained below).
- **The second strategy must come from a different family.** Every rule here follows trends, so together they count as one technique.

## How we tested it

A moving average rule compares GLD's price with its own average over recent days. When the price, or a short average, is above a longer average, gold is trending up, so the rule holds GLD the next day; otherwise it holds cash. A rule is named by its two windows in trading days: **1-10** compares the price with its 10-day average, **2-10** the 2-day average with the 10-day average. The 1-10 rule comes from a well-known study, so we chose it before looking at any GLD data.

We tried 45 such rules with windows of 2 to 50 days, the same rules with filters that cut down on trading, and two **ensembles** that combine all of them: one holds GLD when most rules say "in" (vote), the other holds a share of GLD equal to the share of rules saying "in" (fraction).

We used GLD's daily closing prices from 2005 to 2026, charged 0.05% per trade, and assumed cash earns nothing. Rules were chosen on 2005 to 2016 only, then tested once on January 2017 to October 2026, data they had not seen.

## Results

January 2017 to October 2026, after trading costs:

| Strategy | Sharpe ratio | Total return | Worst loss from peak | Trades per year |
|---|---|---|---|---|
| Buy-and-hold | 0.81 | +225% | −28.3% | 0 |
| 1-10 rule | 0.55 | +82% | −25.7% | 44 |
| 2-10 (best plain rule, 2005 to 2016) | 0.33 | +39% | −30.1% | 35 |
| 2-5 with 0.5% band (best filtered rule, 2005 to 2016) | 0.64 | +104% | −26.9% | 23 |
| Ensemble, vote | 0.72 | +136% | −19.6% | 7 |
| Ensemble, fraction | 0.73 | +110% | −17.4% | 6 |

- **Sharpe ratio:** yearly return divided by how much returns swing (their yearly standard deviation). Higher means more return for the risk taken.
- **Total return:** growth over the whole period, relative to the starting value.
- **Worst loss from peak:** the largest fall in value from a previous high, relative to that high.

![Growth of $1 from 2017 to October 2026 for buy-and-hold GLD and four of the strategies](figures/moving_average/wealth_test.png)

*Growth of \$1, 2017 to October 2026. Blue shading: GLD rose more than 10% over the past 6 months; red: it fell more than 10%. "C vote" and "C fraction" are the two ensembles.*

## When the rules work

The rules beat buy-and-hold in falling markets (the 2013 gold crash, the 2026 fall) and lag in strong rallies (2010 to 2011, 2024 to early 2026), when sitting in cash misses gains.

![GLD price with market phases, and each strategy's past-year return minus buy-and-hold's over time](figures/moving_average/rolling_excess_lines.png)

*Top: GLD's price. Middle and bottom: each strategy's return over the past year minus buy-and-hold's, in percentage points; above zero means the strategy was ahead. In the chart, "layer A" means the plain rules, "B" the filtered rules and "C" the ensembles.*

![Heatmap of past-year return minus buy-and-hold for all 45 plain rules](figures/moving_average/rolling_excess_heatmap_layer_A.png)

*All 45 plain rules ("layer A") at once. Blue: the rule beat buy-and-hold over the past year; red: it trailed. Almost every rule turns blue in the 2013 crash, so what matters is the market phase, not the choice of window.*

## Details

- **Picking the best rule on old data did not work.** The best plain rule had a Sharpe ratio of 0.67 on 2005 to 2016 (buy-and-hold 0.49) but only 0.33 afterwards. Of all 767 rules and ensembles, 72 beat buy-and-hold's Sharpe ratio after 2017, but there was no way to know which ones in advance.
- **The rules chosen in advance all trailed buy-and-hold after 2017,** by 3.7% (ensemble, vote) to 9.2% (best plain rule) a year.
- **Lower risk before 2017 too.** On 2005 to 2016, every rule and ensemble in the table lost much less from peak than buy-and-hold (22% to 33%, against 46%).
- **Significance tests.** We used two standard tests that allow for having tried many rules (Hansen's SPA test and Romano and Wolf's StepM test). The best single rule beat buy-and-hold by 2.0% a year after 2017, but if no rule had a real edge, a result at least this good would still turn up by chance about 17% of the time even if it were the only rule tried, and about 91% of the time once all the rules tried are counted. Neither test finds any rule that reliably beats buy-and-hold. The tests compare returns only, so they do not credit the lower risk.
- **Published research agrees.** Studies of trend rules on gold, both daily (Marshall, Cahan and Cahan, 2008) and monthly (Baur, Dichtl, Drobetz and Wendt, 2020), found no edge that holds up once the number of rules tried is counted.
