# Review of team strategies under a common backtest (December 7, 2026)

A side by side review of every strategy the team has pushed to GitHub so far, rebuilt from each person's own code or saved output and scored under one backtest. Use it as the reference for what has been tried, how each rule makes its decisions, and how they compare.

Figures live in `report/figures/team_strategies/` (committed); the two CSV tables in `results/team_strategies/` (local, since CSVs are gitignored).

## Contents

1. [Scope and common backtest](#1-scope-and-common-backtest)
2. [Results](#2-results)
3. [Strategy by strategy: rule, results and example trades](#3-strategy-by-strategy)
4. [What the comparison shows](#4-what-the-comparison-shows)
5. [Reproduction notes and open questions for teammates](#5-reproduction-notes-and-open-questions)
6. [Files](#6-files)

## Scope and common backtest

| Item | Choice |
|---|---|
| Window | 2 January 2024 to 11 November 2026 (719 trading days): the period every teammate's test set covers |
| Returns | Daily GLD close to close, times the position held that day |
| Position | Between 0 (cash) and 1 (fully in GLD), decided at the previous close |
| Costs | 5 bp per one way trade, charged on the change in position |
| Cash | Earns 0% |
| Start | Every strategy starts in cash, so its first entry pays the cost |
| Benchmark | Buy and hold GLD over the same days |

This is Vanessa's engine (`src/gleams/backtest/engine.py`). Each person's own write-up uses its own window and execution timing, so the numbers here differ from theirs; the point of this table is that every strategy is measured the same way.

| Teammate | Branch | Strategies included |
|---|---|---|
| Vanessa | `vanessa/moving-average`, `vanessa/volatility-timing` | MA 1-10, MA ensemble vote, volatility filter V1, volatility target V2 (EWMA versions) |
| Fei | `Fei-arima-gld` | ARIMA(1,0,1) GLD or cash |
| Yutong | `Fei-arima-gld` (notebook 03) | ARIMAX(1,0,1) with lagged silver and dollar returns |
| Siyuan | `eda/macro_factors` | MA 50/200, real yield + dollar, MA 50/200 x macro, VIX regime, boosted trees (technical features, 5 day) |

## Results

| Strategy | Total return | Sharpe | Worst drawdown | Switches | Time in GLD |
|---|---|---|---|---|---|
| Vol filter V1 (Vanessa) | +84% | **2.06** | **-8%** | 26 | 44% |
| Vol target V2 (Vanessa) | **+98%** | 1.40 | -23% | 1 | 89% |
| MA ensemble vote (Vanessa) | +97% | 1.37 | -16% | 14 | 72% |
| MA 50/200 (Siyuan) | +93% | 1.23 | -26% | 2 | 87% |
| **Buy and hold** | +91% | 1.13 | -28% | 1 | 100% |
| ARIMA (Fei) | +70% | 0.97 | -33% | 79 | 95% |
| MA 50/200 x macro (Siyuan) | +39% | 0.95 | -14% | 5 | 43% |
| MA 1-10 (Vanessa) | +47% | 0.89 | -27% | 117 | 60% |
| Real yield + dollar (Siyuan) | +36% | 0.85 | -14% | 6 | 46% |
| VIX regime (Siyuan) | +20% | 0.50 | -19% | 41 | 48% |
| ARIMAX (Yutong) | +18% | 0.41 | -34% | 255 | 76% |
| Boosted trees, 5 day (Siyuan) | +4% | 0.16 | -23% | 47 | 47% |

- **Sharpe:** annualised mean daily return over annualised standard deviation, cash at 0%.
- **Worst drawdown:** largest fall of the strategy's value from its previous high.
- **Switches:** position changes of more than half the portfolio (V2 scales gradually, so it shows 1).
- Siyuan's numbers are approximate (section 5).

![Growth of $1 for each teammate's strategies against buy and hold](../report/figures/team_strategies/strategy_returns.png)

*Growth of $1, January 2024 to November 2026, one panel per teammate, buy and hold in black. The number at each line's end is the total return.*

![GLD price with each strategy's position](../report/figures/team_strategies/overview.png)

*Top: GLD close. Below: one strip per strategy, filled when holding GLD (height = share held). Right: share of days in GLD.*

**Context for the window.** GLD rose from $190.72 on 2 January 2024 to a peak of $495.90 on 29 January 2026 (2.6 times), then fell 10.3% on 30 January 2026 (the largest daily move in the window; the next largest falls were -6.4% on 21 October 2025 and -4.5% on 3 March 2026) and ended the window at $365.17. Any strategy's result here is mostly about how it handled the rally and that crash.

## Individual strategies

Each entry gives the rule, its result in the common backtest, and a few trades with the values that triggered them. "Decided" is the close at which the trade is made.

### Moving average 1–10 (Vanessa Zhong)

**Rule.** Hold GLD tomorrow when today's close is above its 10 day simple moving average; otherwise cash. Chosen before looking at GLD data (from a published study).

**Result.** +47%, Sharpe 0.89, 117 switches.

**Example trades.**
- **Buy, decided 12 January 2024:** close $189.71 moved above its 10 day average of $189.06 (the day before: $187.87 vs $189.23).
- **Sell, decided 16 January 2024:** close $187.91 fell under its average of $188.73.

**Observation.** Held two days: a typical whipsaw. When gold moves sideways the price keeps crossing its own short average; 19 of the 58 round trips lasted two days or less, each paying costs and tending to sell low and buy back higher.

Figure: `vanessa_moving_average.png`, panel a.

### Moving average vote (Vanessa Zhong)

**Rule.** Compute 765 moving average rules (45 plain fast vs slow window pairs from 1 to 50 days, plus each with a band, delay or minimum hold filter). Hold GLD when more than half say "in".

**Result.** +97%, Sharpe 1.37, worst drawdown -16%.

**Example trades.**
- **Sell, decided 19 March 2026:** share of rules saying "in" fell from 0.53 to 0.44. GLD $426, already 14% below the January peak, but the rule avoided the rest of the slide to about $370.
- **Buy, decided 7 August 2026:** share rose from 0.45 to 0.56 on the summer rebound (GLD $398).
- **Sell, buy, sell, 16 to 21 September 2026:** share hovered between 0.49 and 0.51, so the vote flipped three times in four days.

**Observation.** Slow enough to miss most whipsaws, but any majority rule chatters when the vote sits near 50%.

Figure: `vanessa_moving_average.png`, panels b and c.

### Volatility filter V1 (Vanessa Zhong)

**Rule.** Forecast tomorrow's volatility as an exponentially weighted standard deviation of daily returns (half life 20 days, annualised). Hold GLD when the forecast is at or below its 2005 to 2016 median, 16.8%; otherwise cash.

**Result.** +84%, **Sharpe 2.06, worst drawdown -8%**, the best risk adjusted result in the window.

**Example trades.**
- **Sell, decided 10 April 2025:** forecast volatility jumped to 19.6% after a +2.4% day. The rule exits on big up days too: it reacts to the size of moves, not their direction.
- **Buy, decided 14 August 2025:** volatility calmed to 16.4%.
- **Sell, decided 17 October 2025:** volatility rose to 17.9% and never returned under 16.8%; it peaked above 40% after the 30 January crash.

**Observation.** V1 missed the final 25% leg of the rally, but also the crash and the 2026 decline, which is where its low drawdown and high Sharpe come from. One episode drives this result.

Figure: `vanessa_volatility.png`, panels a and b.

### Volatility target V2 (Vanessa Zhong)

**Rule.** Same forecast. Hold min(1, 19.6% / forecast) of the portfolio in GLD, where 19.6% is GLD's 2005 to 2016 realised volatility.

**Result.** +98%, the highest total return, Sharpe 1.40, worst drawdown -23%.

**Example trade.**
- **Biggest cut, effective 3 February 2026:** after the -10.3% crash and a -4.0% follow up, forecast volatility hit 40.7%, so the position fell from 0.83 to 0.50.

**Observation.** Never fully exits; it scales down in turbulent periods and back up as they calm.

Figure: `vanessa_volatility.png`, panel c.

### ARIMA (Fei Xue)

**Rule.** At each close, forecast the return from the next close to the close after with ARIMA(1,0,1) on daily log returns (refitted every 21 days on all earlier data; model and threshold chosen on 2022 to 2023). Hold GLD over that interval when the forecast is above 0.

**Result.** +70%, Sharpe 0.97, worst drawdown -33%, in GLD 95% of days.

**Example trades.**
- **Exit, forecast made 1 March 2024:** GLD +1.9% that day; forecast -0.5 bp.
- **Exit, forecast made 3 February 2026:** GLD +6.4% after -4.0% the day before; forecast -4.1 bp.

**Observation.** All 39 exits came right after a large up day: the fitted model expects a small dip after a big rise, just enough to push the forecast below zero. Otherwise the forecast is the average drift of about +3 to +5 bp, so the model almost never leaves GLD.

Figure: `fei_yutong_arima.png`, panels a and b.

### ARIMAX with silver and dollar (Yutong Li)

**Rule.** Fei's ARIMA(1,0,1) plus yesterday's SLV and UUP returns as inputs, fitted on data before 2022 and run forward with fixed parameters. Hold GLD when the forecast is above 0.

**Result.** +18%, Sharpe 0.41, 255 switches.

**Example trades.**
- **Sell, forecast made 31 December 2024:** GLD +0.6%, silver input -1.4%, dollar input -0.2%; forecast -1.0 bp.
- **Sell, forecast made 23 January 2025:** silver input +1.6%, dollar input -1.3%; forecast -2.0 bp.

**Observation.** Forecasts sit within a few basis points of zero, so small daily moves in silver and the dollar push them across it constantly (92 sells in 2025 to 2026 alone). Neither input was statistically significant in her fit (p = 0.08 and 0.23), so most switches are noise, and costs accumulate.

Figure: `fei_yutong_arima.png`, panels c and d.

### Moving average 50/200, weekly (Siyuan Yang)

**Rule.** Every 5 sessions, hold GLD for the next 5 sessions when the 50 day average close is above the 200 day average.

**Result.** +93%, Sharpe 1.23, worst drawdown -26%, 2 switches.

**Example trade.**
- **Sell, decided 30 June 2026:** the 50 day average ($408.83) dipped just under the 200 day ($409.52). GLD $368, 26% below the January peak.

**Observation.** Very slow: its only switch in three years came five months after the top. It tracks buy and hold closely, including most of the drawdown.

Figure: `siyuan_rules.png`, panel a.

### Real yield and dollar rule (Siyuan Yang)

**Rule.** Weekly. Weight 0.5 for "10 year TIPS (real) yield fell over the last 20 days" plus 0.5 for "dollar (UUP) fell over the last 20 days".

**Result.** +36%, Sharpe 0.85, 51 weekly switches.

**Example trades.**
- **To cash, decided 23 January 2024:** real yield +0.13 points over 20 days, dollar +2.3%: both conditions failed.
- **To fully in, decided 6 March 2024:** real yield -0.09 points, dollar -0.4%: both passed.
- **To half, decided 20 March 2024:** real yield turned up (+0.05) while the dollar was still slightly down.

**Observation.** The 20 day changes cross zero often, so the rule switches a lot. It sat in cash through much of 2024 to 2025 because gold rose while real yields and the dollar were firm: the textbook drivers did not explain this rally.

Figure: `siyuan_rules.png`, panels b, c and e.

### Moving average 50/200 with macro filter (Siyuan Yang)

**Rule.** The MA 50/200 signal times the real yield + dollar weight.

**Result.** +39%, Sharpe 0.95, worst drawdown -14%. It inherits the macro rule's time out of the market.

Figure: `siyuan_rules.png`, panel e.

### VIX regime rule (Siyuan Yang)

**Rule.** Weekly. VIX above its trailing one year median = high VIX. In high VIX, hold if 10 year breakeven inflation fell over 20 days; in low VIX, hold if GLD itself fell over 20 days (buy the dip).

**Result.** +20%, Sharpe 0.50, 41 switches.

**Example trades.**
- **Buy, decided 13 February 2024 (low VIX):** GLD down 1.8% over 20 days.
- **Sell, decided 21 February 2024:** VIX moved above its median, switching the test to breakevens, which had risen (+0.01).
- **Sell, decided 6 March 2024 (low VIX):** GLD up 5.4% over 20 days, no dip to buy.

**Observation.** In a steady uptrend a buy the dip rule keeps selling just as the rally builds.

Figure: `siyuan_rules.png`, panels d and e.

### Gradient boosted trees, technical features, 5 day horizon (Siyuan Yang)

**Rule.** Gradient boosted trees (100 trees, depth 2) on 12 technical GLD features predict whether GLD rises from the next open to the open 5 sessions later; fitted on 2015 to 2021. Each week, hold for 5 sessions when P(up) is at least 0.5.

**Result.** +4%, Sharpe 0.16.

**What drives it.** Feature importance: 50/200 gap 0.38, 60 day volatility 0.15, 20 day volatility 0.10, 60 day drawdown 0.10.

**Example trades.**
- **2024 to 2025:** 68% of weekly probabilities fell between 0.45 and 0.55, so the in/out decision was close to a coin flip.
- **Most confident calls, 10 September and 22 October 2026 (P = 0.81 to 0.82):** GLD below its 200 day trend (50/200 gap -6.1% and -4.7%), volatility about double its training norm (24% vs 13%), GLD 7% to 14% below its 60 day high. In 2015 to 2021 that pattern usually preceded a rebound; this time GLD fell 0.5% and 2.0% over the following 5 sessions.

**Observation.** It learned "buy after a volatile sell off" from the training years, a pattern that did not carry into 2026.

Figure: `siyuan_boosted_trees.png`.

## Discussion

- **Four strategies beat buy and hold on Sharpe** (V1, V2, ensemble vote, MA 50/200). All are slow rules that were mostly in GLD during the rally and reduced exposure around the January 2026 crash.
- **Slow inputs trade rarely and catch the main event.** Volatility level, a long trend, or a vote across many rules changes slowly, so these rules switch a handful of times and their switches line up with real changes in the market.
- **Inputs that sit near their threshold flip on noise.** ARIMA forecasts near 0, 20 day macro changes near 0, and predicted probabilities near 0.5 cross their thresholds constantly; switching costs plus poor timing erode the return (ARIMAX 255 switches, +18%).
- **The textbook macro drivers did not explain this rally.** Gold rose while real yields and the dollar were firm, so the real yield + dollar rules spent much of 2024 to 2025 in cash.
- **Models fitted on earlier years carried patterns that did not repeat** (boosted trees' "buy after volatile sell offs").
- **Caution on the winners.** One window, one crash. V1's Sharpe of 2.06 rests largely on avoiding a single episode; the common test window and significance tests the team agrees on should decide what is reported.

## Reproduction notes and open questions

**How each strategy was rebuilt**

| Strategy | Source | Check against the author's numbers |
|---|---|---|
| Vanessa, all four | Her `rules.py` and EWMA estimator, her 2004 to 2026 GLD file | Every figure in her two result tables reproduced exactly (2017 to October 2026) |
| Fei, ARIMA | Her saved positions (`arima_outputs/portfolio_ARIMA_cash_GLD.csv`) and forecasts | Matches: 94.6% invested, 80 one way trades |
| Yutong, ARIMAX | Re-run of her notebook 03 code | Same 255 trades and 76% exposure; return +18.4% here vs her +23.0% (a day or two differ) |
| Siyuan, all five | His `build_technical_macro_features.py` and `rule_signals`, model settings from his scripts | Approximate: see below. His own results are not in the repo |

**Approximations for Siyuan**
- FRED first release vintages replaced by the same series (DFII10, T10YIE, VIX) lagged one trading day; these market series are not revised, so the difference should be small.
- SPY replaced by the S&P 500 index (returns nearly identical).
- Weekly positions held close to close; he executes at the next open.

**Left out**
- Vanessa's GARCH versions (she reports they agree with EWMA on about 94% of days).
- Siyuan's 1 day boosted tree models and his macro only and combined feature versions.

**Questions to raise with teammates**
- **Fei:** from about October to December 2025 the ARIMA forecast is a constant 4.3 to 4.45 bp for about 40 days; possibly a refit where the AR and MA terms cancel.
- **Yutong:** which GLD file and return definition produced +23.0%? The rebuilt positions are nearly identical but the return is 18.4%.
- **Siyuan:** please share `results/macro_final_test/` so his own numbers can replace the approximations.
- **Team:** agree on the common test window and backtest conventions (proposal: test from January 2022, close to close, 5 bp, cash 0%, one shared engine) before the final report.

## Files

Figures in `report/figures/team_strategies/`; CSV tables in `results/team_strategies/` (not committed).

| File | Contents |
|---|---|
| `overview.png` | GLD price with every strategy's position over the common window |
| `strategy_returns.png` | Growth of $1 per teammate's strategies against buy and hold |
| `vanessa_moving_average.png` | MA 1-10 and ensemble vote: price, 10 day average, trades, share of rules "in" |
| `vanessa_volatility.png` | V1 and V2: price, trades, volatility forecast with cut-off and target, V2 position |
| `fei_yutong_arima.png` | ARIMA and ARIMAX: price, trades, daily forecasts, ARIMAX position |
| `siyuan_rules.png` | MA 50/200 with averages, real yield and dollar conditions, VIX regime, rule positions |
| `siyuan_boosted_trees.png` | Boosted tree trades and weekly predicted probability |
| `positions_2024_2026.csv` | Daily position of every strategy (0 to 1), 2 January 2024 to 11 November 2026 |
| `returns_summary_2024_2026.csv` | The results table in section 2 |
