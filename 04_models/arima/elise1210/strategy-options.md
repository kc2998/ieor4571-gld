# Strategy options for GLD

Candidate trading strategies for the Team 3 final project, with the evidence behind each one and how it would meet the project requirements (see `README.md` and `docs/PROJECT DESCRIPTION_V1.docx`). The project needs at least two strategies that use **different analytical techniques**.

## Suggested pick

- **Core pair:** Option 1 (moving average crossover) plus Option 6 (machine learning classifier). These match the professor's two examples, use clearly different techniques, and the trend rule has the strongest gold-specific evidence.
- **Good third strategy:** Option 4 (real-yield filter) adds an economic, non-price signal, or Option 2 (momentum with volatility targeting) if the team prefers to stay with price data only.
- **Ask the professor first:** whether Option 5 (GLD/GDX pairs) is allowed, since it trades a second ETF.

## Overview

| # | Option | Technique | Extra data beyond GLD | Effort |
|---|---|---|---|---|
| 1 | Moving average crossover | Trend following | None | Low |
| 2 | Time-series momentum with volatility targeting | Trend plus risk scaling | None | Low to medium |
| 3 | Short-term mean reversion (RSI or Bollinger) | Contrarian technical | None | Low |
| 4 | Real-yield and dollar filter | Macro or fundamental | FRED series | Medium |
| 5 | GLD/GDX pairs trade | Statistical arbitrage | GDX prices | Medium to high |
| 6 | Machine learning classifier (neural network) | Machine learning | None required | High |
| 7 | Seasonal (autumn) effect | Calendar | None | Low |

Effort is a rough judgment for a student team, assuming the shared back-tester and metrics code already exist:

- **Low:** one person, a few days.
- **Medium:** one or two people, about a week.
- **High:** two or more people, two weeks or more, mostly for model tuning and validation.

## Shared back-testing setup

These choices apply to every option, so the team builds them once in `src/` and each strategy only supplies a daily position (for example 1 = hold GLD, 0 = cash, and for Option 5, a spread position).

**Data.** Daily GLD prices from Yahoo Finance via `yfinance`, starting at GLD's launch on November 18, 2004. GLD tracks the LBMA Gold Price PM and has a 0.40% expense ratio, which is already reflected in its price ([SPDR Gold Shares fund page](https://www.spdrgoldshares.com/usa/gld/)). Save the download unchanged in `data/raw/`.

**Train and test periods.** One reasonable split:

- Training: 2005 to 2016 (about 12 years), used to choose parameters and fit models.
- Test: 2017 to the latest full month (about 10 years), used once to report out-of-sample results.
- For Option 6, hold back the last two or three training years as a validation set for tuning.

**No look-ahead bias.** A signal computed from the close on day t is traded at the close of day t+1 (or the open of t+1), so in code the position series is shifted by one day before it multiplies returns. Rolling indicators use only past data, and any scaling (for example a standardizer in Option 6) is fit on training data only.

**Costs and cash.** Charge a small assumed cost per unit of turnover (for example 0.05% of the value traded; state the assumption in the report). When out of GLD, earn 0% or the 3-month Treasury bill rate ([FRED DTB3](https://fred.stlouisfed.org/series/DTB3)).

**Metrics (identical for every strategy and for buy-and-hold GLD over the same test period).** With r = daily strategy returns:

- Average daily return and standard deviation of daily returns.
- Annualized mean = daily mean x 252. Annualized standard deviation = daily standard deviation x square root of 252.
- Cumulative return = product of (1 + r) over the period, minus 1.
- Maximum drawdown = the largest percentage fall of the wealth curve from its previous peak.
- Optional: Sharpe ratio, number of trades, and percentage of days invested.

Libraries that already compute these and can serve as a check on the team's own code: [`quantstats`](https://github.com/ranaroussi/quantstats) (performance metrics and tear sheets), [`backtesting.py`](https://github.com/kernc/backtesting.py), [`vectorbt`](https://github.com/polakowo/vectorbt) and [`bt`](https://github.com/pmorissette/bt) (back-testing frameworks). Data download: [`yfinance`](https://github.com/ranaroussi/yfinance).

**Overfitting guard.** Trying many parameter settings and reporting the best one inflates results. Keep the number of settings small, pick them on the training period only, and report how many were tried. Bailey, Borwein, López de Prado and Zhu formalize this risk as the "probability of backtest overfitting" ([paper, eScholarship PDF](https://escholarship.org/content/qt4w1110bb/qt4w1110bb.pdf)).

## Option 1: Moving average crossover

**Idea.** Hold GLD when a short moving average of price (for example 50 days) is above a long one (for example 200 days); otherwise hold cash. A monthly version compares the month-end price with its 10-month average.

**Why it suits GLD.** The largest test of gold timing rules found that, after correcting for data snooping, only a few long-horizon trend rules beat buy-and-hold on spot gold and gold futures (1990 to 2015). They won mainly by stepping out of gold during long declines, which also cuts maximum drawdown. Seasonal and fundamental rules in the same study did not significantly beat buy-and-hold.

**Data.** GLD daily closes only.

**Effort.** Low. The rule is a few lines of pandas; most of the work is the shared back-tester.

**How it meets the requirements.** Choose the two window lengths from a short list on the training period, then run once on the test period. Moving averages use past prices only; the one-day position shift handles timing. Compare with buy-and-hold on all metrics, and report the number of trades, since slow trend rules trade rarely.

**Sources.**

- Brock, Lakonishok and LeBaron (1992), "Simple Technical Trading Rules and the Stochastic Properties of Stock Returns," *Journal of Finance*. Classic test of moving average rules on the Dow, 1897 to 1986 ([EconPapers record](https://econpapers.repec.org/RePEc:bla:jfinan:v:47:y:1992:i:5:p:1731-64)).
- Bartsch, Baur, Dichtl and Drobetz (2020), "Investing in Gold: Market Timing or Buy-and-Hold?," *International Review of Financial Analysis*. Tests more than 4,000 seasonal, technical and fundamental gold timing rules ([IDEAS record](https://ideas.repec.org/a/eee/finana/v71y2020ics1057521918306227.html)). Summaries: [CXO Advisory](https://www.cxoadvisory.com/fundamental-valuation/gold-timing-strategies/), [Quantpedia](https://quantpedia.com/an-extensive-test-of-market-timing-strategies-in-the-gold-market/).

## Option 2: Time-series momentum with volatility targeting

**Idea.** Each month, hold GLD if its return over the past 12 months (other lookbacks such as 24 months are possible) is positive; otherwise hold cash. Size the position so the strategy's expected volatility stays near a target: position = target volatility / recent realized volatility, capped at 1 so there is no leverage. The volatility scaling can also be applied as an overlay to buy-and-hold GLD or to Option 1.

**Why it suits GLD.** Time-series momentum was documented across 58 futures markets including commodities, and a later study extends trend-following evidence back to 1880 across commodities, equities, bonds and currencies. In the gold timing study above, the best rule was 24-month momentum. A replication found that much of momentum's advantage comes from the volatility scaling rather than the signal itself, which makes the overlay worth testing on its own.

**Data.** GLD daily closes only.

**Effort.** Low to medium. The signal is simple; the volatility estimate and position cap need care.

**How it meets the requirements.** Fix the lookback and volatility window on the training period. Realized volatility must use returns up to day t only. For the "different techniques" requirement this counts as the same family as Option 1, so it works best as an extension or third strategy, not as the second.

**Sources.**

- Moskowitz, Ooi and Pedersen (2012), "Time Series Momentum," *Journal of Financial Economics* ([DOI](https://doi.org/10.1016/j.jfineco.2011.11.003), [EconPapers record](https://econpapers.repec.org/RePEc:eee:jfinec:v:104:y:2012:i:2:p:228-250)). Summary: [Quantpedia](https://quantpedia.com/strategies/time-series-momentum-effect).
- Hurst, Ooi and Pedersen (2017), "A Century of Evidence on Trend-Following Investing," *Journal of Portfolio Management* ([AQR page](https://www.aqr.com/Insights/Research/Journal-Article/A-Century-of-Evidence-on-Trend-Following-Investing)).
- Kim, Tse and Wald (2016), "Time Series Momentum and Volatility Scaling," *Journal of Financial Markets* ([EconPapers record](https://econpapers.repec.org/RePEc:eee:finmar:v:30:y:2016:i:c:p:103-124)).
- Moreira and Muir (2017), "Volatility-Managed Portfolios," *Journal of Finance*; scales exposure by the inverse of last month's realized variance ([NBER working paper](https://www.nber.org/papers/w22208)).
- Bartsch et al. (2020), as in Option 1.

## Option 3: Short-term mean reversion (RSI or Bollinger Bands)

**Idea.** Buy after a sharp short-term drop and sell after the bounce. Two common forms:

- **RSI:** buy when a 2-day RSI falls below about 10, exit when price closes above its 5-day average.
- **Bollinger Bands:** buy when price closes below the 20-day average minus 2 standard deviations, exit at the average.

A long-term trend filter (only buy when price is above its 200-day average) is often added.

**Why it suits GLD.** It is the opposite bet to Options 1 and 2 (short-term overreaction rather than persistent trends), so pairing it with a trend rule gives a clear contrast in the report. The evidence is weaker: published support comes mostly from stock indices and practitioner tests, and there is no strong gold-specific study.

**Data.** GLD daily closes only.

**Effort.** Low.

**How it meets the requirements.** Choose thresholds on the training period from a short list. RSI and bands use past closes only. Short holding periods mean many trades, so transaction costs matter more here than for the trend rules; report results with and without costs.

**Sources.**

- Lento, Gradojevic and Wright (2007), "Investment Information Content in Bollinger Bands?," *Applied Financial Economics Letters*; reports that profitability improves with a contrarian reading of the bands ([IDEAS record](https://ideas.repec.org/a/taf/raflxx/v3y2007i4p263-267.html)).
- CXO Advisory review of Connors and Alvarez's short-term RSI strategies; notes the tests lack out-of-sample checks and data-mining corrections ([CXO Advisory](https://cxoadvisory.com/technical-trading/a-few-notes-on-short-term-trading-strategies-that-work)).

## Option 4: Real-yield and dollar filter

**Idea.** Hold GLD when the 10-year real Treasury yield (TIPS yield) has fallen over the past few months, or is below its trailing average, and hold cash when it has risen. A variant adds a second condition on the trade-weighted US dollar.

**Why it suits GLD.** Gold pays no income, so higher real yields raise the cost of holding it. Barsky and Summers report a negative relation between real interest rates and the real price of gold. Erb and Harvey find gold an unreliable inflation hedge over practical horizons, which suggests using real yields rather than inflation alone as the signal. Baur and Lucey show gold acts as a hedge for stocks and a short-lived safe haven in crashes, a property the team could check in the test period. Caution: in Bartsch et al. (Option 1), no fundamental timing rule significantly beat buy-and-hold after correcting for data snooping, so a weak or negative result here is plausible and still reportable.

**Data.**

- 10-year TIPS yield, daily, from FRED series `DFII10` ([FRED DFII10](https://fred.stlouisfed.org/series/DFII10)).
- Optional: nominal broad US dollar index, daily, FRED series `DTWEXBGS` ([FRED DTWEXBGS](https://fred.stlouisfed.org/series/DTWEXBGS)).

**Effort.** Medium. The rule is simple, but aligning dates across sources, handling holidays and missing values, and timing correctly take care.

**How it meets the requirements.** Yields for day t are published after the close, so use day t's yield to trade on day t+1 at the earliest. Fill missing days only with earlier values, never with later ones. Choose the lookback on the training period. This is a genuinely different technique from the price-based rules.

**Sources.**

- Barsky and Summers (1988), "Gibson's Paradox and the Gold Standard," *Journal of Political Economy* ([NBER working paper](https://www.nber.org/papers/w1680)).
- Erb and Harvey (2013), "The Golden Dilemma," *Financial Analysts Journal* ([NBER working paper](https://www.nber.org/papers/w18706)).
- Baur and Lucey (2010), "Is Gold a Hedge or a Safe Haven? An Analysis of Stocks, Bonds and Gold," *The Financial Review* ([EconPapers record](https://econpapers.repec.org/RePEc:bla:finrev:v:45:y:2010:i:2:p:217-229), [working paper PDF](https://www.tcd.ie/triss/assets/PDFs/iiis/iiisdp198.pdf)).
- Bartsch et al. (2020), as in Option 1.

## Option 5: GLD/GDX pairs trade

**Idea.** GLD holds gold; GDX holds gold-mining stocks, so their prices tend to move together. Estimate a hedge ratio between them, track the spread (GLD minus hedge ratio x GDX), and bet on it returning to its average: buy the spread when it is unusually low, sell it when unusually high, close when it reverts.

**Why it suits GLD.** It is the best-known statistical arbitrage example built on GLD (from Ernest Chan's *Quantitative Trading*). The sources also show its main weakness: the pair cointegrated from 2006 to 2008 and stopped working within about two years of publication. That makes it a good case study for strengths and limitations, but returns may be poor in the test period.

**Data.** GLD and GDX daily closes (GDX starts in May 2006).

**Effort.** Medium to high. It needs cointegration tests, a rolling or fixed hedge ratio, and short positions.

**How it meets the requirements.** Fit the hedge ratio and entry and exit thresholds on the training period, then freeze them (or re-estimate on a rolling window that only uses past data). The returns are market-neutral, so the buy-and-hold comparison shows a very different risk profile; explain this in the report. Shorting cost and availability should be noted as a limitation. Because the project assigns GLD, check with the professor that trading GDX alongside it is acceptable.

**Sources.**

- Chan (2006), "Gold vs. gold-miners: another arbitrage opportunity?" ([blog post](https://epchan.blogspot.com/2006/11/gold-vs-gold-miners-another-arbitrage.html)).
- Gatev, Goetzmann and Rouwenhorst (2006), "Pairs Trading: Performance of a Relative-Value Arbitrage Rule," *Review of Financial Studies* ([EconPapers record](https://econpapers.repec.org/RePEc:oup:rfinst:v:19:y:2006:i:3:p:797-827), [NBER working paper](https://www.nber.org/papers/w7032)).
- QuantRocket, "Is Pairs Trading Still Viable?"; GLD/GDX profitable for about two years after publication, then unprofitable ([blog post](https://www.quantrocket.com/blog/pairs-trading-still-viable)).
- Alpaca, "Statistically Significant Mean Reversion Strategies"; GLD/GDX cointegrated from May 2006 to July 2008 ([article](https://alpaca.markets/learn/statistically-significant-statarb-02), [code on GitHub](https://github.com/leosmigel/analyzingalpha/tree/master/alpaca/statistically-significant)).
- statsmodels cointegration tests: [Engle-Granger `coint`](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.coint.html), [Johansen `coint_johansen`](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.vecm.coint_johansen.html).

## Option 6: Machine learning classifier (neural network)

**Idea.** Predict whether GLD will rise tomorrow from features built on previous days' open, high, low and close (lagged returns, ranges, moving average gaps, recent volatility). Hold GLD when the predicted probability of a rise is above a threshold, otherwise hold cash. Compare a simple baseline (logistic regression) with a neural network (a small multilayer perceptron or an LSTM), and optionally a random forest.

**Why it suits GLD.** This is the professor's second example, and gold-specific deep learning papers exist (a CNN-LSTM model for gold price forecasting). Expectations should be modest: in a large study on S&P 500 stocks, LSTM returns were strong before 2010 but hovered around zero after costs from 2010 on.

**Data.** GLD daily OHLC; optionally the FRED series from Option 4 as extra features.

**Effort.** High. Feature engineering, tuning and validation take most of the time, and the course environment would need `scikit-learn` and possibly `torch` or `tensorflow` added.

**How it meets the requirements.** This is where the train, validation and test split matters most:

- Build every feature from data up to day t only, with the target being the day t+1 return.
- Fit scalers and models on training data; tune on the validation years; touch the test period once.
- Use time-ordered splits, never random shuffling ([scikit-learn `TimeSeriesSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)).
- Fix random seeds so results are reproducible, and report accuracy alongside the trading metrics.

**Sources.**

- Fischer and Krauss (2018), "Deep Learning with Long Short-Term Memory Networks for Financial Market Predictions," *European Journal of Operational Research* ([EconPapers record](https://econpapers.repec.org/RePEc:eee:ejores:v:270:y:2018:i:2:p:654-669), [working paper PDF](https://iwf.rw.fau.de/files/2015/12/11-2017.pdf)).
- Livieris, Pintelas and Pintelas (2020), "A CNN-LSTM Model for Gold Price Time-Series Forecasting," *Neural Computing and Applications* ([DOI](https://doi.org/10.1007/s00521-020-04867-x)).

## Option 7: Seasonal (autumn) effect

**Idea.** Hold GLD only in the calendar months that historically had higher gold returns (in the original study, September and November), and cash otherwise.

**Why it suits GLD.** Baur found September and November were the only months with significantly positive gold returns from 1980 to 2010. Later work reports the effect has since reversed into a winter effect, and Bartsch et al. found no seasonal rule beat buy-and-hold after correcting for data snooping. It is best used as a quick, honest out-of-sample check of a published anomaly rather than as a main strategy.

**Data.** GLD daily or monthly closes only.

**Effort.** Low.

**How it meets the requirements.** Take the months from the paper (fixed in advance) or from the training period only, never from the full sample. Calendar rules have no look-ahead risk beyond that choice.

**Sources.**

- Baur (2013), "The Autumn Effect of Gold," *Research in International Business and Finance* ([IDEAS record](https://ideas.repec.org/a/eee/riibaf/v27y2013i1p1-11.html)).
- Potrykus and Augustynowicz (2024), *International Journal of Management and Economics*; re-tests the autumn effect and reports a shift to a winter effect ([IDEAS record](https://ideas.repec.org/a/vrs/ijomae/v60y2024i3p157-172n1001.html)).
- Bartsch et al. (2020), as in Option 1.

## Research scope and limitations

- **Scope.** Searched for trading strategies tested on gold, commodities or ETFs that a student team could implement on daily GLD data, plus Python tools to build and check them. Searched November 10, 2026.
- **Source types.** Peer-reviewed journal articles (cited through DOI, EconPapers, IDEAS or NBER records), working papers, practitioner research and summaries (AQR, Quantpedia, CXO Advisory, QuantRocket, Alpaca), one practitioner blog (Ernest Chan), official fund and data pages (SPDR Gold Shares, FRED), and open-source GitHub libraries.
- **Link check.** Every link in this file was opened on November 10, 2026 and returned the expected page. SSRN pages block automated access, so SSRN-hosted versions were replaced with DOI, RePEc or publisher links.
- **Depth.** Most papers were read at the abstract or summary level; full texts are often paywalled. Numbers quoted here come from abstracts or from the named summaries, not from the full papers.
- **Not yet tested on GLD.** Much of the evidence comes from spot gold, gold futures or stock indices, not GLD itself. No strategy here has been back-tested by the team yet, so these are candidates, not results.
- **Omissions.** Intraday strategies, options-based strategies and strategies needing paid data were left out as outside the project scope.
