# News as a measure of economic conditions around gold

Source notebook: `studies/news_signals/news_conditions.qmd` (exploration on 2016 to 2024; 2025 to 2026 held out and looked at once). Daily features saved to `data/processed/news_conditions_daily.parquet`.

## Research question

Sentiment mixes what happened to gold with what the economy looks like. Daily news *conditions* (tone, attention to each gold driver, Federal Reserve stance, news regimes) were constructed, and each was examined for the following:

1. **Describe:** does it line up with the GLD move the stories were written about?
2. **Beyond markets:** does it survive same day moves in real yields, the 2 year yield, breakevens, the dollar, the S&P 500 and VIX?
3. **Lead:** does a 5 or 20 day average, known at t, predict the next 5 or 20 days of GLD after momentum and 20 day market changes?

Timing: news with `trade_date = t` is usable from t (publication day + 1), describes the close t-2 to t-1 move, and forward returns run from close t.

## Inputs

| Input | Detail |
|---|---|
| Stories | 49,638 (gold core 10,654; Fed core, data core and macro mentions from CNBC) |
| Gold tone | Logistic head on frozen FinBERT embeddings, fit on 10,570 labeled gold headlines (test macro F1 0.868 vs 0.766 raw FinBERT) |
| Other tone | Raw FinBERT positive minus negative, headline and body |
| Attention | Share of the day's gold stories citing each driver tag (Fed, dollar, geopolitics, inflation, safe haven, equities, data, ...) |
| Markets | `data/raw/market_controls.csv` (FRED DFII10, DGS2, DGS10, T10YIE; Yahoo VIX, DXY, S&P 500) |
| Scaling | Every feature z scored within three source periods (to Mar 2020, Apr 2020 to Sep 2023, Oct 2023 on) |
| Inference | Newey-West t with lags = horizon; Benjamini-Hochberg FDR across each screen |

## Results

**1. News mostly describes the day.**

| Feature | bp of GLD per 1 SD (described day) | t, no controls | t, after markets |
|---|---|---|---|
| Gold tone (head) | 36.6 | 22.1 | 16.8 |
| Gold body tone | 35.2 | 20.4 | 15.2 |
| Fed headline tone | -9.3 | -5.3 | -0.9 |
| Geopolitics attention | 4.2 | 2.5 | 3.1 |
| Inflation attention | 5.0 | 2.9 | 2.6 |
| Safe haven attention | 5.4 | 2.7 | 2.5 |

* Upbeat Fed and economy news goes with gold down days, but that is the same information as yields and the dollar: it vanishes once they are controlled for.
* Markets alone explain 31% of the described GLD move (real yields t = -6.6, dollar t = -11.5).
* Attention to *why* gold moved (geopolitics, inflation, safe haven) adds to markets on the day.

**2. No tone signal leads gold.** Gold tone, macro tone, their shocks, and the part of gold tone not explained by the move (underreaction test) all have |t| below 2 for the next day, 5 days and 20 days.

**3. Slow attention leads weakly.** 20 day averages, with market controls, on 2016 to 2024 and then once on 2025 to 2026:

| Feature (20 day mean) | Target | Dev bp per SD | Dev t | Holdout bp per SD | Holdout t | Robustness (dev) |
|---|---|---|---|---|---|---|
| Dollar attention | f5 | -48.8 | -3.22 | -79.8 | -0.88 | non overlapping t -2.2 to -2.7; 5 of 9 years |
| Data attention | f5 | 62.8 | 2.78 | 128.2 | 1.41 | non overlapping t 2.2 to 2.7; 8 of 9 years; not in Oct 2023 on |
| Equity attention | f5 | 44.6 | 2.77 | 93.6 | 0.98 | non overlapping t 1.8 to 2.3; 6 of 9 years |
| Fed story count | f20 | 173.7 | 2.60 | 424.9 | 3.36 | non overlapping t 1.3 to 2.2; holdout is one cutting cycle |

All four keep their sign out of sample; only the Fed count is significant there, and one episode may drive it.

**4. Regimes describe conditions, not the future.** Clustering the 20 day mean of daily headline embeddings (k = 6, stable across seeds, ARI 0.98 to 1.00, average run 16 days) gives readable states: Fed tightening, Fed caution, rising yields with geopolitics, stimulus (2020 to 2021), Fed policy risk with high real yields, COVID. Gold after each differs a lot in raw terms (COVID +239 bp over 20 days, stimulus -70 bp) but not after market controls (joint p 0.10 for f5, 0.17 for f20). Two of the six are single episodes.

**5. A rules based Fed stance works as a measure but not as a gold signal.** Hawkish minus dovish word counts on Fed stories track the 20 day change in the 2 year yield (corr 0.34, positive in 7 of 9 years) yet add nothing for gold beyond markets (|t| at most 1.0).

## Implications

* Into the walk forward forecasting step: 20 day dollar, data and equity attention, and the 20 day Fed story count, judged against a momentum plus markets baseline.
* Into the market state dashboard: gold tone and driver attention as *descriptive* panels (why gold moved), regimes as a condition label, Fed stance as context.
* Not worth carrying as forecasters: tone features and regime dummies.

## Limitations

* Attention signals are modest (dev t about 2.6 to 3.2) and the holdout is short (about 460 days).
* Fed and macro tiers come only from CNBC; the Oct 2023 to Sep 2024 gold coverage gap lowers tone coverage to 0.77 of days in the last period.
* z scores of the last period use its full mean and standard deviation, including holdout days (units only).
* The gold head still misreads some Fed phrasing ("Gold falls on Fed rate hike prospects" scores +0.15).
