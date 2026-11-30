# Plan: market state dashboard and forecasting

Status: draft, November 16, 2026

## 1. Goal

Build a daily picture of the gold market's "circumstance" from four domains, then test whether that picture helps forecast GLD.

| # | Domain | Question it answers |
|---|---|---|
| 1 | Gold news | What is the market saying about gold, and how loudly? |
| 2 | Macro conditions and macro news | Is the environment good or bad for holding gold? |
| 3 | Flows and liquidity | Who is buying or selling, and how much? |
| 8 | Price behavior and calendar | What is price already doing, and is today a special day? |

Domain 8 doubles as the baseline. Any news or flow signal has to add something beyond trend and momentum, which GLD already exhibits.

The core idea is the **interplay** between domains, not each one alone. For example:

- Bullish gold news with ETF inflows means the story is backed by money.
- Bullish gold news with ETF outflows means the story is not being acted on.
- Macro turning gold friendly while price is still in a downtrend could be an early turn.

## 2. Overall design

```text
 raw data (01_data/raw)
   │
   ├── gold news ──────┐
   ├── macro + Fed text ┼──► daily feature table (aligned by availability date)
   ├── flows/liquidity ─┤
   └── price/calendar ──┘
                         │
                         ├──► market state: domain scores + combined state (dashboard)
                         │
                         └──► forecasting: next 5 and 20 day GLD return / direction
                                  │
                                  └──► strategy + backtest (05_backtest), compared with buy and hold
```

Sample period: 2015 to 2026, which matches `01_data/raw/GLD_daily_2015_2026.csv` and the start of GDELT 2.0 (February 2015).

## 3. Domain plans

Each domain lists the sources, the features to build, and the first EDA question. "Available" means the first day we could have known the value, which is what the feature table must use.

### Domain 1: Gold news

**Sources**

| Source | What it gives | Coverage | Access |
|---|---|---|---|
| Sinha and Khandait gold headlines (Kaggle / Hugging Face) | ~10,500 hand labeled headlines (price direction, past vs future, asset comparison) | 2000 to 2021, sampled | Free, CC BY-NC-ND |
| GDELT 2.0 (GKG and DOC API) | Article counts, tone and themes, with URLs | 2015 to present, every 15 min | Free, BigQuery or `gdeltPyR` |
| RavenPack via WRDS | Entity and event sentiment, relevance, novelty | 2000s to present | Check Columbia WRDS access |

**Approach**

1. Train a headline classifier on the Kaggle set (start with TF-IDF + logistic regression, then try FinBERT if time allows).
2. Pull gold related articles from GDELT (keyword and theme filter), and score their headlines with the classifier.
3. Aggregate to one row per day.

**Features**

- `gold_sent`: (positive − negative) / (positive + negative) per day, then a 5 day average.
- `gold_attention`: article count as a z score against the trailing 1 year.
- `gold_sent_x_attention`: sentiment weighted by attention.
- `gold_forward_share`: share of headlines about future prices (versus describing past moves). Headlines that only describe yesterday's move are likely to be noise.

**First EDA question:** Does gold news sentiment lead GLD returns, or just describe them? Compare correlation with same day returns and with next 5 day returns, after controlling for lagged returns.

### Domain 2: Macro conditions and macro news

**Market data (FRED, daily, available next morning)**

| Series | FRED ID | Expected sign for gold |
|---|---|---|
| 10y real yield (TIPS) | `DFII10` | − |
| 10y breakeven inflation | `T10YIE` | + |
| Broad trade weighted dollar | `DTWEXBGS` | − |
| 2y Treasury yield (proxy for policy expectations) | `DGS2` | − |
| VIX | `VIXCLS` | + in stress |
| Gold volatility (GVZ) | `GVZCLS` | context |

**News based indices**

| Index | Source | Frequency |
|---|---|---|
| Economic Policy Uncertainty (Baker, Bloom, Davis) | FRED `USEPUINDXD` | Daily |
| Geopolitical Risk (Caldara, Iacoviello) | matteoiacoviello.com/gpr.htm | Monthly, plus a daily AI GPR series |

**Fed text**

- FOMC statements and minutes from federalreserve.gov (about 8 meetings a year, minutes three weeks later).
- Build a hawkish/dovish score per statement. Start with a word list (for example counts of "inflation", "tightening", "accommodative"), then compare with an LLM or FinBERT score.
- Also build an `fomc_day` flag from the meeting calendar.

**Features**

- Changes over 1, 5 and 20 days for each market series (levels are highly persistent and mostly reflect the trend).
- EPU and GPR as 30 day averages, z scored.
- `fed_tone`: latest statement score, held constant until the next meeting.
- `macro_score`: equal weighted average of sign adjusted z scores (see the toy example in section 4).

**First EDA question:** How stable is the gold vs real yield link? Compute a rolling 1 year correlation and beta. The link is widely reported to have weakened after 2022, so expect to see that and record when it happened.

### Domain 3: Flows and liquidity (who is buying or selling)

| Signal | Source | Frequency | Available |
|---|---|---|---|
| GLD volume and dollar volume | Existing GLD file / yfinance | Daily | Same day close |
| GLD tonnes held (creations and redemptions) | SPDR Gold Shares historical archive | Daily | Next day |
| Global gold ETF flows by region | World Gold Council Goldhub | Monthly | ~1 week after month end |
| Central bank purchases | WGC monthly central bank statistics | Monthly | ~2 months lag |
| Gold demand trends (jewelry, bars, coins) | WGC Gold Demand Trends | Quarterly | ~1 month after quarter |
| Managed money net position (optional, domain 4) | CFTC disaggregated COT | Weekly | Tuesday data, released Friday |

COT is listed as optional because it was not one of the four chosen domains, but it is the most direct "who" signal for the futures market and is cheap to add.

**Features**

- `gld_flow_5d`: change in GLD tonnes over 5 days, as a percent of holdings. Positive means new money entering.
- `volume_z`: GLD dollar volume z score. A spike in volume on a down day reads differently from one on an up day, so also build `volume_z × sign(return)`.
- `amihud`: |return| / dollar volume, a standard illiquidity measure. Higher means each dollar traded moves price more.
- `cb_buying_12m`: trailing 12 month central bank net purchases, stepped forward with its publication lag.
- `mm_net_pct_oi` (optional): managed money net long as a share of open interest, plus its 3 year percentile.

**First EDA question:** Do GLD creations follow price (performance chasing) or lead it? Cross correlate `gld_flow_5d` with past and future 5 day returns.

### Domain 8: Price behavior and calendar

**Features**

- Trend: price vs 50 and 200 day moving averages, 12 month return sign (ties to Options 1 and 2 in `local/strategy-options.md`).
- Mean reversion: 5 day return, RSI(14).
- Volatility: 20 day realized volatility, and its ratio to GVZ.
- Calendar: `fomc_day`, `cpi_day`, `nfp_day`, month of year (Indian festival season, Chinese New Year).

**Role:** These are the baseline features. Every model is fit twice, with and without domains 1 to 3, and the gain from adding them is the main result.

## 4. Market state: putting the domains together

### Domain scores

For each domain, turn each feature into a z score against its own trailing 252 day history (past data only). Flip signs so positive always means good for gold. Then average within the domain.

**Toy example (one day):**

| Domain | Inputs (sign adjusted z) | Domain score |
|---|---|---|
| Gold news | sentiment +0.6, attention +1.4 | (0.6 + 1.4) / 2 = +1.0 |
| Macro | real yield 5d change +1.2 (yield fell), dollar +0.4, EPU +0.8 | (1.2 + 0.4 + 0.8) / 3 = +0.8 |
| Flows | GLD flow −0.9, volume on down days −0.3 | (−0.9 − 0.3) / 2 = −0.6 |
| Price | trend +0.5 | +0.5 |

Reading: news and macro are supportive, but money is leaving GLD. That disagreement is the kind of state the interplay idea is meant to flag.

### State labels

Start with simple, explainable labels on a 3 × 2 grid:

| | Flows positive | Flows negative |
|---|---|---|
| News + macro positive | **Confirmed bull** | **Unbacked story** |
| News + macro mixed | Quiet accumulation | Drift |
| News + macro negative | **Contrarian buying** | **Confirmed bear** |

Then compare with data driven regimes (k means on the domain scores, or a 2 to 3 state hidden Markov model on returns and volatility). If the simple grid and the clusters agree, that is a useful check.

### Dashboard (first version)

One page, refreshed from `01_data/processed/`:

1. GLD price with the state label as a background color.
2. The four domain scores as lines over time.
3. A table of rolling correlations: each feature vs same day and next 5 day returns, split by regime (2015 to 2018, 2019 to 2021, 2022 onward).
4. Latest values of every input, with "as of" dates so stale monthly data is visible.

Format: a Quarto page in `02_eda/market/` first; it can become a separate dashboard later.

## 5. Forecasting

**Targets**

- Main: sign of the next 5 day GLD return (classification).
- Secondary: next 20 day return (regression), and next 20 day realized volatility (useful for position sizing).

**Models, in order**

1. Baseline: momentum rule only (domain 8).
2. Logistic regression on domain scores (easy to interpret).
3. Logistic regression on state labels plus domain scores (tests the interplay directly).
4. Gradient boosting on all features (captures interactions automatically; check that its gains are not driven by one leaky feature).

**Validation**

- Walk forward: train on an expanding window, refit yearly, predict the next year. First test year 2019.
- Report accuracy, log loss and the backtest of a simple rule (long when P(up) > 0.55, else cash) against buy and hold, using the shared metrics in `local/strategy-options.md`.
- Ablation table: baseline, + news, + macro, + flows, all. This is the headline result.

## 6. Data alignment rules

These are where most bugs will come from, so they apply to every source:

1. Every raw series gets an `available_date` column: the first trading day the value could have been used.
2. Features use only rows with `available_date ≤ t`. Signals from day t are traded at day t+1 (matches the existing project rule).
3. News published after 4pm ET counts toward the next trading day.
4. Monthly and quarterly series are forward filled from their release date, not their reference date (for example central bank data for March counts from its release in May).
5. Use ALFRED vintages for any macro release that gets revised (CPI, payrolls), or stick to market data that is never revised.

| Source | Reference date | Available date |
|---|---|---|
| FRED daily market series | Day t | t + 1 |
| GLD price and volume | Day t | t (close) |
| GLD tonnes | Day t | t + 1 |
| COT | Tuesday | Following Friday (trade Monday) |
| WGC ETF flows | Month end | ~7 days later |
| WGC central bank data | Month end | ~2 months later |
| FOMC statement | Meeting day, 2pm ET | Same day (trade next day) |
| FOMC minutes | Meeting day | ~3 weeks later |
| GPR monthly | Month | Early next month |

## 7. Phases

| Phase | Work | Output | Repo location |
|---|---|---|---|
| 0 | Confirm scope with professor (external data allowed? GLD only?) and check WRDS RavenPack access | Notes | `00_docs/` |
| 1 | Data loaders: FRED, GPR, SPDR GLD tonnes, WGC files, COT, FOMC calendar | Raw files + loader functions | `01_data/`, `src/gold/data/` |
| 2 | Aligned daily feature table with `available_date` logic and tests | `processed/features_daily.parquet` | `src/gold/features/`, `tests/` |
| 3 | EDA per domain (the "first EDA question" for each) | One `.qmd` per domain | `02_eda/market/`, `02_eda/technical/` |
| 4 | Gold news classifier and GDELT pipeline | Daily news features | `03_features/`, `src/gold/features/news.py` |
| 5 | Domain scores, state labels, dashboard v1 | Quarto dashboard | `02_eda/market/` |
| 6 | Forecasting models with walk forward validation and ablation | Results tables | `04_models/ml/`, `06_evaluation/` |
| 7 | Strategy backtest and report | Equity curves, writeup | `05_backtest/`, `07_report/` |

Phases 1 to 3 for macro, flows and price can start right away. News (phase 4) takes the longest, so it should start in parallel.

Suggested split for a team of four: one person per domain for phases 1 to 3, then everyone on phases 5 to 7.

## 8. Proposed modules

```text
src/gold/data/
    fred.py          # FRED series with available_date
    gpr.py           # Caldara and Iacoviello GPR
    spdr.py          # GLD tonnes held
    wgc.py           # WGC ETF flows and central bank files (manual download)
    cftc.py          # COT (optional)
    fomc.py          # meeting calendar, statements
    gdelt.py         # gold news pull
    align.py         # merge everything on available_date
src/gold/features/
    macro.py
    flows.py
    news.py
    technical.py
    state.py         # domain scores and state labels
```

## 9. Open questions

- Does the professor allow external data beyond prices? The strategy options doc assumes FRED is fine.
- Trade GLD only, or also gold futures? GLD keeps it simple and matches the existing data.
- Is RavenPack on Columbia's WRDS? If yes, it can replace or check the GDELT pipeline.
- Do we need a FRED API key, or is direct CSV download enough? (A key goes in `.env`.)
- WGC data needs a free Goldhub login and manual download; decide who owns refreshing it.

## 10. Sources

- Sinha and Khandait, "Impact of News on the Commodity Market: Dataset and Results": https://arxiv.org/abs/2009.04202
- Gold headline dataset (Hugging Face mirror): https://huggingface.co/datasets/SaguaroCapital/sentiment-analysis-in-commodity-market-gold
- GDELT Project: https://www.gdeltproject.org/ and `gdeltPyR`: https://pypi.org/project/gdelt/
- RavenPack on WRDS: https://wrds-www.wharton.upenn.edu/
- Economic Policy Uncertainty, daily (FRED): https://fred.stlouisfed.org/series/USEPUINDXD
- Geopolitical Risk Index: https://www.matteoiacoviello.com/gpr.htm and AI GPR: https://www.matteoiacoviello.com/ai_gpr.html
- FOMC calendars, statements and minutes: https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
- FOMC historical materials: https://www.federalreserve.gov/monetarypolicy/fomc_historical.htm
- GVZ (FRED): https://fred.stlouisfed.org/series/GVZCLS
- World Gold Council Goldhub data: https://www.gold.org/goldhub/data
- SPDR Gold Shares (GLD holdings archive): https://www.spdrgoldshares.com/usa/gld/
- CFTC Commitments of Traders: https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm
- ALFRED (vintage data): https://alfred.stlouisfed.org/

## Changelog

- 2026-11-16: First draft covering domains 1, 2, 3 and 8.
