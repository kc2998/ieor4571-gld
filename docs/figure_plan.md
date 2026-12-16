# Figure plan (on hold)

Planned figures for the written report, in the style of a research article; none is built yet. Each
figure is a function in `src/gleams/plot/` called from `report/make_figures.py`, so a rerun
of the pipeline rebuilds every figure. ★ marks the core set for the main text; the rest go
in an appendix.

Rule for every model-based figure (B3, B4, C9): fit on training years, show on test years.

## A. The asset

| # | Figure | What it shows |
|---|---|---|
| A1 ★ | GLD price (log scale) and drawdown, 2004 to 2026, bull and bear regimes shaded, key events marked (2008, 2011 peak, 2013 crash, 2020, 2022 rate hikes) | the setting, and why timing is hard |
| A2 ★ | Stylized facts in three panels: return histogram vs a normal, QQ plot, autocorrelation of returns and of absolute returns | fat tails and volatility clustering; why volatility timing has something to work with |
| A3 | EWMA and GARCH forecast vs realized volatility | how good the volatility forecasts are |
| A4 ★ | Rolling one-year sensitivity of GLD to real yields, the dollar, stocks and VIX, as a year by factor heatmap | macro links change over time, which is why fixed macro rules break |
| A5 | Gold/silver ratio with GLD and SLV | the cross-asset motivation for ARIMAX and XGBoost |

## B. News

| # | Figure | What it shows |
|---|---|---|
| B1 | Articles per month by source, 2006 to 2026 | coverage and its gaps |
| B2 ★ | Event study: average GLD path from 5 days before to 10 days after the top 10% news-attention days, with bootstrap bands | whether news leads or follows price |
| B3 ★ | TF-IDF plus L1 logistic regression predicting pivotal days (top detection labels, or moves over 2 standard deviations): the words pushing toward and away, as a diverging bar | which words line up with turning points |
| B4 ★ | Supervised map of articles: PLS or LDA projection of TF-IDF or FinBERT embeddings onto forward return; points colored by forward return, clusters labeled by their top words | themes that separate up and down moves |
| B5 | Mean forward return per embedding cluster with confidence intervals | which themes, if any, carry signal |
| B6 | Topic shares over time (Vanessa's factors) with GLD overlaid | what the news talked about in each regime |
| B7 | Lead-lag cross-correlation of tone and returns | timing of sentiment vs price |
| B8 | Headlines around the 2011 and 2020 peaks, as a table | concrete examples behind B3 and B4 |

## C. Strategies

| # | Figure | What it shows |
|---|---|---|
| C1 ★ | Signal anatomy: one small panel per method, GLD price with the method's weight shaded over the same stretch (e.g. 2020 to 2022) | what each method does, side by side |
| C2 ★ | Risk vs return of every strategy, with the line of buy and hold at lower exposure | whether a strategy beats simply holding less gold |
| C3 ★ | Out of sample Sharpe minus buy and hold, by protocol (`gl.plot.sharpe_vs_buy_and_hold`) | consistency across protocols |
| C4 | Strategy by year heatmap of excess return, walk forward | when each method helps or hurts |
| C5 | Drawdown curves, best of each family vs buy and hold | the drawdown benefit, if any |
| C6 | Parameter sensitivity surfaces (moving average windows, volatility target) and development vs test rank scatter | overfitting made visible |
| C7 | Bootstrap distribution of the Sharpe gap, with SPA p-values | whether any edge is more than luck |
| C8 | Alpha after GLD exposure, per strategy, as a forest plot (`gl.attribution`) | whether any return is new or just exposure |
| C9 ★ | Ensemble weights over time (stacked area) and the ensemble vs its members | what the combination leans on, and how stable it is |
| C10 | Method diagnostics: ARIMA forecast bands, GBDT feature importance, top detection probability vs actual tops | one per method |
