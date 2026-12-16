# A weekly news factor model for gold

Source notebook: `studies/news_signals/news_factor_model.qmd`. Follows `05_news_conditions_findings.md` and `06_news_text_models_findings.md`.

## Research question

APT style: compress each week's news in four domains (gold, Fed, US data, other macro) into a few factors, then (1) explain GLD's weekly move and (2) forecast the next 1 or 4 weeks.

## Design

| Item | Choice |
|---|---|
| Unit | Calendar week (567 weeks, 2016 to Nov 2026) |
| Text factors | Per domain: top PCA components (unsupervised), PLS components against the target (supervised), ridge on all embedding numbers, a small neural network on PCA factors, and 21 hand built tone and attention features |
| Targets | Explain: the week's described GLD move. Forecast: next week's return, vol scaled return, size of move; next 4 weeks' return |
| Validation | Blocked 5 fold CV: 8 week blocks dealt at random to folds (every fold mixes all market regimes), 2 week embargo (4 for 4 week targets), 3 to 5 seeds; settings tuned by an inner blocked CV |
| Clean test | For the one pre-specified forward candidate: fit on 2016 to Nov 2024, test 2025 to 2026 |

## Results

**1. Explaining the week: text nearly matches markets, but it is gold stories describing the move.**

| Inputs | R2 out of sample | Beyond markets |
|---|---|---|
| Six market factors (yields, dollar, S&P, VIX) | 28.7% | |
| 21 named features (tone, attention) | 27.2% | 15.7% |
| Ridge on embeddings | 17.0% | 10.0% |
| PCA factors per domain | 12.6% | 7.7% |
| PLS factors per domain | 12.6% | 4.2% |
| PCA factors into a neural network | 9.3% | 6.7% |

By domain, gold text explains 18.9% to 28.1%; Fed, US data and other macro text about 0%. Without gold tone the named features drop to 1.8%. Macro text does explain part of the macro factors themselves (Fed text: 6.8% of real yield moves, 6.3% of S&P moves, 4.2% of 2 year yield moves).

**2. Forecasting next week: nothing.** Every text model for direction has R2 at or below 0.1% and IC at or below 0.035. For the size of next week's move, recent volatility already gives R2 4.5% (IC 0.20) and text adds nothing. PLS and the neural network overfit (R2 down to -13% and -52%).

**3. Forecasting 4 weeks: four attention features carry a signal.** Dollar attention (negative), US data and equity attention, and Fed story volume (positive), as 4 week averages:

| Test | Raw 4 week return | Vol scaled |
|---|---|---|
| Blocked CV, 2016 to 2026 | IC 0.19 (R2 3.7%) | IC 0.15 (R2 1.5%) |
| Years with positive IC | 9 of 11 | 7 of 11 |
| Fit 2016 to Nov 2024, test 2025 to 2026 (93 weeks) | IC 0.32, HAC t 2.30 | IC 0.40, HAC t 3.06 |

All four keep their sign out of sample; dropping any one leaves holdout IC 0.26 to 0.39.

## Conclusions

* For explaining gold's moves (dashboard, attribution), the gold news domain is enough; macro text adds little directly.
* Learned factors (PCA, PLS, neural networks) do not beat simple named features here; with about 570 weeks, compact hand built factors generalise better.
* The 4 week attention model is the one forward lead. Carry it into the forecasting phase alongside price, flow and macro features, and keep testing it as new weeks arrive.

## Limitations

* The four attention features were chosen on 2016 to 2024, so blocked CV over those years flatters them; the 2025 to 2026 test is clean but short (about 23 independent 4 week windows) and one regime (Fed cuts, strong rally).
* Blocked CV lets the model train on later years to predict earlier ones; that is fine for measuring structure but is not a trading simulation.
* Fed, data and macro tiers come from CNBC only; gold coverage is thinner from Oct 2023.
