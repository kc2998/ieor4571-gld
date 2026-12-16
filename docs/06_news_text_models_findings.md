# Models of GLD returns from news text

Source notebook: `studies/news_signals/news_text_models.qmd`. Follows `05_news_conditions_findings.md`.

## Research question

Instead of hand built features, can a model learn from the text itself (FinBERT embeddings or TF-IDF words) what moves GLD? Models: PLS, ridge, and a small neural network (one hidden layer of 64 units), compared with a market baseline.

## Design

| Item | Choice |
|---|---|
| Inputs | Daily mean FinBERT embedding of gold headlines (`XG`), of gold and macro headlines (`XH`), of their bodies (`XB`); TF-IDF of the day's headlines (`DOC`); 20 day versions (`XG20`, `DOC20`) |
| Targets | `r_desc` (move the news describes), `r_next`, `f5`, `f20` (forward, tradable) |
| Evaluation | Walk forward: each year 2018 to 2024 predicted from earlier years only; overlap purged; settings tuned inside training years; TF-IDF vocabulary fit inside each fold |
| Holdout | 2025 to 2026, one look at the only forward candidate |
| Scores | Out of sample R2 vs the training mean, IC (correlation), hit rate, Newey-West t |

## Results

**1. Text describes the day almost as well as markets.**

| Input and model | Target | R2 oos | IC | Hit |
|---|---|---|---|---|
| Markets (baseline) | described move | 19.5% | 0.49 | 69% |
| TF-IDF headlines, ridge | described move | 17.7% | 0.43 | 67% |
| Gold headline embeddings, neural network | described move | 15.9% | 0.40 | 66% |
| Gold headline embeddings, ridge | described move | 13.2% | 0.36 | 65% |
| Gold headline embeddings, PLS | described move | 8.2% | 0.29 | 63% |
| Gold and macro headlines, best model | described move | 1.8% | 0.16 | 56% |

Only gold headlines carry the signal; mixing in macro stories or using bodies dilutes it.

**2. Text adds to markets on the day.** On the part of the move markets do not explain, text reaches R2 6.3% to 9.0% (neural network on gold headlines best). The describe model's top words are the textbook drivers: "yields rise", "stronger dollar" on down days; "yields fall", "dollar slips", "safe" on up days.

**3. Text does not predict.** For the next day and the next 5 days, every input and model has R2 between -14% and +0.1%, IC between -0.04 and 0.05, hit rate 48% to 53%.

**4. The one in sample forward lead fails the holdout.** 20 days of headlines as TF-IDF with ridge reached R2 2.6% on `f20` (IC 0.13, positive in 6 of 7 years) but HAC t only 1.7. Its words mix reversal language ("gold drops", "worst month" before rebounds) with calendar and era words. On 2025 to 2026 its IC is 0.01 (`f5`) and -0.05 (`f20`).

## Conclusions

* Use text for the *descriptive* market state (why gold moved today), where it is strong and adds to prices.
* Do not expect a daily forecasting edge from headline text with any of these models; ridge beats PLS here, and a small neural network helps only for the strong describing signal.
* Fine tuning FinBERT end to end on daily returns is not recommended (about 2,000 noisy targets for 110 million parameters). Better uses: a sharper "why gold moved" reader, or intraday targets with timestamped stories.
