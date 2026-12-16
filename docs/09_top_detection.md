# 09 Top detection and the accumulate/offload strategy

Kevin's strategy idea: accumulate GLD while the 21-week SMA is below the 50-week SMA (oversold), and offload near tops. This doc covers the supervised top models that decide when to offload, and what each one adds. Every number below comes from `studies/top_detection/run_top_detection.py` (full settings).

## Run it

```bash
uv run python src/gleams/data/sources/download_gld_daily.py                      # once: daily GLD from Nov 2004
uv run python studies/top_detection/run_top_detection.py       # about 1 minute; --quick for a smoke test
```

Inputs: `data/raw/GLD_daily_2004_2026_yfinance.csv`, `data/processed/{atn_articles, news_2020_2026_articles}.parquet`, `data/processed/finbert/headlines_{emb.npy, scores.parquet}`.
Outputs: `results/top_detection/*.csv` (gitignored) and `report/figures/top_detection/top_model_strategy.png`.

## Code

| File | What it does |
|---|---|
| `src/gleams/topmodel/data.py` | Daily GLD, Friday weekly bars, zigzag tops and bottoms, rally episodes (CV groups) |
| `src/gleams/topmodel/features.py` | 41 weekly features: stretch, momentum and its fade, RSI, volatility, volume (incl. new highs on fading volume), up-week streaks, weekly candle |
| `src/gleams/topmodel/labels.py` | Tops at 5% zigzag with a type (blow-off, rally, bear bounce), lead labels, candidate weeks |
| `src/gleams/topmodel/bayes.py` | Bayesian logistic regression, Laplace posterior |
| `src/gleams/topmodel/selection.py` | Stability selection inside a training fold |
| `src/gleams/topmodel/cv.py` | Grouped, purged 5-fold CV over episodes; held-out top metrics; time-shift null |
| `src/gleams/topmodel/news.py` | Weekly FinBERT headline embeddings and the contrastive news head |
| `src/gleams/topmodel/strategy.py` | Walk-forward signals and the weekly backtest |

## Setup in one paragraph

A **top** is a zigzag high followed by a fall of at least 5% (69 since Oct 2006). The model's job is the **lead label**: flag the 2 weeks *before* each top. Only **candidate weeks** (within 6% of the 13-week high) are scored, so the model must tell a top from a rally that keeps going. **CV** deals whole rally episodes into 5 folds, purges 3 weeks around each held-out block, and repeats over 5 random deals. Feature choice happens **inside each training fold** (stability selection: 60 episode bootstraps of an L1 logistic, keep features picked in at least 60% with one sign), followed by a **Bayesian logistic** fit.

Example of a lead week: GLD up 9% in 4 weeks, the spread jumping this week, volume twice its 26-week average. Two weeks later it tops and falls 10%.

## Top types

K-means on each top's shape (26-week run-up, 4-week speed, volume, spread, volatility):

| Type | n | Profile |
|---|---|---|
| blow-off | 16 | 26w run-up about 35%, fast 4-week move, volume about 1.4x normal, spread about 10% |
| rally | 34 | ordinary uptrend high, run-up about 16% |
| bear bounce | 19 | lower high inside a downtrend, spread below zero |

## Held-out detection, 2006-2026

| Model | PR-AUC (base rate) | Tops flagged | Lead | False signal weeks/yr | Shift null |
|---|---|---|---|---|---|
| All tops | 0.346 (0.137) | 48% of 69 | 2.6 wk | 1.5 | p < 0.025 |
| **Blow-off tops** | **0.496 (0.032)** | **66% of 16** | 1.9 wk | 0.3 | |
| Tops before a 10%+ fall | 0.159 (0.061) | 30% of 29 | 1.8 wk | 1.6 | |

Features the folds keep (share of fold fits):
- all tops: 4-week return 96%, spread change this week 84%, 13-week return 72%, volatility 72%, RSI vs its 8-week high 72%
- blow-off: 4-week return 100%, distance above the 50w SMA 92%, consecutive up weeks 84%, spread change 80%, volume spike this week 68%
- 10%+ tops: 4-week return 96%, RSI vs its 8-week high 68%, volume spike 60%, distance from the 52w high 56%, new high on fading volume 52%

Rally tops alone are close to unpredictable (tested separately; PR-AUC 0.15 vs 0.08 base).

## News, 2016-2026

The news head: weekly mean FinBERT headline embedding (gold articles), PCA to 16 components, L2 logistic, fit inside each training fold.

| Model (same weeks) | PR-AUC (base 0.12) | Tops flagged (of 32) |
|---|---|---|
| Price lead model | 0.302 | 43% |
| News head alone | 0.268 | 48% |
| **Rank average of the two** | **0.325** | 45% |

The average beats price alone in every deal. Shifting the news scores out of time with the tops drops it well below the real value (p = 0.012), so the news adds real information. Headlines beat article bodies, and 16 components beat 8 or 32.

**Pre-top vs post-top head** (descriptive only): weeks just before a top vs weeks just after are separable with held-out ROC-AUC 0.75. The most "pre-top" headlines are records and safe-haven rushes ("Spot gold hits record high", "Gold shatters $4,000 milestone… investors rush to safety"). The most "post-top" ones are miner cutbacks (writedowns, closures, lower output). Post-top news partly reports the fall itself, so this head is not used for trading. See `pre_vs_post_headlines.csv`.

## News refinement (Dec 7): what was tried on top of the frozen head

All scored on the same task (lead weeks vs all other candidate weeks, 2016-2026, 5 deals). The frozen weekly headline head (PR-AUC 0.268) stayed best.

| Variant | PR-AUC | Verdict |
|---|---|---|
| Train against weeks where the rally continued (+3% before -5%) instead of all candidates | 0.242 | cleaner contrast, but fewer negatives to learn from |
| Score each article, then average per week | 0.238 | single articles are noisy |
| Core gold articles only | 0.213 | too few articles per week |
| 2-week and 4-week rolling embeddings | 0.211, 0.221 | blurs the signal |
| Article bodies (8 PCs, 1 or 2 weeks) | 0.181, 0.187 | more noise than signal |
| Narrative shift features (novelty, herding, attention, tone) | 0.177 | weak alone; with the head, fewer false alarms (1.95 vs 2.27 /yr) but no PR-AUC gain |
| Type-specific news heads | below the pooled head | too few tops per type |

Where news helps most: the **pooled** news head rank-averaged with the **blow-off** price model raises blow-off detection from PR-AUC 0.30 to 0.35 and hits from 44% to 64% (2016-2026). Rally tops gain little; bear-market bounce tops (4 since 2016) are not learnable.

Tried and dropped: fine-tuning FinBERT on the lead contrast (top 4 layers, fold by fold) scored PR-AUC 0.241 against 0.288 for the frozen head on the same folds, and added nothing in the rank average (0.339 vs 0.340).

## Custom news representations (Dec 7): built from the math up

Same task and CV. None beat the frozen weekly headline head (0.268), but they explain where the news signal comes from.

| Method | Idea | PR-AUC |
|---|---|---|
| Remove same-week price moves from the embedding (regress each dimension on 1, 4, 13 week returns inside the fold) | keep only news that is not a description of the rally | 0.18 |
| Local centering (each week minus its trailing 52-week mean) | what is unusual now, not which era it is | 0.24 |
| Shrinkage LDA, PLS-DA, contrastive PCA, nearest centroid instead of PCA + logistic | supervised directions instead of high-variance ones | 0.21 to 0.26 |
| Continuous target: size of the next 4 weeks' drawdown (PLS, ridge) | use more of the label information | 0.13 to 0.19 |
| Weighted log-odds vocabulary with an informative Dirichlet prior (Monroe et al. 2008), fit inside the fold | interpretable word weights | 0.21 |
| Attention multiple-instance model over a week's articles | learn which articles matter | 0.20 |
| Concept features: shock vs routine share, records, safety/rush, fear; label-free embedding axes | generalize across events instead of memorizing them | 0.17 to 0.19 (shock/routine ratio alone: AUC 0.65) |
| News head trained only on stretched weeks (hard negatives), averaged with price | news as a tiebreaker where price is ambiguous | 0.333 with price vs 0.325 (within noise) |

What this shows:
- About two thirds of the news edge over the base rate is the news describing the rally. With price moves removed, PR-AUC falls from 0.27 to 0.18; the base rate is 0.12.
- The pre-top vocabulary is an outside shock plus a safe-haven rush (brexit, pandemic, virus, stimulus, Greenland, record, safety, rush, fears, first time). Rallies that continue are routine macro (data, Fed, jobs data, inflation data, ECB). Learned models memorize the event names, which do not repeat.
- The binding constraint is sample size (54 lead weeks, 32 tops since 2016), not the method. More history: `src/gleams/data/sources/collect_news_history.py` adds 2006 to 2015 (Reuters daily gold reports from the Wayback Machine plus hand-labelled gold headlines). The labelled headlines alone (about 8 a week) gave no top signal (PR-AUC 0.16 vs a 0.165 base rate); the Reuters reports are still to be tested.

## A purpose-built news framework (Dec 7): design, math and result

Design: supervise from prices where top labels are scarce, stop the model from winning by memorizing one event, and let news act where price is ambiguous. All parts fit inside the training fold; same evaluation as above.

| Part | Math | Best PR-AUC (base 0.12) |
|---|---|---|
| F1 Dense exhaustion label | every near-high week labelled stall (-4% before +3% within 6 weeks) or continue: 97 + 245 labelled weeks vs 54 lead weeks | 0.17 (0.20 as union with lead) |
| F2 Episode-invariant Fisher direction | per-episode class gaps d_e; dbar = mean_e d_e; S_ep = mean_e (d_e - dbar)(d_e - dbar)^T; w = (S_w + lam S_ep + gam I)^-1 dbar | 0.248 at lam = 0, falling as lam grows (0.16 at lam = 16) |
| F3 Analog kernel density ratio | s(u) = log sum_pos exp(cos(u,u_i)/h) - log sum_neg exp(cos(u,u_j)/h), episode-balanced option | 0.22 (wide kernels best) |
| F3 Narrative drift | cosine distance of this week's news from the rally's first 4 weeks | 0.14 |
| F4 Price-news fusion | Bayesian logistic on stability-selected price features + price-orthogonal news (inner out-of-fold) + news x stretch + shock/routine ratio | **0.332** vs 0.325 for the current rank average (within noise) |
| F5 Narrative exhaustion | shock share, attention, tone and record share minus their 8-week max | 0.10 alone; lowers the fused model |

What the framework established:
- The pre-top news signal is not one direction shared across episodes: penalizing directions that episodes disagree on removes it. Different tops come with different stories.
- News before small pullbacks is not the news before tops, so dense price labels dilute the contrast.
- Nonlinear analogs do worse than a single linear direction on this representation; the weekly mean FinBERT headline embedding is the ceiling, not the head on top of it.
- Price plus news plateaus at PR-AUC 0.33 (2.7 times the base rate) whatever the fusion. The current rank average stays in the code; the joint model is within its noise.
- What can move the ceiling: more labelled history (Reuters gold coverage 2006-2015 would roughly double the tops), new information that is not a description of price (positioning, ETF flows). Fine-tuning the text encoder on this contrast did not help (0.241 vs 0.288 for the frozen head).

## Strategy (walk-forward: each year's model sees only tops known 13 weeks before the year starts)

Rule: neutral 100%; sell 25% per sell week (spread above 12%, or the 10%+ top model at or above the 90th percentile of its own past scores); buy straight back to 100% on a new 4-week closing high; +5% a week while the 21w SMA is below the 50w SMA (accumulate); otherwise drift toward 100% at 5% a week; 5 bp per change.

| From | Strategy | CAGR | Sharpe | Max DD |
|---|---|---|---|---|
| 2011 | buy and hold | 6.0% | 0.45 | -44.7% |
| 2011 | spread rule | 6.4% | 0.49 | -44.7% |
| 2011 | **spread rule + top model** | **7.0%** | **0.56** | **-33.8%** |
| 2016 | buy and hold | 11.9% | 0.80 | -27.1% |
| 2016 | spread rule | 12.5% | 0.91 | -19.8% |
| 2016 | **spread rule + top model** | 11.4% | **0.92** | **-17.4%** |
| 2018 | buy and hold | 12.5% | 0.82 | -27.1% |
| 2018 | spread rule | 13.2% | 0.96 | -19.8% |
| 2018 | **spread rule + top model** | 12.8% | **0.99** | **-17.4%** |

The top model is the first rule to reduce the 2013-15 bear market drawdown, and it raises Sharpe in all three windows. In the 2016+ bull market it gives up a little return for a smaller drawdown.

## Tried and dropped (not in the code)

| Idea | Why it was dropped |
|---|---|
| Forward label "8% fall within 8-13 weeks" on all weeks | Rewarded bear-market weeks; among near-high weeks, price features had no held-out skill |
| Macro features (real yields, dollar, VIX, S&P, gold/silver ratio) | Helped the forward label slightly (2016+ only, p about 0.1); added nothing to the supervised lead model |
| Headline keyword features (records, streaks, forecast changes) | Momentum signals, not top signals; no held-out gain |
| More volume/momentum features (OBV slope, MACD histogram, Bollinger extension, ATR ratio, price-volume correlation, 26w RSI divergence) | Strong one by one for blow-offs, but adding all of them lowered the all-tops model; only up-week streaks and new highs on fading volume were kept |
| Gradient boosted trees | No better than the Bayesian logistic, harder to read |
| Stacking news inside the Bayesian model | Worse than a simple rank average |
| Selling on every 5% top signal, or on the price + news ensemble | Better detection, but whipsaw in bull markets cost more than it saved |

## Open questions

- Longer macro history (silver, dollar, real yields back to 2005) to retest the macro signals with more episodes.
- A bear filter on the accumulate side (pause buying while the 50w SMA is falling).
