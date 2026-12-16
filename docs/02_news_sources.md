# News sources for gold and macro news

Status: draft, November 16, 2026. Companion to `01_plan_market_state.md` (domains 1 and 2). The feasibility checks live in `02_eda/news/01_news_feasibility.qmd`.

## Summary

No single free source provides full text, specific to gold, for 2015 to 2026, with sentiment already attached. The realistic setup is:

1. **Labels:** Kaggle gold headlines to train and test a gold sentiment scorer.
2. **Volume and tone over time:** GDELT (DOC API timelines for a quick look, BigQuery GKG for full history).
3. **Article text:** Guardian API (full text, free, 1999 to present) plus NYT Archive (headlines and abstracts).
4. **Optional checks:** Alpha Vantage or Polygon/Massive, which come with sentiment built in but have shallow free history.

## Sources compared

| Source | Content | History | Cost / limits | Sentiment included | Gold fit | Macro fit | Verdict |
|---|---|---|---|---|---|---|---|
| Kaggle gold headlines (Sinha and Khandait) | ~10,500 headlines, 9 hand labels | 2000 to 2021, sampled | Free, CC BY-NC-ND | Yes (human labels) | High | None | Use for training and testing scorers |
| GDELT DOC 2.0 API (`gdeltdoc`) | Article lists, volume and tone timelines | Article lists: last 3 months only. Timelines: 2017 onward | Free, no key, 250 articles per query | Tone only | Medium (keyword match) | Medium | Use timelines for a fast first look |
| GDELT GKG on BigQuery | Themes, tone, URLs per article | Feb 2015 onward | Free tier of BigQuery, needs a Google Cloud project | Tone only | Medium | High (theme codes) | Use for full daily history if timelines look promising |
| Guardian Open Platform | Full article text, tags, sections | 1999 onward | Free developer key, 5,000 calls/day | No | Medium (UK tilt, some markets coverage) | High | Main full text source |
| NYT Archive / Article Search | Headline, abstract, lead paragraph, keywords | 1851 onward | Free key, low rate limits (a few calls per minute) | No | Low to medium | High | Second text source for US macro and Fed coverage |
| Alpha Vantage NEWS_SENTIMENT | Articles with sentiment scores, topic tags | Recent years only (check) | Free key, 25 calls/day | Yes | Low (built for tickers) | Medium (topics such as monetary policy) | Optional sanity check |
| Polygon / Massive ticker news | News tagged to GLD with LLM sentiment | Recent years (check) | Free tier limited | Yes | Medium (GLD ticker) | Low | Optional sanity check |
| FNSPID (Hugging Face) | 15.7M news records for S&P 500 companies | 1999 to 2023 | Free | Partial | Low (could filter gold miners such as NEM) | Low | Skip unless miners matter |
| RavenPack via WRDS | Entity and event sentiment, relevance, novelty | 2000 onward | Free if Columbia has it | Yes | High (commodity entities) | High (global macro package) | Best option if available, ask the library |
| NewsAPI.org, yfinance `.news` | Recent headlines | Weeks only | Free tiers | No | n/a | n/a | Not usable for backtests |

Items marked "check" require confirmation in the notebook before use.

## Text scoring methods

| Scorer | What it is | Pros | Cons |
|---|---|---|---|
| Loughran McDonald dictionary | Finance word lists (positive, negative, uncertainty) | Transparent, fast, standard in finance research | Misses context ("gold falls less than feared") |
| TF-IDF + logistic regression trained on Kaggle labels | A gold specific classifier trained by the team | Tuned to gold headlines, cheap | Only as good as 10k sampled headlines |
| FinBERT (`ProsusAI/finbert`) | BERT fine tuned on financial news | Good off the shelf, runs locally | Trained on equities, not gold; slower |
| LLM zero shot | Prompt a model to label direction and topic | Handles nuance, can tag gold vs macro in one pass | Cost, needs care with reproducibility |

Plan: score the Kaggle test split with all four and keep the best one or two. GDELT tone is a fifth, free baseline.

## Sources

- gdeltdoc package and its 3 month article limit: https://pypi.org/project/gdeltdoc/
- GDELT DOC timeline history: https://blog.gdeltproject.org/doc-2-0-updates-1-5-year-searching-and-updated-mobile-interface/
- Guardian Open Platform: https://open-platform.theguardian.com/
- NYT developer APIs: https://developer.nytimes.com/
- Alpha Vantage docs: https://www.alphavantage.co/documentation/
- Polygon / Massive ticker news insights: https://www.massive.com/blog/sentiment-analysis-with-ticker-news-api-insights
- FNSPID: https://arxiv.org/abs/2402.06698
- Loughran McDonald dictionary: https://sraf.nd.edu/loughranmcdonald-master-dictionary/
- FinBERT: https://huggingface.co/ProsusAI/finbert

## Revision history

- 2026-11-16: First draft.
