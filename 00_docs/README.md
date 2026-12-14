# 00_docs

Planning and design notes for the project. Each file is one topic and is numbered in the order it was written.

| File | Contents |
|---|---|
| `01_plan_market_state.md` | Plan for the market state dashboard (gold news, macro, flows, price behavior) and the forecasting work built on it |
| `02_news_sources.md` | News APIs, datasets and sentiment scorers compared, with a recommended setup |
| `03_news_qc_report.md` | QC and preprocessing of All the News 2.0: methods, results and the reason for every main decision |
| `04_news_data_summary.md` | Summary statistics of the news data, 2016 to today: stories per year and outlet, categories, coverage, driver tags |
| `05_news_conditions_findings.md` | News as economic conditions around gold: what news describes, what survives market controls, what leads GLD |
| `06_news_text_models_findings.md` | PLS, ridge and a neural network on news text, walk forward: text describes GLD moves but does not predict them |
| `07_news_factor_model_findings.md` | Weekly APT style news factor model with blocked CV: explaining GLD's week, and a 4 week attention forecast that holds on 2025 to 2026 |
| `08_team_strategy_review.md` | Every teammate strategy so far, rebuilt and scored under one backtest (Jan 2024 to Nov 2026), with example trades and what triggered them |
| `09_top_detection.md` | Supervised GLD top detection (price lead model, top types, FinBERT news head) and the accumulate/offload strategy, walk forward |

Conventions:

- Keep docs in Markdown so they render on GitHub and diff cleanly.
- When a plan changes, edit the doc and note the change in its changelog at the bottom.
- Data source details (series IDs, publication lags) live in the plan until `configs/data.yaml` exists, then move there.
