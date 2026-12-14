# 00_docs

Planning and design notes for the project. Each file is one topic and is numbered in the order it was written.

| File | Contents |
|---|---|
| `01_plan_market_state.md` | Plan for the market state dashboard (gold news, macro, flows, price behavior) and the forecasting work built on it |
| `02_news_sources.md` | News APIs, datasets and sentiment scorers compared, with a recommended setup |
| `03_news_qc_report.md` | QC and preprocessing of All the News 2.0: methods, results and the reason for every main decision |
| `04_news_data_summary.md` | Summary statistics of the news data, 2016 to today: stories per year and outlet, categories, coverage, driver tags |

Conventions:

- Keep docs in Markdown so they render on GitHub and diff cleanly.
- When a plan changes, edit the doc and note the change in its changelog at the bottom.
- Data source details (series IDs, publication lags) live in the plan until `configs/data.yaml` exists, then move there.
