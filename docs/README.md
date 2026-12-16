# docs

Design notes and findings. The numbered files were written in this order during the
project; files 01 and 02 predate the GLEAMS reorganization and mention the old numbered
folders (`01_data/`, `02_eda/`, ...), which map to the new layout as listed in
`gleams_plan.md` (section 3).

| File | Contents |
|---|---|
| `gleams_plan.md` | The GLEAMS toolkit: layout, pipeline, interface, ensembles, what moved where |
| `parameters.md` | Every setting of every signal, portfolio, evaluation and command, with defaults |
| `figure_plan.md` | Planned report figures (on hold) |
| `01_plan_market_state.md` | Plan for the market state dashboard and the forecasting work built on it |
| `02_news_sources.md` | News APIs, datasets and sentiment scorers compared, with a recommended setup |
| `03_news_qc_report.md` | QC and preprocessing of All the News 2.0 |
| `04_news_data_summary.md` | Summary statistics of the news data, 2016 to today |
| `05_news_conditions_findings.md` | News as economic conditions around gold |
| `06_news_text_models_findings.md` | PLS, ridge and a neural network on news text, walk forward |
| `07_news_factor_model_findings.md` | Weekly news factor model with blocked CV |
| `08_team_strategy_review.md` | Every teammate strategy rebuilt under one backtest (Jan 2024 to Nov 2026) |
| `09_top_detection.md` | Supervised GLD top detection and the accumulate/offload strategy |
| `10_unified_benchmark.md` | The first unified benchmark: why, protocols, checks, first results |

Conventions: Markdown only; when a plan changes, edit the doc and note the change at the bottom.
