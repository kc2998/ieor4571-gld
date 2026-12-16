# Documentation

Reference material for GLEAMS and the research notes written during the project. The
reference documents describe the current toolkit. The numbered notes are a dated record,
kept in the order they were written; notes 01 and 02 predate the reorganization and refer
to the former numbered folders (`01_data/`, `02_eda/`, ...), whose new locations are given
in `gleams_plan.md`.

## Reference

| File | Contents |
|---|---|
| `gleams_plan.md` | Design of the toolkit: organizing principle, repository layout, pipeline, signal and portfolio interfaces, relocation of former files |
| `parameters.md` | Every setting of every signal, portfolio, evaluation protocol and command, with defaults and effects |
| `figure_plan.md` | Planned figures for the written report (not yet built) |
| `SETUP.md` | Installation, data placement, rebuilding inputs, API keys |
| `CONTRIBUTING.md` | Branches, where new code belongs, colours, commit authorship |
| `figures/` | README figures and `make_readme_figures.py`, which draws them |

## Research notes

| File | Contents |
|---|---|
| `01_plan_market_state.md` | Initial plan for a market state dashboard and the forecasting work built on it |
| `02_news_sources.md` | Comparison of news APIs, datasets and sentiment scorers |
| `03_news_qc_report.md` | Quality control and preprocessing of All the News 2.0 |
| `04_news_data_summary.md` | Summary statistics of the news corpus, 2016 onward |
| `05_news_conditions_findings.md` | News coverage as a measure of economic conditions around gold |
| `06_news_text_models_findings.md` | Partial least squares, ridge and neural network models of news text, evaluated walk forward |
| `07_news_factor_model_findings.md` | Weekly news factor model with blocked cross validation |
| `08_team_strategy_review.md` | Every team strategy rebuilt under one backtest, January 2024 to November 2026 |
| `09_top_detection.md` | Supervised detection of GLD tops and the accumulate and offload strategy |
| `10_unified_benchmark.md` | The first unified benchmark: motivation, protocols, checks and initial results |

Documents are written in Markdown. When a plan changes, the document is edited and the
change is recorded at its end.
