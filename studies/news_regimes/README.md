# News regimes and headline event rules

Owner: Vanessa Zhong

Question: Do headline topic shares (Fed, dollar, inflation, geopolitics, ...) identify regimes in which a different timing method works, or fire events worth trading?

| File | What it does |
|---|---|
| `news_regimes.py` | builds the daily topic factors (also `gleams build news_factors`), fits news, price and joint regimes, and switches methods by regime; test 2023-2026 |
| `news_event_rules.py` | 208 buy and 208 sell event rules: thresholds 2016-2019, selection 2020-2022, test 2023-2026, with bootstrap inference |

Run from the repo root, e.g. `uv run python studies/news_regimes/news_regimes.py`

Outputs: `results/news_regimes/` (not in git). Write-up: report/sections/news_regimes_results.md.

In the package: presets news_event_buy, news_event_sell (the regime switch is not in the package yet).
