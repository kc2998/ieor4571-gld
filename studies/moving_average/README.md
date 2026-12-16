# Moving average rules

**Owner.** Vanessa Zhong

**Research question.** Whether simple moving average rules time GLD better than holding it. The rule universe contains 765 rules: price or a fast average above a slow average, each with optional band, delay and holding period filters.

| File | Purpose |
|---|---|
| `moving_average.py` | Training 2005 to 2016, test 2017 to 2026: metrics for every rule, the best plain and filtered rules by training Sharpe ratio, the vote and fraction ensembles, and figures |
| `significance.py` | Stationary and quarterly block bootstraps and Hansen's SPA test for the selected rules |

**Reproduction.** From the repository root: `uv run python studies/moving_average/moving_average.py`.

**Outputs.** `results/moving_average/` (not under version control). Results are reported in `report/sections/moving_average_results.md`.

**Package equivalent.** `gl.signal("trend", ...)`; presets `ma_1_10`, `ma_best_plain`, `ma_best_filtered`, `ma_vote`, `ma_fraction`.
