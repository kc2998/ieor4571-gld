# Moving average rules

Owner: Vanessa Zhong

Question: Can simple moving average rules (765 of them: price or fast average above a slow one, with band, delay and hold filters) time GLD better than holding it?

| File | What it does |
|---|---|
| `moving_average.py` | train 2005-2016, test 2017-2026: every rule's metrics, best plain and filtered rule by training Sharpe, the vote and fraction ensembles, figures |
| `significance.py` | stationary and quarterly block bootstraps and Hansen SPA for the selected rules |

Run from the repo root, e.g. `uv run python studies/moving_average/moving_average.py`

Outputs: `results/moving_average/` (not in git). Write-up: report/sections/moving_average_results.md.

In the package: `gl.signal("trend", ...)`, presets ma_1_10, ma_best_plain, ma_best_filtered, ma_vote, ma_fraction.
