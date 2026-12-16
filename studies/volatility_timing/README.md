# Volatility timing

Owner: Vanessa Zhong

Question: Does holding less GLD when its forecast volatility is high (EWMA or GARCH) improve risk-adjusted returns?

| File | What it does |
|---|---|
| `volatility_timing.py` | V1 (binary filter), V2 (vol targeting), V3, EWMA and GARCH, train 2005-2016, test 2017-2026 |
| `significance.py` | bootstraps and SPA |
| `bootstrap_plots.py` | bootstrap distribution figures |
| `sensitivity.py` | V3 with vol targets of 15%, 10% and 7% |

Run from the repo root, e.g. `uv run python studies/volatility_timing/volatility_timing.py`

Outputs: `results/volatility_timing/` (not in git). Write-up: report/sections/volatility_timing_results.md.

In the package: presets v1_ewma, v1_garch, v2_ewma, v2_garch; vol targeting is also `gl.portfolio(..., sizing="vol_target")`.
