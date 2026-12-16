# Volatility timing

**Owner.** Vanessa Zhong

**Research question.** Whether reducing the GLD position when forecast volatility is high, with EWMA or GARCH forecasts, improves risk adjusted returns.

| File | Purpose |
|---|---|
| `volatility_timing.py` | Rules V1 (binary filter), V2 (volatility targeting) and V3 (both), with EWMA and GARCH forecasts; training 2005 to 2016, test 2017 to 2026 |
| `significance.py` | Bootstrap inference and Hansen's SPA test |
| `bootstrap_plots.py` | Figures of the bootstrap distributions |
| `sensitivity.py` | Rule V3 with volatility targets of 15%, 10% and 7% |

**Reproduction.** From the repository root: `uv run python studies/volatility_timing/volatility_timing.py`.

**Outputs.** `results/volatility_timing/` (not under version control). Results are reported in `report/sections/volatility_timing_results.md`.

**Package equivalent.** presets `v1_ewma`, `v1_garch`, `v2_ewma`, `v2_garch`; volatility targeting is also available as a sizing rule, `gl.portfolio(..., sizing="vol_target")`.
