Scope: GLD volatility-timing studies using the repository price data. The original fixed-split study and the shared recent walk-forward extension use different fitting and execution conventions; their inference stays attached to their own return paths.

# Volatility timing

**Owner.** Vanessa Zhong

**Research question.** Whether reducing the GLD position when forecast volatility is high, with EWMA or GARCH forecasts, improves risk adjusted returns.

| File | Purpose |
|---|---|
| `volatility_timing.py` | Rules V1 (binary filter), V2 (volatility targeting) and V3 (both), with EWMA and GARCH forecasts; training 2005 to 2016, test 2017 to 2026 |
| `significance.py` | Bootstrap inference and Hansen's SPA test |
| `bootstrap_plots.py` | Figures of the bootstrap distributions |
| `sensitivity.py` | Rule V3 with volatility targets of 15%, 10% and 7% |
| `gleams_significance.py` | Paired V1/V2 EWMA/GARCH inference on shared recent walk-forward returns |

**Reproduction.** From the repository root: `uv run python studies/volatility_timing/volatility_timing.py`.

**Outputs.** `results/volatility_timing/` (not under version control). Results are reported in `report/sections/volatility_timing_results.md`.

**Package equivalent.** presets `v1_ewma`, `v1_garch`, `v2_ewma`, `v2_garch`; volatility targeting is also available as a sizing rule, `gl.portfolio(..., sizing="vol_target")`.

## Shared walk-forward significance extension

From the repository root:

```shell
uv run python studies/volatility_timing/gleams_significance.py
```

The extension fits the four package presets each year on earlier recent-window data, then tests the stitched 2019 onward paths against buy and hold on identical decision dates. It uses next-open fills, following-open marks, 5 bp one-way target-change costs and zero return on cash. `--output PATH` selects an output folder; the default is `results/volatility_timing/gleams/`.

It reuses `gleams.evaluate.significance.bootstrap_metrics`: strategy and benchmark are resampled with the same indices. The original design is retained: 5,000 draws, seed 20261201, stationary mean block lengths 10/20/60 sessions, and non-overlapping calendar-quarter blocks. Quarterly resampling preserves the shared helper's truncation to at most the original number of sessions; shorter joined samples are not padded. The annual return statistic is the annual arithmetic mean difference, not CAGR. Drawdown uses the package's negative-fraction convention, so a positive difference means a smaller loss.

`paired_intervals.csv` reports observed differences in annual return, Sharpe and maximum drawdown, marginal 95% percentile intervals, and the original centred two-sided bootstrap p-values. Return and drawdown columns are fractions; Sharpe is unitless. These are conditional intervals for the fitted paths, without model refitting inside the bootstrap or multiplicity adjustment. They supplement the benchmark SPA return test; they do not replace it or test all strategies jointly. Percentile intervals and centred p-values use different constructions and need not give identical borderline decisions.

The output includes full-precision returns, weights, fits, metrics, individual draw files, an input/code/settings manifest, and a three-panel interval figure using stationary blocks of 20 sessions. All three stationary lengths and quarterly intervals remain in the table. No generated result is committed.

The primary inference preserves the benchmark's native fold costs, including its omission of the initial entry cost. `fold_cost_sensitivity.csv` separately reports point-statistic differences after recomputing costs on the actual stitched weight path, entering from cash at the first scored date. That diagnostic does not change the engine or the primary bootstrap inputs; its intervals are not recomputed. The manifest records the local code commit and study/helper hashes for reproduction.
