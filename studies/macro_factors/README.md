# Macro factors: rules and gradient boosting

Owner: Siyuan Yang

Question: Do real yields, the dollar, inflation expectations, stocks and VIX, measured with first-release data, help time GLD?

| File | What it does |
|---|---|
| `macro_factor_eda.py` | factor relationships on the training years |
| `run_macro_rule_backtest.py` | four weekly rules on the development period |
| `run_macro_gradient_boosting.py` | GBDT direction classifiers, three feature groups, 1 and 5 day horizons, validation 2020-2021 |
| `run_macro_final_test.py` | refit on pre-2022 data, test 2022 onward |

Run from the repo root, e.g. `uv run python studies/macro_factors/macro_factor_eda.py`

Outputs: `results/macro_*` (not in git). Write-up: report/sections/macro_factors_results.md.

In the package: presets macro_*, gbdt_*. Needs `data/processed/technical_macro_features.parquet` (`gleams fetch macro`, `gleams fetch macro_market`, `gleams build macro_panel`).
