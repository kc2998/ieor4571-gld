# Macroeconomic factors: rules and gradient boosting

**Owner.** Siyuan Yang

**Research question.** Whether real yields, the dollar, inflation expectations, equities and VIX, measured with first release data, help time GLD.

| File | Purpose |
|---|---|
| `macro_factor_eda.py` | Relationships between the factors and GLD returns on the training years |
| `run_macro_rule_backtest.py` | Four weekly rules on the development period |
| `run_macro_gradient_boosting.py` | Gradient boosted direction classifiers on three feature groups at 1 and 5 day horizons; validation 2020 to 2021 |
| `run_macro_final_test.py` | Refit on data before 2022 and test from 2022 |

**Reproduction.** From the repository root: `uv run python studies/macro_factors/macro_factor_eda.py`.

**Outputs.** `results/macro_*` (not under version control). Results are reported in `report/sections/macro_factors_results.md`.

**Package equivalent.** presets `macro_*` and `gbdt_*`. They require `data/processed/technical_macro_features.parquet` (`gleams fetch macro`, `gleams fetch macro_market`, `gleams build macro_panel`).

**Data coverage.** The current panel spans 2006 to 2026, but its macro columns enter between January 2006 (real yields, breakeven inflation) and May 2011 (the VIX regime flag); UUP returns begin in March 2007. The scripts in this directory use the panel's `features_ready` flag and therefore start in May 2011. In the package, each macro signal starts when its own inputs are complete; `feature_rows="all"` reproduces the behaviour of these scripts. Coverage by column is documented in `data/README.md`.
