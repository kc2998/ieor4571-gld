# Fei Xue — GLD EDA and ARIMA strategy

This folder contains the merged EDA and the ARIMA-driven GLD/cash backtest. It is self-contained; run notebooks from this folder.

## Contents

- `01_gld_eda.ipynb`: data quality, return/risk exploration, stationarity and autocorrelation.
- `02_gld_arima_strategy.ipynb`: validation selection, causal forecasts, GLD/cash allocation, benchmarks and sensitivity.
- `scripts/gld_arima.py`: forecasting and accounting engine.
- `eda_outputs/` and `arima_outputs/`: saved figures, metrics, forecast ledgers and audit records.
- `GLD_daily_2015_2026.csv`: the supplied input snapshot (also present in the team's raw-data directory).

Notebook outputs are cleared for review; figures and tables are saved separately. Local environments, machine-specific kernels, caches and old backups are excluded.

## Reproduce

The original environment used Python 3.13. Create a separate environment for the supplied dependency snapshot; the team's root uv environment is unchanged.

```sh
cd 04_models/arima/elise1210
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-eda.txt
python scripts/run_eda_notebook.py
python scripts/run_arima_strategy.py
```

Alternatively, open the notebooks in an editor using this environment and Run All. The runner uses the current Python interpreter and creates a temporary kernel specification.

## Method and result

Train: 2015–2021; validation: 2022–2023; test return endpoints: 2024-01-02 through 2026-11-11. Signals generated at close t execute at close t+1 and earn the t+1-to-t+2 return. Validation selected ARIMA(1,0,1) and a zero forecast threshold.

With 5 bps one-way costs and zero cash interest, test cumulative net returns were 69.62% for ARIMA, 90.83% for buy-and-hold and 93.67% for the fixed 50/200 moving-average rule. ARIMA maximum drawdown was -33.01%. This does not establish superior ARIMA timing.

Data source/adjustment metadata and the large 2026-01-30 decline still require verification. Results are conditional on the supplied data and execution assumptions. See the notebook for limitations and the saved audit checks.
