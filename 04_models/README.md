# 04_models

Each method's core code now lives in `src/gold/models/`, one module per method, so the
experiment scripts and the unified benchmark import the same functions:

| Method | Module | Experiment script |
|---|---|---|
| Moving average rules (Vanessa) | `moving_average.py` | `05_backtest/moving_average.py` |
| Volatility timing (Vanessa) | `volatility_timing.py` | `05_backtest/volatility_timing.py` |
| Headline event rules (Vanessa) | `news_events.py` | `05_backtest/news_event_rules.py` |
| Macro rules (Siyuan) | `macro_rules.py` | `05_backtest/run_macro_rule_backtest.py` |
| Gradient boosting (Siyuan) | `macro_gbdt.py` | `05_backtest/run_macro_gradient_boosting.py`, `run_macro_final_test.py` |

Use this folder for notebooks that explore or train a model before it is ready to move
into `src/gold/models/`. To put a method into the benchmark, add a module there with a
`strategies()` function (see `src/gold/models/base.py`) and list it in
`src/gold/models/__init__.py`.
