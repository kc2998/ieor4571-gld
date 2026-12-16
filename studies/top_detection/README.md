# Top detection

Owner: Kevin Chen

Question: Can GLD tops be flagged in advance from price features and headlines, and does trimming exposure on those calls help?

| File | What it does |
|---|---|
| `run_top_detection.py` | held-out detection CV, news head, walk-forward signals and the accumulate/offload backtest (`--quick` for a short run) |

Run from the repo root, e.g. `uv run python studies/top_detection/run_top_detection.py`

Outputs: `results/top_detection/, report/figures/top_detection/` (not in git). Write-up: docs/09_top_detection.md.

In the package: presets top_detection, spread_rule (internals in gleams.topmodel).
