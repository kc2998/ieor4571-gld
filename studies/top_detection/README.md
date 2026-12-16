# Top detection

**Owner.** Kevin Chen

**Research question.** Whether GLD tops can be identified in advance from price features and headlines, and whether reducing exposure on those identifications improves the return profile.

| File | Purpose |
|---|---|
| `run_top_detection.py` | Held out detection by cross validation, the news head, walk forward signals and the accumulate and offload backtest (`--quick` for a short run) |

**Reproduction.** From the repository root: `uv run python studies/top_detection/run_top_detection.py`.

**Outputs.** `results/top_detection/` and `report/figures/top_detection/` (not under version control). Results are reported in `docs/09_top_detection.md`.

**Package equivalent.** presets `top_detection`, `spread_rule`; internals in `gleams.topmodel`.
