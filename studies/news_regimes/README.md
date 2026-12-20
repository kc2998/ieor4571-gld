# News regimes and headline event rules

**Owner.** Vanessa Zhong

**Research question.** Whether the shares of gold headlines devoted to particular topics (the Federal Reserve, the dollar, inflation, geopolitics and others) identify regimes in which a different timing method performs better, or produce events worth trading.

| File | Purpose |
|---|---|
| `news_regimes.py` | Builds the daily topic factors (also available as `gleams build news_factors`), estimates news, price and joint regimes, and switches between methods by regime; test 2023 to 2026 |
| `news_event_rules.py` | 208 buy and 208 sell event rules: thresholds set on 2016 to 2019, selection on 2020 to 2022, test on 2023 to 2026, with bootstrap inference |

**Reproduction.** From the repository root: `uv run python studies/news_regimes/news_regimes.py`.

**Outputs.** `results/news_regimes/` (not under version control). Results are reported in `report/sections/news_regimes_results.md`.

**Package equivalent.** presets `news_event_buy`, `news_event_sell`. The regime switch is not yet part of the package.

The package selects an event rule only on training dates whose two-session open-to-open outcome
also ends inside the training mask. This purges the final two training sessions and dates whose
holding interval would cross a leave-one-year-out test gap.
