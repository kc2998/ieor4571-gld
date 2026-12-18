"""Run paired volatility inference on recent GLEAMS walk-forward paths.

From the repository root:
    uv run python studies/volatility_timing/gleams_significance.py
Outputs: results/volatility_timing/gleams/ (or --output PATH).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import gleams as gl
from gleams.backtest.engine import decision_returns
from gleams.data.market import MarketData, load_prices
from gleams.evaluate.benchmark import BENCHMARK
from gleams.evaluate.volatility_inference import REPS, SEED, differences, paired_inference
from gleams.paths import REPO_ROOT
from gleams.plot.volatility_intervals import volatility_intervals

PRESETS = ("v1_ewma", "v2_ewma", "v1_garch", "v2_garch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=REPO_ROOT / "results/volatility_timing/gleams")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = MarketData(load_prices())
    result = gl.benchmark(
        [gl.signal(name) for name in PRESETS], data,
        protocols=["walk_forward"], window="recent", execution="open", cost_bp=5,
        spa_reps=0, verbose=False,
    )
    returns = result.returns["walk_forward"].dropna(how="all")
    weights = result.positions["walk_forward"].reindex(returns.index)
    table, draws = paired_inference(returns)
    table.to_csv(args.output / "paired_intervals.csv", index=False, float_format="%.17g")
    returns.to_csv(args.output / "returns_walk_forward.csv", float_format="%.17g")
    weights.to_csv(args.output / "weights_walk_forward.csv", float_format="%.17g")
    result.fits.to_csv(args.output / "fits.csv", index=False)
    result.summary.to_csv(args.output / "metrics.csv", index=False, float_format="%.17g")
    for (scheme, rule), sample in draws.items():
        sample.to_csv(args.output / f"bootstrap_{scheme}_{rule.lower().replace(' ', '_')}.csv",
                      index=False, float_format="%.17g")
    stitched = decision_returns(data.prices, weights.reindex(data.close.index), cost=.0005,
                                execution="open").reindex(returns.index)
    rows = []
    for rule in returns:
        original = differences(returns[rule], returns[BENCHMARK])
        adjusted = differences(stitched[rule], stitched[BENCHMARK])
        for metric in original:
            rows.append({"rule": rule, "metric": metric, "native": original[metric],
                         "stitched_cost_diagnostic": adjusted[metric],
                         "difference": adjusted[metric] - original[metric],
                         "changed_return_dates": int((~np.isclose(
                             returns[rule], stitched[rule], atol=1e-14, rtol=0)).sum()),
                         "annual_mean_change": (stitched[rule] - returns[rule]).mean() * 252})
    pd.DataFrame(rows).to_csv(args.output / "fold_cost_sensitivity.csv", index=False,
                              float_format="%.17g")
    price = REPO_ROOT / "data/raw/GLD_daily_2004_2026_yfinance.csv"
    manifest = {
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                cwd=REPO_ROOT, text=True).strip(),
        "study_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inference_sha256": hashlib.sha256(
            (REPO_ROOT / "src/gleams/evaluate/volatility_inference.py").read_bytes()).hexdigest(),
        "price_sha256": hashlib.sha256(price.read_bytes()).hexdigest(),
        "window": "recent", "protocol": "walk_forward", "execution": "open", "cost_bp": 5,
        "reps": REPS, "seed": SEED, "stationary_blocks": [10, 20, 60],
        "quarterly": True, "interval": "marginal 95% percentile", "adjustment": "none",
        "refit_in_bootstrap": False,
        "fold_costs": "native benchmark; stitched cost sensitivity saved separately",
    }
    (args.output / "significance_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    volatility_intervals(table, args.output / "paired_intervals.png")
    print(table.loc[table.scheme.eq("stationary_20")].to_string(index=False))
    print("Saved", args.output)


if __name__ == "__main__":
    main()
