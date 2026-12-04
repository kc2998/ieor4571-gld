"""Data-snooping tests for the moving average layers: Hansen's SPA and Romano-Wolf StepM.

Each test compares rules with buy-and-hold GLD on average daily return after costs.
Rules identical to buy-and-hold over a period (always invested) are left out of that period's tests.
Rule sets are nested (A, then A and B, then A, B and C), so each test counts every rule
tried so far. Run from the repo root:
    uv run python 06_evaluation/moving_average_significance.py

Outputs go to results/moving_average/.
"""

import sys
from pathlib import Path

import pandas as pd
from arch.bootstrap import SPA, StepM

from gold.data.gld import REPO_ROOT, load_gld_close

_MA_DIR = Path(__file__).resolve().parent.parent / "04_models" / "rule_based" / "moving_average"
sys.path.insert(0, str(_MA_DIR))
from rules import TEST, TRAIN, build  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "moving_average"

BLOCK = 10
ROBUST_BLOCKS = [2, 50]
REPS = 1000
SEED = 20261118
TRADING_DAYS = 252


def spa_pvalues(bench: pd.Series, models: pd.DataFrame, block: int = BLOCK) -> pd.Series:
    """SPA p-values (lower, consistent, upper) for 'some model beats the benchmark'.

    arch works with losses, so returns enter with a minus sign.
    """
    spa = SPA(-bench, -models, block_size=block, reps=REPS, seed=SEED)
    spa.compute()
    return spa.pvalues


def single_pvalue(bench: pd.Series, model: pd.Series) -> float:
    """Bootstrap p-value for one rule fixed in advance: null is excess return <= 0, tested at 0."""
    return float(spa_pvalues(bench, model.to_frame())["upper"])


def drop_identical(bench: pd.Series, models: pd.DataFrame) -> pd.DataFrame:
    """Remove rules whose return equals buy-and-hold's every day of the period."""
    diff_std = models.sub(bench, axis=0).std()
    return models.loc[:, diff_std > 0]


def stepm_winners(bench: pd.Series, models: pd.DataFrame, size: float = 0.05) -> list[str]:
    """Rules that StepM finds significantly better than the benchmark at the given level."""
    sm = StepM(-bench, -models, size=size, block_size=BLOCK, reps=REPS, seed=SEED)
    sm.compute()
    return [str(m) for m in sm.superior_models]


def main():
    close = load_gld_close()
    _, _, returns, layer, _ = build(close)
    layer = pd.Series(layer)
    sets = {
        "A": layer.index[layer == "A"],
        "A+B": layer.index[layer.isin(["A", "B"])],
        "A+B+C": layer.index[layer.isin(["A", "B", "C"])],
    }
    periods = {"train": TRAIN, "test": TEST}

    rows, winners = [], []
    for pname, (start, end) in periods.items():
        r = returns.loc[start:end]
        bench = r["Buy-and-hold"]
        for sname, cols in sets.items():
            models = drop_identical(bench, r[list(cols)])
            excess = models.sub(bench, axis=0)
            best = excess.mean().idxmax()
            p = spa_pvalues(bench, models)
            row = {
                "period": pname, "rule_set": sname, "rules": len(cols),
                "rules_tested": models.shape[1],
                "best_rule": best,
                "best_excess_annual": excess[best].mean() * TRADING_DAYS,
                "best_alone_pvalue": single_pvalue(bench, models[best]),
                "spa_lower": p["lower"], "spa_consistent": p["consistent"], "spa_upper": p["upper"],
            }
            for b in ROBUST_BLOCKS:
                row[f"spa_consistent_block{b}"] = spa_pvalues(bench, models, b)["consistent"]
            win = stepm_winners(bench, models)
            row["stepm_winners"] = len(win)
            winners += [{"period": pname, "rule_set": sname, "rule": w} for w in win]
            rows.append(row)
            print(pname, sname, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    pd.DataFrame(rows).to_csv(OUT_DIR / "significance_spa_stepm.csv", index=False, float_format="%.4f")
    pd.DataFrame(winners, columns=["period", "rule_set", "rule"]).to_csv(
        OUT_DIR / "significance_stepm_winners.csv", index=False)

    train = returns.loc[TRAIN[0]:TRAIN[1]]
    tr_ex = train.drop(columns="Buy-and-hold").sub(train["Buy-and-hold"], axis=0)
    tr_sharpe = train.mean() / train.std()
    best_a = tr_sharpe[layer.index[layer == "A"]].idxmax()
    best_b = tr_sharpe[layer.index[layer == "B"]].idxmax()
    picks = {"1-10 (headline, fixed in advance)": "1-10", f"{best_a} (best A, train Sharpe)": best_a,
             f"{best_b} (best B, train Sharpe)": best_b, "C vote": "C vote", "C fraction": "C fraction"}
    test = returns.loc[TEST[0]:TEST[1]]
    single = []
    for label, col in picks.items():
        ex = test[col] - test["Buy-and-hold"]
        single.append({"strategy": label, "test_excess_annual": ex.mean() * TRADING_DAYS,
                       "test_pvalue": single_pvalue(test["Buy-and-hold"], test[col]),
                       "train_excess_annual": tr_ex[col].mean() * TRADING_DAYS})
    single = pd.DataFrame(single)
    single.to_csv(OUT_DIR / "significance_selected_test.csv", index=False, float_format="%.4f")
    print(single.round(4).to_string())


if __name__ == "__main__":
    main()
