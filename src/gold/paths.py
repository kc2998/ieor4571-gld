"""Repo paths that work from any working directory.

Notebooks run from their own folder when executed interactively (VS Code, Positron,
Jupyter) but from the repo root under `quarto render`. Building paths from this file's
location avoids that mismatch:

    from gold.paths import RAW, PROCESSED
    pd.read_csv(RAW / "GLD_daily_2015_2026.csv")
"""

from pathlib import Path

# src/gold/paths.py -> parents[0] = src/gold, [1] = src, [2] = repo root
REPO_ROOT = Path(__file__).resolve().parents[2]

DATA = REPO_ROOT / "01_data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RAW_NEWS = RAW / "news"
RESULTS = REPO_ROOT / "results"
CONFIGS = REPO_ROOT / "configs"
