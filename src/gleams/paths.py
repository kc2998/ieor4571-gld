"""Repo paths that work from any working directory.

Notebooks run from their own folder when executed interactively (VS Code, Positron,
Jupyter) but from the repo root under `quarto render`. Building paths from this file's
location avoids that mismatch:

    from gleams.paths import RAW, PROCESSED
    pd.read_csv(RAW / "GLD_daily_2015_2026.csv")
"""

from pathlib import Path

# src/gleams/paths.py -> parents[0] = src/gleams, [1] = src, [2] = repo root
REPO_ROOT = Path(__file__).resolve().parents[2]

DATA = REPO_ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RAW_NEWS = RAW / "news"
RESULTS = REPO_ROOT / "results"
EXPERIMENTS = REPO_ROOT / "experiments"
ARCHIVE = REPO_ROOT / "archive"
