"""Download the All the News 2.0 dataset (Parquet) from Hugging Face.

About 2.7M articles from 27 US outlets, Jan 2016 to Apr 2020, with full body text.
Files land in data/raw/news/all_the_news_2/ (gitignored). Needs ~5 GB of disk.

Setup (once):
    uv add --group news huggingface_hub duckdb

Usage (from the repo root or from data/). Use `uv run`, not plain python3,
so the project environment is used:
    uv run python src/gleams/data/sources/download_all_the_news_2.py
    uv run python download_all_the_news_2.py --check     # only print schema and row counts

Source: https://huggingface.co/datasets/rjac/all-the-news-2-1-Component-one
The articles remain the publishers' copyright: use for analysis only, do not redistribute.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ID = "rjac/all-the-news-2-1-Component-one"
PARQUET_REVISION = "refs/convert/parquet"  # Hugging Face's auto-converted Parquet branch

# Resolve paths from this file, so the script works from any working directory.
DATA_DIR = Path(__file__).resolve().parent
OUT_DIR = DATA_DIR / "raw" / "news" / "all_the_news_2"


def download(out_dir: Path, revision: str) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("huggingface_hub not found. Run the script with the project environment: uv run python download_all_the_news_2.py (if still missing: uv sync --group news)")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO_ID} ({revision}) to {out_dir} ...")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=revision,
        local_dir=out_dir,
        allow_patterns=["*.parquet"] if revision == PARQUET_REVISION else None,
    )
    print("Download finished.")


def check(out_dir: Path) -> None:
    try:
        import duckdb
    except ImportError:
        sys.exit("duckdb not found. Run the script with the project environment: uv run python download_all_the_news_2.py (if still missing: uv sync --group news)")

    files = sorted(out_dir.rglob("*.parquet"))
    if not files:
        sys.exit(f"No Parquet files found in {out_dir}. Run without --check first.")

    size_gb = sum(f.stat().st_size for f in files) / 1e9
    print(f"{len(files)} Parquet files, {size_gb:.1f} GB")

    src = f"'{out_dir.as_posix()}/**/*.parquet'"
    con = duckdb.connect()
    print("\nSchema:")
    print(con.sql(f"DESCRIBE SELECT * FROM {src}").df()[["column_name", "column_type"]].to_string(index=False))
    print("\nArticles per publication:")
    print(con.sql(f"SELECT publication, count(*) AS n FROM {src} GROUP BY 1 ORDER BY n DESC")
          .df().to_string(index=False))
    print("(NULL = empty rows with no publication, title or text; drop them)")
    print("\nArticles per year:")
    print(con.sql(f"SELECT year, count(*) AS n FROM {src} WHERE publication IS NOT NULL GROUP BY 1 ORDER BY 1")
          .df().to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT_DIR, help=f"output folder (default: {OUT_DIR})")
    parser.add_argument("--revision", default=PARQUET_REVISION,
                        help="Hugging Face revision; use 'main' for the original files")
    parser.add_argument("--check", action="store_true", help="skip download, print schema and counts")
    args = parser.parse_args()

    if not args.check:
        download(args.out, args.revision)
    check(args.out)


if __name__ == "__main__":
    main()
