"""All the News 2.0 (2016 to Apr 2020) as DuckDB views over the raw Parquet files.

    from gleams.data.all_the_news import connect
    con = connect()
    con.sql("SELECT publication, count(*) FROM atn GROUP BY 1").df()

Views:
    atn_raw  every row, with parsed timestamp and helper columns
    atn      atn_raw without the 12,577 empty rows (no publication, title or text)

Columns added on top of the source:
    article_id  "<file number>_<row number>"; the source idx columns wrap at 65,536 and are not unique
    ts          parsed from either "YYYY-MM-DD HH:MM:SS" or "YYYY-MM-DD"
    has_time    False for plain dates and for 00:00:00 (time of day not captured)
    n_chars     body length in characters (0 if missing)

Download the data first: uv run python src/gleams/data/sources/download_all_the_news_2.py
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from gleams.paths import RAW_NEWS

ATN_DIR = RAW_NEWS / "all_the_news_2"

# Business and news outlets worth checking for gold and macro coverage
FOCUS = ["Reuters", "CNBC", "The New York Times", "Economist", "Business Insider"]


def connect(data_dir: Path = ATN_DIR, con: duckdb.DuckDBPyConnection | None = None
            ) -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection with the atn_raw and atn views defined."""
    files = list(Path(data_dir).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No Parquet files in {data_dir}. Run: uv run python src/gleams/data/sources/download_all_the_news_2.py"
        )
    con = con or duckdb.connect()
    con.sql(f"""
        CREATE OR REPLACE VIEW atn_raw AS
        SELECT
            regexp_extract(filename, '([0-9]+)\\.parquet$', 1) || '_' || file_row_number AS article_id,
            publication,
            coalesce(try_strptime(date, '%Y-%m-%d %H:%M:%S'),
                     try_strptime(date, '%Y-%m-%d'))          AS ts,
            length(date) = 19 AND date NOT LIKE '% 00:00:00'  AS has_time,
            title,
            article,
            length(coalesce(article, ''))                     AS n_chars,
            section,
            author,
            url
        FROM read_parquet('{Path(data_dir).as_posix()}/**/*.parquet',
                          filename = true, file_row_number = true)
    """)
    con.sql("CREATE OR REPLACE VIEW atn AS SELECT * FROM atn_raw WHERE publication IS NOT NULL")
    return con
