# Setup

## Installation

GLEAMS needs [uv](https://docs.astral.sh/uv/), which installs the pinned Python (3.11) and every
dependency. From the repository root:

```shell
uv sync
git config core.hooksPath .githooks       # authorship checks, once per clone
uv run gleams check
uv run pytest
```

Rendering the vignettes also needs [Quarto](https://quarto.org/). Run commands from the repository
root; paths in the package and the vignettes resolve from there.

If the repository sits on an external drive or another disk than uv's cache, uv copies packages
instead of linking them and prints a warning. Setting `export UV_LINK_MODE=copy` in the shell
profile silences it.

## Data placement

The GLD price file and the SLV and UUP files are in the repository, so every price based signal
runs after `uv sync`. The other inputs are shared through the team drive and go in
`data/processed/`:

| Input | File | Needed by |
|---|---|---|
| macro panel | `technical_macro_features.parquet` | macro rules, boosted trees |
| news factors | `news_daily_features.parquet` (or build it, below) | news event rules |
| FinBERT tone | `finbert/headlines_scores.parquet` | headline tone |
| news articles | `atn_articles.parquet`, `news_2020_2026_articles.parquet`, `news_2006_2015_articles.parquet` | news factors, top detection with news |

After placing files, `uv run gleams check` shows their coverage and whether they match
`data/manifest.csv`. When the team updates an input on purpose, run `uv run gleams build manifest`
and commit the new manifest. [data/README.md](../data/README.md) gives the source of every file.

## Rebuilding inputs

| Command | Writes | Needs |
|---|---|---|
| `uv run gleams build news_factors` | `news_daily_features.parquet` | the three article files |
| `uv run gleams build finbert` | `finbert/*_scores.parquet`, `*_emb.npy` | torch; a GPU or Apple silicon helps |
| `uv run gleams build macro_panel` | `technical_macro_features.parquet` | `gleams fetch macro` and `gleams fetch macro_market` first |
| `uv run gleams fetch <source>` | raw files in `data/raw/` | see `uv run gleams fetch --help` |

## API keys

Downloading FRED first release vintages (`gleams fetch macro`) needs a free FRED API key. Copy
`.env.example` to `.env` and fill in `FRED_API_KEY`. Git ignores `.env`; never commit it. Every
other step, including the whole benchmark, runs without keys once the processed files are in
place.

## Caches

ARIMA forecasts and the top detection model take a few minutes on first use and are cached in
`data/interim/cache/`. The cache is keyed by settings and by the data, so a changed input or
setting recomputes automatically. The directory can be deleted at any time.
