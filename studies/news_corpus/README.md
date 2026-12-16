# News corpus

**Owner.** Kevin Chen

**Research question.** Which news sources cover gold from 2006 to 2026, and how clean the resulting corpus can be made.

| File | Purpose |
|---|---|
| `discover_news_urls.qmd` | Identification and verification of candidate sources |
| `01_all_the_news_1_eda.qmd` | Exploratory analysis of All the News |
| `02_all_the_news_qc.qmd` | Quality control of All the News 2.0; step QC7 writes `atn_articles.parquet` |
| `03_news_2020_2026.qmd` | The 2020 to 2026 corpus (Reuters, CNBC, Kitco); writes `news_2020_2026_articles.parquet` |
| `fill_reuters_bodies.qmd` | Retrieval of Reuters article bodies through the Wayback Machine |

**Reproduction.** From the repository root: `uv run quarto render studies/news_corpus/02_all_the_news_qc.qmd`.

**Outputs.** `data/processed/` (not under version control). Results are reported in `docs/03_news_qc_report.md`, `docs/04_news_data_summary.md`.

**Package equivalent.** loaders in `gleams.features.news`; collectors through `gleams fetch`.
