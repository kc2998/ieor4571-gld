# News corpus

Owner: Kevin Chen

Question: Which news sources cover gold from 2006 to 2026, and how clean can the corpus be made?

| File | What it does |
|---|---|
| `discover_news_urls.qmd` | how candidate sources were found and checked |
| `01_all_the_news_1_eda.qmd` | first look at All the News |
| `02_all_the_news_qc.qmd` | QC of All the News 2.0; step QC7 writes atn_articles.parquet |
| `03_news_2020_2026.qmd` | the 2020-2026 corpus (Reuters, CNBC, Kitco); writes news_2020_2026_articles.parquet |
| `fill_reuters_bodies.qmd` | Reuters article bodies via the Wayback Machine |



Outputs: `data/processed/` (not in git). Write-up: docs/03_news_qc_report.md, docs/04_news_data_summary.md.

In the package: loaders in gleams.features.news; collectors via `gleams fetch`.
