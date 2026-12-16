# All the News 2.0: QC and preprocessing report

Notebook: `studies/news_corpus/02_all_the_news_qc.qmd` (QC0 to QC7). This report follows the notebook in order. For each step it gives the question, what was checked, what was found, and the decision with its reason. Numbers come from a full run of the notebook on 2026-11-19.

## Summary

- **Scope.** Five outlets (Reuters, CNBC, NYT, Economist, Business Insider), Jan 2016 to Apr 2020: 1,414,629 rows, 1,298,732 unique stories after cleaning.
- **Gold.** 4,810 core gold stories (price and flows, about 93% precise) and 8,567 broad ones (core plus miners and industry, about 89% gold related). At least one core story exists on 99.6% to 100% of trading days. Core gold is essentially a Reuters plus CNBC signal.
- **Macro (US only).** 12,018 Fed core stories, 2,935 US data core stories and 5,304 mentions (market wraps and foreign stories that mention the Fed or US data). Fed coverage is stable: it spikes 3.6x to 4.4x on FOMC days in every year. Fed core precision is the weakest number in the pipeline (see below).
- **Events.** 375 event shock days found from headline word bursts, in 8 categories. Trade and disease shocks are the ones gold headlines talk about.
- **Recovered bodies.** The Reuters gold report body was missing in most of 2016 to 2018 (usable 30%, 1%, 34%). `studies/news_corpus/fill_reuters_bodies.qmd` recovered 1,226 of 1,227 bodies from the Wayback Machine and Reuters, so every core gold source except flash alerts now has full text in every year.
- **Second caveat.** Raw article counts move with what was scraped (QC1, QC2). Use shares of each outlet's daily total, or flags, never raw counts.

## Outputs

All in `data/processed/` (gitignored), rebuilt by running the notebook.

| File | Rows | One row per | Contents |
|---|---|---|---|
| `atn_articles.parquet` | 28,541 | article | Gold (broad) or macro articles: metadata, `trade_date`, `article_clean`, `body_source`, quality flags, gold and macro tiers, driver tags |
| `reuters_filled_bodies.parquet` | 1,226 | URL | Recovered Reuters bodies (raw and clean), from `studies/news_corpus/fill_reuters_bodies.qmd` |
| `atn_outlet_daily.parquet` | 5,343 | outlet and trade date | Total clean stories and counts of gold core, gold broad, Fed core, data core and mention stories |
| `atn_events_daily.parquet` | 375 | trade date and category | Event shock size (excess headlines), top word, number of burst words |
| `qc5_gold_label_sample.csv`, `qc5_gold_validation_sample.csv` | 100, 50 | article | Gold hand labels (design, validation) |
| `qc6_macro_label_sample.csv`, `qc6_macro_validation_sample.csv` | 90, 30 | article | Macro hand labels (design, validation) |

Key columns in `atn_articles`:

- Quality flags: `is_brief`, `syndicated_from` (CNBC rows that are Reuters copies), `is_live_page` (always false in this file; live pages are excluded), `body_usable` (clean body of at least 300 chars and not BRIEF), `clean_len`, `body_source` (`dataset` or `filled`).
- Gold: `gold_core`, `gold_broad`, `gold_kept_by` (`report`, `desk`, `flash`, `body`).
- Macro: `fed_core`, `data_core`, `macro_mention`.
- Drivers (core gold only): `drv_fed`, `drv_dollar`, `drv_geo`, `drv_trade`, `drv_inflation`, `drv_disease`, `drv_safe_haven`, `drv_equities`, `drv_data`, `drv_physical`.

How to use them downstream:

- Daily gold attention = `gold_core / stories` per outlet, combined across Reuters and CNBC. Days with no Reuters report are missing, not zero.
- Daily gold tone = sentiment of core gold headlines and, where `body_usable`, of the full text. Both exist in every year after the fill; flash alerts are headline only.
- Fed attention = `fed_core / stories`; treat it as noisy. `macro_mention` can be an extra, weaker feature.
- Event shocks = `shock` per category, zero on days without a burst.

## QC0: scope

**Question.** Which outlets and rows are worth keeping?

**Found.** 2,688,878 raw rows. 12,577 rows are empty (all dated 2019-03-08). The Washington Post has no body text. Business coverage with real text is concentrated in five outlets; Reuters alone is 840,094 rows.

**Decision.** Keep Reuters, CNBC, NYT, Economist and Business Insider (1,414,629 rows). Drop empty rows and the Washington Post, because they carry no usable text.

## QC1: volume breaks

**Question.** Are jumps and drops in article counts real news or scraping changes?

**Found.** Reuters `Market News` and `Financials` are largely missing from 2018H2 to 2019H1 while other sections hold steady, so the drop is a scraping change. The Reuters daily gold report (`global-precious` in the URL) appears on 88.5% of trading days (944 of 1,067), worst in Oct 2018 at 65%.

**Decisions.**

- Never use raw article counts across 2018 to 2019 as an attention measure: counts move with what was scraped.
- Make the Reuters gold report the backbone of the gold series, and treat days without it as missing, not zero (a zero would invent quiet days).
- Exclude `BRIEF-` items (company press summaries) from gleams sentiment.

## QC2: duplicates and story versions

**Question.** How many rows are copies of the same story?

**Found.** Reuters publishes wire (`idUSL`) and web (`idUSKBN`, `idUSKCN`) copies of the same story: 11.5% of Reuters rows. NYT live blogs repeat the same page as snapshots (3.2%). CNBC has 7,530 rows sharing a title but only 2,252 are true copies; the rest are recurring columns with new content.

**Decisions.**

- Dedup within each outlet on (normalized title, date, first 300 chars of body). Title alone would merge different CNBC columns.
- Daily gold features use averages or flags, never counts: unique gold reports per day rose from about 1.9 to 4.0 in 2019H2 because of scrape density, not news.

## QC3: body text quality

**Question.** Is the body text usable, and what boilerplate is mixed in?

**Found.**

- Reuters has 14.5% of bodies under 300 chars, mostly BRIEF items (24.3% of Reuters rows) and flash alerts; only about 15,000 Reuters bodies are truly empty.
- The Economist has 11.5% empty bodies; Business Insider has paywall stubs (9.2%).
- Boilerplate: Reuters datelines and "Reporting by" footers, Eikon source lines, CNBC Mad Money footers, NYT opinion footers, BI tracking code.
- 55,732 CNBC rows (23.4%) carry a Reuters dateline: they are Reuters stories republished by CNBC.

**Decisions.**

- STRIP rules remove boilerplate to make the clean body. The Reuters dateline is searched within the first 600 chars, because it can follow bullet points or an "(Adds ...)" note.
- DROP rules remove whole rows that are not news: BI paywall stubs, Economist 404 pages, Reuters rating agency statements.
- Keep short and empty bodies for headline features and mark `body_usable` instead of dropping them.
- Mark CNBC rows with a Reuters dateline as `syndicated_from = 'Reuters'`, so Reuters stories are not counted twice.

## QC4: trading day assignment

**Question.** Which trading day can each article affect, without leaking future news into the past?

**Found.**

- Reuters, CNBC and the Economist only have dates, no times.
- NYT times match three Fed announcements to the minute in New York time.
- Business Insider times are probably UTC.

**Decisions.**

- `trade_date` = first GLD trading day on or after the effective date. Every focus row gets a date; the maximum lag is 4 days (holiday weekends).
- Date only outlets: the effective date is the next calendar day. The publication time is unknown, so the article is assumed to come after the close. This costs about one day of timeliness and never leaks.
- NYT: before 4pm New York time counts for the same day, otherwise the next.
- Business Insider: read as New York time. If the times are really UTC this only makes articles later, never earlier.
- Flag NYT live pages (the same normalized title 3 or more times a day) and exclude them. Their title is the final version but the timestamp is the first, so the title can contain later news.

## QC5: gold articles

**Question.** Which articles are about gold, and which say something about gold's direction?

**Method.** Candidates need gold, bullion or precious metal in the title or the first 500 chars, or the `global-precious` URL slug. They are sorted into buckets in priority order:

1. Reuters gold report
2. CNBC gold desk (Metals, Futures & Commodities, Gold sections)
3. Other stories with gold in the title
4. Gold in the lede only

Separately set aside: BRIEF items, and sports and consumer noise (Olympic medals, the Amex Gold Card, "strikes gold" without a finance word).

**Labels.** 100 design labels (`price`, `flows`, `miner`, `industry`, `noise`) built the rules; 50 fresh validation labels measured them.

- Tier 1 = price and flows: these say something about gold's direction.
- Tier 2 = miners and industry: gold related, but their tone says nothing about the price.

**Body rules.** Counts of gold, price, flows and miner words in the full text.

- Strict rule (tier 1): precision 0.84, recall 0.90 on the design labels.
- Broad rule (tier 1 or 2): 0.95 and 0.95.

**Honest precision.** On the fresh validation sample, the strict rule was 0.73 precise when gold is in the title and only 0.47 when gold is only in the body. The design numbers were optimistic.

**Decisions.**

- **Core** = Reuters report + CNBC desk + SPOT GOLD flash alerts + strict body rule stories **with gold in the title** (Option A). 4,810 stories, about 93% precise overall, no pure noise in the fresh sample.
- **Broad** = core + broad body rule, title or body. 8,567 stories, about 89% gold related.
- Exclude CNBC copies of the Reuters report: they would fill only 5 extra days, all in 2019.
- Coverage: at least one core story on 99.6% to 100% of trading days, against 84% to 98% for the Reuters report alone.
- NYT, Business Insider and the Economist add only 55 core stories combined. Their gold mentions are mostly in passing, so core gold is effectively Reuters plus CNBC.

## QC6: Fed, macro and events

### Scope

**Question.** Which macro news should be measured from text?

**Decision.** US Fed policy and US economic data only. Gold reacts to foreign news mainly through the dollar, which market data (FRED) measures directly. Geopolitics and disease have ready made indices (GPR, EPU, the infectious disease EMV tracker), so the text is used for those only as event shocks.

### Fed family stability

**Question.** Is a keyword based Fed family stable over time?

**Found.** Fed stories spike 3.6x to 4.4x on FOMC decision days in every year (2016 to 2020), and the Fed share of all stories stays between 1.6% and 2.3%.

**Decision.** Keep the family.

### Event shocks

**Question.** Can big events (wars, attacks, outbreaks, crises) be found from the data, without a hand made list?

**Method.**

- For each headline word, compare today's share of headline words with its mean and spread over the **previous** 60 days (no look ahead).
- A burst needs at least 5x its normal share, a z score of at least 8, at least 15 headlines and at least 2 outlets.
- Business Insider is excluded because its volume only becomes real in mid 2019, which would create fake bursts.
- Each burst is categorized by the headlines it appears in (trade, war_geo, terror, disease, disaster, financial, politics, death, other), sized by **excess** headlines over its normal level, and moved to the next trading day.

**Why excess headlines and not z scores.** The z score ranks rare names highest (Scalia, Las Vegas). Excess headlines favor big, widely covered events: Brexit, the 2016 election, Brussels, the Iran deal exit, the Syria strikes, the coronavirus travel ban, Hurricane Harvey.

**Found.**

- 375 shock days. Politics (97) and war_geo (80) are the largest categories.
- Core gold headlines mention the event on 50% of trade shock days and 33% of disease days, but almost never for terror, death or disaster.

**Decisions.**

- Drop the `other` category (lists, unexplained words).
- Per day and category keep the largest excess, so several words of one event do not add up.
- Known limit: keyword categories are partly wrong (the 2016 Olympics burst is labeled terror, likely from shooting events; "inauguration" is labeled war_geo). This is accepted for now.

### Fed and US data tiers

**Method.**

- Fed candidates come from three sources: the CNBC Federal Reserve desk, Fed words in the title (Fed, FOMC, Powell, Yellen), or US rates words in the title (Treasuries, yields, rate hikes).
- Data candidates have a US economic release word in the title (inflation, payrolls, GDP, retail sales, ISM ...).
- Titles naming another country or central bank are set aside unless they also name the US.
- 90 design labels (`fed`, `us_data`, `mention`, `foreign`, `noise`) and 30 validation labels.

**Error classes found in the design labels, and the fixes:**

| Error | Example | Fix |
|---|---|---|
| Fed as bank regulator | fines, stress tests, living wills | Excluded from Fed (title regulation words) |
| Treasury Department business | "U.S. Treasury to sell $88 bln in notes" | Excluded unless the title also has yields, bonds or rates |
| Loose rates match | "10-year" in a "10-year plan" | US rates titles need a real rates word |
| Foreign data with no country in the title | Dutch, Kenyan GDP | Needs US words outnumbering foreign ones (at least 2) in the first 1,500 chars |
| Market wraps | FOREX-, GLOBAL MARKETS-, US STOCKS- | Kept as `macro_mention` (tier 2), not core |

After these fixes, relevant precision on the design labels rose from 0.72 to 0.92 (recall 0.94).

**Two more error classes found in the validation labels:**

- "Fed Circuit" is a US appeals court, not the Fed: excluded.
- Foreign central bank stories that mention the Fed ("China raises rates after Fed"): moved to mention.

**Final tiers.**

- `fed_core`: Fed rules pass, no wrap tag, no foreign word in the title.
- `data_core`: data rules pass, no wrap tag, no foreign word in the title.
- `macro_mention`: rules pass but the title is a wrap or names a foreign country.

Counts: 12,018 Fed core, 2,935 data core only, 5,304 mention stories.

**Precision, read carefully.**

| Sample | Core precision | Core recall | Note |
|---|---|---|---|
| Design (90) | 0.85 | 0.85 | Used to build the rules, so optimistic |
| Validation (30) | 0.89 | 1.00 | The last two fixes were written after reading it, so also optimistic |
| Fresh, before the last two fixes | Fed core 0.50 (0.58 relevant); data core 0.92; wraps 1.00 | | The most honest estimate available |

**Decision.** Use Fed core as a noisy attention count, not as a clean label, and expect its true precision to sit between 0.5 and 0.85. A new fresh sample, or an LLM classifier, would be the way to tighten this if Fed attention turns out to matter in the models.

### Gold driver tags

**Question.** What does the gold news say moved gold?

**Method.** Each core gold story is tagged with the drivers its title and first 600 chars mention: fed, dollar, geo, trade, inflation, disease, safe haven, equities, data, physical. "Trade war" is masked from the geo tag. Physical demand needs a phrase such as "India demand" or "Chinese buying"; a bare "China" matched "U.S.-China trade" and was dropped.

**Found (share of core stories per year).**

| Driver | 2016 | 2017 | 2018 | 2019 | 2020 |
|---|---|---|---|---|---|
| dollar | 0.40 | 0.48 | 0.62 | 0.31 | 0.18 |
| fed | 0.37 | 0.30 | 0.28 | 0.31 | 0.17 |
| trade | 0.00 | 0.00 | 0.15 | 0.30 | 0.05 |
| disease | 0.00 | 0.00 | 0.00 | 0.00 | 0.55 |
| safe haven | 0.11 | 0.11 | 0.09 | 0.16 | 0.29 |

The tags follow the known history of these years, a good sign they measure what they claim. They are useful both as features and as a way to explain model behavior later.

## QC7: clean table and saved files

**Method.** One pass applies every rule to the five focus outlets:

1. Drop rows hit by DROP rules.
2. Dedup within outlets (QC2 key).
3. Add flags (`is_brief`, `syndicated_from`, `is_live_page`, `body_usable`).
4. Attach `trade_date`, the gold tiers, the macro tiers and the driver tags.

Flagged rows are kept so each feature can decide how to use them.

**Row waterfall.**

| Step | Rows | Removed |
|---|---|---|
| Raw rows | 2,688,878 | |
| Non empty rows | 2,676,301 | 12,577 |
| Five focus outlets | 1,414,629 | 1,261,672 |
| After DROP rules | 1,405,515 | 9,114 |
| After dedup (clean table) | 1,298,732 | 106,783 |

Inside the clean table:

- 205,196 BRIEF rows
- 55,690 CNBC rows that are Reuters copies
- 515 NYT live pages
- 1,044,753 rows with a usable body (1,207 of them use a recovered body)
- every row has a `trade_date`

**Per outlet.**

| Outlet | Stories per day | Gold core share | Fed core share |
|---|---|---|---|
| Reuters | 501 | 0.56% | 1.2% |
| CNBC | 169 | 1.0% | 2.9% |
| NYT | 228 | 0.01% | 0.24% |
| Business Insider | 49 | 0.03% | 0.15% |
| Economist | 25 | 0.05% | 0.28% |

**Checks on the saved files.** All pass:

- no duplicate `article_id`
- no missing `trade_date`
- no article assigned to a day before its publication date
- one row per outlet and trade date in the daily file
- dates from 2016-01-04 to 2020-04-01

The saved file has 4,861 core gold rows, not the 4,810 stories from QC5. QC5 counted stories by title and date, while the QC7 dedup also compares the body, so wire versions with different text stay as separate rows.

**Body availability and recovery.** Share of core gold stories with a usable body, with the dataset's own bodies:

| Source | 2016 | 2017 | 2018 | 2019 | 2020 |
|---|---|---|---|---|---|
| Reuters gold report | 0.30 | 0.01 | 0.34 | 0.83 | 0.62 |
| CNBC gold desk | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Body rule stories | 0.99 | 0.99 | 0.99 | 0.96 | 0.96 |
| Flash alerts | 0 | 0 | 0 | 0 | 0 |

The gap was in the source data: the Reuters gold report body is null in those rows, while other Reuters wraps such as GLOBAL MARKETS are complete. Every row still had its URL.

**Fill (`studies/news_corpus/fill_reuters_bodies.qmd`).**

- **Method.** For each missing URL the notebook fetches the earliest Wayback Machine copy (trying five Reuters hosts), falling back to the live Reuters page. It extracts the article text with `trafilatura` and accepts it only if it has at least 300 chars and at least 60% of the stored headline's words appear in the page.
- **Validation.** A pilot fetched 10 control URLs whose body the dataset already has. The recovered text matched with median similarity 1.0 (lowest 0.98), so the method returns the right article and version.
- **Result.** 1,226 of 1,227 URLs recovered: 1,173 from the archive and 53 from Reuters. The one miss is an advisory saying there was no report that day.
- **Cleaning.** Page chrome is removed (a currency widget, read time labels, a Reuters footer), and the text before the lede is cut as the QC STRIP rule does. All 1,226 clean bodies start at the lede.
- **Merge.** QC7 joins the recovered bodies on URL. 1,207 stories in the clean table use them; the rest are dedup copies. After the merge, the Reuters gold report has a usable body in 100% of every year, and 96.3% of core gold stories have one (71.5% before).

**Decision.** Gold tone can use full text as well as headlines in every year. Flash alerts stay headline only. `body_source` marks the recovered rows, so any difference between archived and dataset text can be checked later.

## Extension from April 2020 to the present

All the News 2.0 ends in April 2020. The same kinds of news were collected for April 2020 to today and combined in `studies/news_corpus/03_news_2020_2026.qmd`:

- **Collection.** `src/gleams/data/sources/collect_news_2020_2026.py` gathered Reuters archive sitemaps, Kitco reposts and CNBC sitemaps and pages. `src/gleams/data/sources/collect_reuters_archive.py` fetched Reuters gold reports from the Wayback Machine, because Reuters refuses scripted requests. Helpers are in `src/gleams/data/webfetch.py`.
- **Outputs.** `data/processed/news_2020_2026_articles.parquet` (21,097 rows) has the `atn_articles` columns plus `channel`, `trade_date_estimated` and `subsite`. `news_2020_2026_outlet_daily.parquet` holds the daily totals.
- **Same rules.** The QC5 and QC6 tier rules agree with the QC on 1,542 of 1,570 core gold stories in 2019, so the tiers mean the same thing in both periods.
- **Coverage.** A core gold story exists on 97% to 100% of trading days from April 2020 to September 2023, on 60% to 81% from October 2023 to September 2024, and on 84% to 97% from October 2024 onward.
- **Caveats.**
  - Outlet totals come from different collections, so attention shares shift level at April 2020; standardize them within each period.
  - Macro news after 2020 is CNBC only. In 2016 to 2020 it was Reuters plus CNBC.
  - Days with no gold story are missing, not zero. Factiva through Columbia's library could fill the 2023 to 2024 gap; the list of missing days is in `collect_2020/missing_fulltext_days.csv`.

## Limitations

- **Fed core precision** is uncertain (0.5 to 0.85). Use it as a noisy attention count.
- **Event categories** are keyword based and partly wrong (Olympics as terror).
- **Scrape density** changes over time (Reuters 2018H2 to 2019H1 gap, more reports per day in 2019H2). Use shares and flags, never raw counts.
- **Timing**: date only outlets are shifted one day to avoid leaks. Some same day reactions are therefore attributed to the next day.
- **Coverage ends April 2020.** Extending the sample needs another source (GDELT or a news API, see `02_news_sources.md`).
- **Validation sizes are small** (50 gold, 30 macro). The precision figures have wide error bars; with 30 labels, ±0.15 is a fair rough guide.

## Further work

1. Extend the news to 2020 to today: discover Reuters gold report and CNBC gold and Fed URLs (Wayback listings, CNBC sitemaps, GDELT), fetch them with the fill method, and check the 2019 to 2020 overlap against the dataset.
2. Score sentiment for core gold stories (headlines and full text; FinBERT or a lexicon, per `02_news_sources.md`) and build the daily gold tone series.
3. Build the daily news features from the saved files and join them with the macro, flows and price features of the market state.
4. If Fed attention matters in the models, label a fresh Fed sample or compare with an LLM classifier.
