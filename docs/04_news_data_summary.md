# News data: summary statistics

What the project's news data holds, January 2016 to November 2026. All numbers come from the two article files, stacked with `gleams.features.news.load_articles()`. Years are by `trade_date`, the trading day a story can first affect. 2026 runs to November 20.

How the data was built is in `03_news_qc_report.md` (method and every decision), `studies/news_corpus/02_all_the_news_qc.qmd` (2016 to 2020) and `studies/news_corpus/03_news_2020_2026.qmd` (2020 to today).

## At a glance

| | |
|---|---|
| Stories kept | **49,638** (gold or macro related; all other news is dropped) |
| Period | 2016-01-04 to 2026-11-20 |
| Outlets | Reuters 24,646 · CNBC 23,168 · NYT 1,095 · Business Insider 297 · Kitco 281 · Economist 151 |
| Core gold stories | **10,654** (price and flows) |
| Fed core stories | **18,362** |
| Trading days with a core gold story | 100% in 2016 to 2022, 81% to 93% from 2023 |

## 1. Sources

| Period | Source | What it gives | File (in `data/processed/`) |
|---|---|---|---|
| Jan 2016 to Apr 2020 | All the News 2.0: Reuters, CNBC, NYT, Economist, Business Insider | Headline and full text of every story; missing Reuters gold report bodies recovered from the Wayback Machine | `atn_articles.parquet` (28,541 rows) |
| Apr 2020 to Oct 2023 | Reuters archive sitemaps | Every Reuters headline (from the URL); full text from archived pages for most gold reports | `news_2020_2026_articles.parquet` (21,097 rows) |
| 2023 to today | Kitco "off the wire" | Reposts of Reuters gold stories (counted as Reuters) and Kitco's own gold stories | same |
| Apr 2020 to today | CNBC daily sitemaps | Every CNBC headline; full text for gold and Fed stories | same |

Where the 2020 onward rows come from: CNBC sitemap 13,535 · Reuters sitemap 5,917 · Kitco 1,573 (1,292 Reuters reposts, 281 Kitco's own) · Wayback copies of Reuters 72.

## 2. Stories per year and outlet

| Year | Reuters | CNBC | NYT | Business Insider | Economist | Kitco | **Total** |
|---|---|---|---|---|---|---|---|
| 2016 | 3,805 | 2,507 | 295 | 39 | 40 | | **6,686** |
| 2017 | 3,153 | 1,981 | 235 | 19 | 35 | | **5,423** |
| 2018 | 3,030 | 1,807 | 235 | 7 | 24 | | **5,103** |
| 2019 | 5,627 | 2,650 | 253 | 161 | 43 | | **8,734** |
| 2020 | 3,130 | 2,065 | 77 | 71 | 9 | | **5,352** |
| 2021 | 1,634 | 1,899 | | | | | **3,533** |
| 2022 | 1,577 | 2,862 | | | | | **4,439** |
| 2023 | 1,469 | 2,101 | | | | 4 | **3,574** |
| 2024 | 318 | 1,971 | | | | 73 | **2,362** |
| 2025 | 547 | 1,917 | | | | 109 | **2,573** |
| 2026 | 356 | 1,408 | | | | 95 | **1,859** |
| **Total** | **24,646** | **23,168** | **1,095** | **297** | **151** | **281** | **49,638** |

NYT, Business Insider and the Economist exist only in All the News (to April 2020). Reuters falls after 2023 because its sitemaps end in October 2023; from then on Reuters gold stories come only through Wayback copies and Kitco reposts, and Reuters macro stories are not available. Story counts are not comparable across these source changes: use shares within each period, not raw counts.

## 3. Categories

A story can carry several flags (1,095 stories are both gold and macro).

| Category | Meaning | Example headline | Stories |
|---|---|---|---|
| **Gold core** | The gold price and flows: says something about where gold is going | `Gold edges higher as gloomy U.S. jobs data dents dollar` | 10,654 |
| **Gold broad only** | Gold industry: miners, projects, companies | `Gold Fields cuts output forecast after bad weather hits new Chile mine` | 6,299 |
| **Fed core** | Fed policy and officials, US rates and Treasury yields | `Fed's Mester says 'we'll have some strengthening in the second half of the year'` | 18,362 |
| **US data only** | US economic releases (inflation, jobs, GDP, retail sales), not already Fed | `U.S. housing starts drop; automobiles undercut factory output` | 3,626 |
| **Macro mention** | Market wraps and foreign stories that mention the Fed or US data | `FOREX-Dollar holds firm against major peers after Fed Chairman's comments` | 11,792 |

Precision from hand labels: gold core about 93%, gold broad about 89% gold related, US data core about 92%. Fed core is the noisiest (between 50% and 85%), so it is best used as an attention count. Hand labels: 150 gold and 120 macro stories in `data/processed/qc5_*` and `qc6_*`.

**By year**

| Year | Gold core | Gold broad only | Fed core | US data only | Macro mention | All stories |
|---|---|---|---|---|---|---|
| 2016 | 1,042 | 830 | 3,143 | 629 | 1,309 | 6,686 |
| 2017 | 878 | 703 | 2,491 | 584 | 973 | 5,423 |
| 2018 | 846 | 551 | 2,368 | 605 | 893 | 5,103 |
| 2019 | 1,589 | 1,295 | 3,390 | 859 | 1,944 | 8,734 |
| 2020 | 1,521 | 991 | 1,540 | 342 | 1,014 | 5,352 |
| 2021 | 1,044 | 644 | 809 | 88 | 957 | 3,533 |
| 2022 | 1,013 | 602 | 1,056 | 157 | 1,614 | 4,439 |
| 2023 | 1,071 | 453 | 911 | 113 | 1,028 | 3,574 |
| 2024 | 439 | 57 | 951 | 91 | 843 | 2,362 |
| 2025 | 700 | 99 | 929 | 105 | 750 | 2,573 |
| 2026 | 511 | 74 | 774 | 53 | 467 | 1,859 |

**By outlet**

| Outlet | Gold core | Gold broad only | Fed core | US data only | Macro mention | All |
|---|---|---|---|---|---|---|
| Reuters | 8,109 | 4,827 | 6,551 | 1,157 | 4,706 | 24,646 |
| CNBC | 2,336 | 852 | 11,076 | 2,248 | 7,043 | 23,168 |
| Kitco (own stories) | 155 | 126 | | | | 281 |
| NYT | 24 | 307 | 584 | 152 | 31 | 1,095 |
| Business Insider | 16 | 152 | 78 | 48 | 4 | 297 |
| Economist | 14 | 35 | 73 | 21 | 8 | 151 |

Gold news is essentially Reuters (76% of core gold) plus CNBC; the other outlets mention gold mostly in passing. Fed news is mostly CNBC (60%) and Reuters, and after April 2020 it is CNBC only.

## 4. Where core gold stories come from

| Year | Reuters daily gold report | CNBC gold desk | SPOT GOLD flash alerts | Other gold stories (body rule) |
|---|---|---|---|---|
| 2016 | 444 | 319 | 11 | 268 |
| 2017 | 405 | 288 | 3 | 182 |
| 2018 | 402 | 265 | 1 | 178 |
| 2019 | 800 | 267 | 101 | 421 |
| 2020 | 1,071 | 68 | 32 | 350 |
| 2021 | 999 | | | 45 |
| 2022 | 977 | | 1 | 35 |
| 2023 | 865 | | | 206 |
| 2024 | 244 | | | 195 |
| 2025 | 354 | | 1 | 345 |
| 2026 | 244 | | | 267 |

The Reuters daily gold report (`PRECIOUS-Gold ...`) is the backbone: it says what gold did that day and why. Its count rises in 2019 to 2022 because those sources keep each update of the day's report. CNBC's gold desk existed until 2020; after that, CNBC gold stories are occasional features. Core gold stories per trading day: 3.4 to 6.3 in 2016 to 2023, 1.7 to 2.8 from 2024.

## 5. Coverage: share of GLD trading days with news

| Year | Trading days | Core gold story | Reuters gold report | Core gold with full text | Fed core story |
|---|---|---|---|---|---|
| 2016 | 252 | 100% | 87% | 100% | 99% |
| 2017 | 251 | 100% | 84% | 100% | 99% |
| 2018 | 251 | 100% | 85% | 100% | 99% |
| 2019 | 252 | 100% | 95% | 100% | 100% |
| 2020 | 253 | 100% | 99% | 87% | 98% |
| 2021 | 252 | 99% | 99% | 93% | 100% |
| 2022 | 251 | 100% | 100% | 78% | 98% |
| 2023 | 250 | 90% | 88% | 71% | 99% |
| 2024 | 252 | 81% | 65% | 81% | 100% |
| 2025 | 250 | 93% | 87% | 93% | 98% |
| 2026 | 217 | 90% | 81% | 90% | 100% |

The weakest stretch is October 2023 to September 2024 (60% to 81% of days by quarter): Reuters' sitemaps end in October 2023 and Kitco's reposts only become regular in late 2024. A day without a gold story is missing data, not a quiet day. Headlines exist for every story; full text exists for 96% of core gold stories in 2016 to 2020 and 71% from 2020 on (median length about 2,500 and 1,960 characters).

## 6. Why gold moved: driver tags

Share of core gold stories whose headline or opening mentions each driver:

| Year | Fed | Dollar | Geopolitics | Trade | Inflation | Disease | Safe haven | Equities | Data | Physical demand |
|---|---|---|---|---|---|---|---|---|---|---|
| 2016 | 38% | 40% | 3% | 0% | 4% | 0% | 11% | 26% | 19% | 14% |
| 2017 | 31% | 49% | 15% | 0% | 6% | 0% | 11% | 14% | 16% | 7% |
| 2018 | 28% | 62% | 16% | 15% | 6% | 0% | 9% | 18% | 12% | 16% |
| 2019 | 31% | 31% | 13% | 30% | 3% | 0% | 16% | 23% | 22% | 21% |
| 2020 | 14% | 31% | 10% | 2% | 2% | 47% | 20% | 22% | 9% | 10% |
| 2021 | 46% | 62% | 1% | 0% | 30% | 12% | 14% | 6% | 29% | 1% |
| 2022 | 54% | 58% | 5% | 0% | 24% | 0% | 9% | 4% | 19% | 2% |
| 2023 | 59% | 47% | 2% | 0% | 21% | 0% | 9% | 6% | 34% | 5% |
| 2024 | 61% | 31% | 22% | 2% | 22% | 1% | 18% | 16% | 42% | 19% |
| 2025 | 40% | 29% | 26% | 36% | 15% | 0% | 32% | 18% | 21% | 23% |
| 2026 | 45% | 32% | 40% | 6% | 32% | 1% | 13% | 14% | 20% | 21% |
| **All** | 38% | 43% | 11% | 9% | 13% | 8% | 14% | 16% | 21% | 12% |

The tags follow known history: the 2018 to 2019 trade war, COVID in 2020, inflation and the Fed hiking cycle in 2021 to 2024, tariffs in 2025, and rising geopolitical tension in 2026. The dollar and the Fed are the most frequent drivers overall.

## 7. Event shocks (2016 to April 2020)

Days with a sudden burst of headline words (a word at 5 times its usual share of headlines, seen in 2 or more outlets), sized by how many extra headlines it produced. 375 shock days (in `atn_events_daily.parquet`):

| Category | Shock days | Examples |
|---|---|---|
| Politics | 97 | Brexit vote, 2016 election, government shutdown |
| War and geopolitics | 80 | Syria strikes, North Korea, Iran deal exit |
| Terror | 51 | Brussels, London, Istanbul, Nice attacks |
| Financial | 45 | Deutsche Bank, Boeing |
| Trade | 38 | Tariffs, US China truce |
| Disaster | 22 | Hurricanes Harvey and Irma |
| Death | 21 | Deaths of public figures |
| Disease | 21 | Coronavirus travel ban |

Categories come from keywords in the surrounding headlines and are partly noisy (for example, an Olympics burst labeled terror). Gold headlines mention the event on half of trade shock days and a third of disease days, almost never for terror or disasters. Extending event shocks past April 2020 is still to do.

## 8. Caveats

- **Source changes at April 2020 and October 2023.** Outlets and collection methods differ by period, so raw counts and attention shares change level at those dates. Standardize within each period.
- **Macro news after April 2020 is CNBC only**, against Reuters and CNBC before.
- **Fed core precision is uncertain** (50% to 85%); treat it as an attention count.
- **Missing days are missing**, not zero, especially in October 2023 to September 2024.
- **Timing:** sources without a publication time are assigned to the next trading day, so a story can never leak into an earlier day.

## How to load

```python
from gleams.features.news import load_articles

arts = load_articles()                  # 49,638 stories, 2016 to today
gold = arts[arts["gold_core"]]          # core gold stories
fed = arts[arts["fed_core"]]            # Fed core stories
```
