"""Probe 5: Wayback only, strict check. Are full Reuters gold reports for 2021 and 2022 in the
Wayback Machine, on the right day, with readable text?

Same test months and ground truth as probe 4 (Reuters archive sitemap headlines). A ground truth
report counts as found only if an archived page has the same headline words (Jaccard >= 0.7) AND
its date (from the URL, else the capture date) is within 2 days of the report. Then a few matched
pages are downloaded and their text checked.

Part 2 measures the recent period (Dec 2023 to Sep 2026) against weekdays, Wayback plus Kitco.

Run from the repo root:  uv run python 01_data/probe_fulltext_wayback.py
About 10 to 15 minutes. Paste the whole output back.
"""

from __future__ import annotations

import json
import re
import traceback
from datetime import date, timedelta

import pandas as pd
import trafilatura

from gold.data.webfetch import PoliteSession, wayback_list
from gold.paths import RAW_NEWS

CONTACT = "your_uni@columbia.edu"
TEST_MONTHS = [(2021, 3), (2022, 6)]
OUT = RAW_NEWS / "collect_2020"
PREFIXES = ["reuters.com/markets/commodities/gold-", "reuters.com/article/us-global-precious",
            "reuters.com/article/global-precious", "reuters.com/business/gold-"]
s = PoliteSession(CONTACT, delay=2.0, timeout=120)


def slug_key(url: str) -> frozenset[str]:
    slug = url.split("?")[0].rstrip("/").split("/")[-1]
    slug = re.sub(r"-id[A-Z]{2}[A-Z0-9]+$", "", slug)
    slug = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", slug)
    return frozenset(w for w in slug.lower().split("-") if len(w) >= 3)


def page_date(url: str, ts: str) -> date:
    m = re.search(r"-(\d{4})-(\d{2})-(\d{2})/?$", url.split("?")[0])
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return date(int(ts[:4]), int(ts[4:6]), int(ts[6:8]))          # capture date


# 1. Ground truth from the archive sitemaps (streamed)
months = {f"{y}-{m:02d}" for y, m in TEST_MONTHS}
truth = []
with open(OUT / "reuters_sitemap_urls.jsonl") as f:
    for line in f:
        if line[9:16] not in months:
            continue
        r = json.loads(line)
        if r["url"].rstrip("/").split("/")[-1].startswith("gold-"):
            truth.append({"day": date.fromisoformat(r["day"]), "url": r["url"], "key": slug_key(r["url"])})
truth = pd.DataFrame(truth)
print(f"ground truth: {len(truth)} report slugs on {truth['day'].nunique()} days")

# 2. Wayback listings: the month start to 60 days after (captures of a page come soon after it)
found = []
for y, m in TEST_MONTHS:
    start = date(y, m, 1)
    for p in PREFIXES:
        rows = wayback_list(s, p, start.strftime("%Y%m%d"), (start + timedelta(days=90)).strftime("%Y%m%d"))
        print(f"  {y}-{m:02d} {p:42s} {'no answer' if rows is None else f'{len(rows):,} URLs'}")
        for u, ts in rows or []:
            found.append({"url": u.split("?")[0], "ts": ts})
found = pd.DataFrame(found).drop_duplicates("url")
found["key"] = found["url"].map(slug_key)
found["date"] = [page_date(u, t) for u, t in zip(found["url"], found["ts"])]
found.to_csv(OUT / "probe_wayback_found.csv", index=False)

# 3. Strict match: same headline words AND date within 2 days
by_date = {}
for rec in found.itertuples():
    by_date.setdefault(rec.date, []).append(rec)


def best_match(row):
    best, score = None, 0.0
    for d in range(-2, 3):
        for rec in by_date.get(row.day + timedelta(d), []):
            j = len(row.key & rec.key) / len(row.key | rec.key) if row.key and rec.key else 0
            if j > score:
                best, score = rec, j
    return (best, score) if score >= 0.7 else (None, score)


res = [best_match(r) for r in truth.itertuples()]
truth["match_url"] = [b.url if b is not None else None for b, _ in res]
truth["match_ts"] = [b.ts if b is not None else None for b, _ in res]
truth["score"] = [round(sc, 2) for _, sc in res]
truth["month"] = truth["day"].map(lambda d: d.strftime("%Y-%m"))
summ = truth.groupby("month").apply(lambda g: pd.Series({
    "report_days": g["day"].nunique(),
    "days_with_full_page": g.loc[g["match_url"].notna(), "day"].nunique(),
    "reports_matched": f"{g['match_url'].notna().sum()} of {len(g)}"}))
print("\nSTRICT MATCH (same words, date within 2 days)\n" + summ.to_string())

print("\nSAMPLE PAIRS (sitemap headline -> archived page)")
for r in truth[truth["match_url"].notna()].sample(6, random_state=3).itertuples():
    print(f"  {r.day}  {'-'.join(sorted(r.key))[:60]}")
    print(f"     -> {r.match_url[-90:]}  (score {r.score})")

# 4. Download 3 matched pages per month and check the text
print("\nPAGE CHECKS")
for mon, g in truth[truth["match_url"].notna()].groupby("month"):
    for r in g.sample(min(3, len(g)), random_state=5).itertuples():
        try:
            resp = s.get(f"https://web.archive.org/web/{r.match_ts}id_/{r.match_url}")
            html = resp.text if resp is not None and resp.ok else ""
            text = (trafilatura.extract(html, favor_precision=True) or "") if html else ""
            print(f"  {mon} {len(text):6,} chars  dateline={'(Reuters)' in text[:700]}  "
                  f"status={resp.status_code if resp is not None else 'none'}  {r.match_url[-60:]}")
            print(f"        {text[:160].replace(chr(10), ' ')}")
        except Exception:
            print(f"  {mon} ERROR on {r.match_url}\n{traceback.format_exc()}")
truth.drop(columns="key").to_csv(OUT / "probe_wayback_matches.csv", index=False)
print("\nsaved probe_wayback_found.csv and probe_wayback_matches.csv in", OUT)


# ---------------------------------------------------------------------------------------------
# Part 2: after October 2023 (no Reuters sitemap). Yardstick = weekdays. Sources: Wayback copies of
# Reuters' new-site gold pages (captures up to today) and Kitco's reposts (saved by the collection run)
# ---------------------------------------------------------------------------------------------
RECENT_MONTHS = [(2023, 12), (2024, 6), (2025, 6), (2026, 9)]
print("\n\nPART 2: RECENT MONTHS (share of weekdays with a gold report)")

kitco_days = set()
kfile = OUT / "kitco_off_the_wire.xml"
if kfile.exists():
    for d, slug in re.findall(r"/off-the-wire/(\d{4}-\d{2}-\d{2})/((?:precious-)?gold-[^<\s/]*)", kfile.read_text()):
        kitco_days.add(date.fromisoformat(d))

rows, recent_pages = [], []
for y, m in RECENT_MONTHS:
    start = date(y, m, 1)
    end = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    listed = wayback_list(s, "reuters.com/markets/commodities/gold-", start.strftime("%Y%m%d"),
                          date.today().strftime("%Y%m%d"))
    wb_days = set()
    for u, ts in listed or []:
        mm = re.search(r"-(\d{4})-(\d{2})-(\d{2})/?$", u.split("?")[0])
        if mm:
            d = date(int(mm.group(1)), int(mm.group(2)), int(mm.group(3)))
            if start <= d <= end:
                wb_days.add(d)
                recent_pages.append((f"{y}-{m:02d}", u.split("?")[0], ts))
    weekdays = set(pd.bdate_range(start, end).date)
    kd = kitco_days & weekdays
    rows.append({"month": f"{y}-{m:02d}", "weekdays": len(weekdays),
                 "wayback": f"{len(wb_days & weekdays) / len(weekdays):.0%}",
                 "kitco": f"{len(kd) / len(weekdays):.0%}",
                 "either": f"{len((wb_days | kitco_days) & weekdays) / len(weekdays):.0%}",
                 "wayback_listing": "no answer" if listed is None else f"{len(listed):,} URLs"})
print(pd.DataFrame(rows).to_string(index=False))

print("\nPAGE CHECKS (recent, Wayback)")
rp = pd.DataFrame(recent_pages, columns=["month", "url", "ts"]).drop_duplicates("url")
for mon, g in rp.groupby("month"):
    for r in g.sample(min(2, len(g)), random_state=7).itertuples():
        try:
            resp = s.get(f"https://web.archive.org/web/{r.ts}id_/{r.url}")
            html = resp.text if resp is not None and resp.ok else ""
            text = (trafilatura.extract(html, favor_precision=True) or "") if html else ""
            print(f"  {mon} {len(text):6,} chars  dateline={'(Reuters)' in text[:700]}  {r.url[-70:]}")
            print(f"        {text[:160].replace(chr(10), ' ')}")
        except Exception:
            print(f"  {mon} ERROR on {r.url}\n{traceback.format_exc()}")
