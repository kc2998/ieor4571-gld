"""Probe 4: can full Reuters gold reports for Aug 2020 to Oct 2023 come from Common Crawl or the
Wayback Machine? Neither touches reuters.com (which refuses our requests).

Test months: March 2021 and June 2022. Ground truth: the gold report headlines (URL slugs) in
Reuters' archive sitemaps, already saved by collect_news_2020_2026.py. For each source the probe
lists archived Reuters gold pages, matches them to the ground truth by headline words, counts the
report days covered, and downloads a few pages to check that full text comes out.

Run from the repo root:  uv run python 01_data/probe_fulltext_sources.py
Takes about 10 to 15 minutes (the Common Crawl index is slow). Paste the summary back.
"""

from __future__ import annotations

import gzip
import json
import re
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import trafilatura

from gold.data.webfetch import PoliteSession, wayback_list
from gold.paths import RAW_NEWS

CONTACT = "your_uni@columbia.edu"
TEST_MONTHS = [(2021, 3), (2022, 6)]
OUT = RAW_NEWS / "collect_2020"
s = PoliteSession(CONTACT, delay=2.0, timeout=120)

# Web URL prefixes Reuters used for gold reports in 2020 to 2023 (old site, then the redesign)
PREFIXES = ["reuters.com/markets/commodities/gold-", "reuters.com/article/us-global-precious",
            "reuters.com/article/global-precious", "reuters.com/business/gold-"]


def slug_key(url: str) -> set[str]:
    """Headline words of a URL slug, without story id or date."""
    slug = url.split("?")[0].rstrip("/").split("/")[-1]
    slug = re.sub(r"-id[A-Z]{2}[A-Z0-9]+$", "", slug)
    slug = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", slug)
    return set(w for w in slug.lower().split("-") if len(w) >= 3)


def matches(a: set[str], b: set[str]) -> bool:
    return bool(a and b) and len(a & b) / len(a | b) >= 0.7


# 1. Ground truth: gold report slugs per day from the archive sitemaps (streamed, file is large)
truth = []
months = {f"{y}-{m:02d}" for y, m in TEST_MONTHS}
with open(OUT / "reuters_sitemap_urls.jsonl") as f:
    for line in f:
        if line[9:16] not in months:                     # lines start {"day": "YYYY-MM-DD", ...
            continue
        r = json.loads(line)
        slug = r["url"].rstrip("/").split("/")[-1]
        if slug.startswith("gold-"):
            truth.append({"day": r["day"], "url": r["url"], "key": slug_key(r["url"])})
truth = pd.DataFrame(truth)
print(f"ground truth: {len(truth)} gold report slugs on {truth['day'].nunique()} days "
      f"in {sorted(months)}")

# 2. Common Crawl: crawls from the test month to 12 months after
r = s.get("https://index.commoncrawl.org/collinfo.json")
if r is None or not r.ok:
    raise SystemExit("Common Crawl index did not answer; try again in a few minutes")
collinfo = r.json()


def crawl_date(cid: str) -> date:                      # CC-MAIN-2022-27 -> year 2022, ISO week 27
    y, w = map(int, cid.split("-")[2:4])
    return date.fromisocalendar(y, max(1, min(w, 52)), 1)


found = []
for y, m in TEST_MONTHS:
    start = date(y, m, 1)
    crawls = [c["id"] for c in collinfo
              if re.match(r"CC-MAIN-\d{4}-\d{2}$", c["id"]) and start <= crawl_date(c["id"]) <= start + timedelta(days=400)]
    print(f"\n{y}-{m:02d}: querying {len(crawls)} Common Crawl crawls x {len(PREFIXES)} prefixes")
    for cid in crawls:
        for p in PREFIXES:
            r = s.get(f"https://index.commoncrawl.org/{cid}-index",
                      params={"url": p + "*", "output": "json"})
            if r is None or r.status_code == 404:          # 404 = no captures for this prefix
                continue
            if not r.ok:
                print(f"   {cid} {p}: http {r.status_code}")
                continue
            for line in r.text.splitlines():
                rec = json.loads(line)
                if rec.get("status") == "200":
                    found.append({"source": "commoncrawl", "month": f"{y}-{m:02d}", "url": rec["url"],
                                  "filename": rec["filename"], "offset": int(rec["offset"]),
                                  "length": int(rec["length"])})
    # 3. Wayback: the same prefixes, captured from the month start to a year later
    for p in PREFIXES:
        rows = wayback_list(s, p, start.strftime("%Y%m%d"), (start + timedelta(days=400)).strftime("%Y%m%d"))
        for u, ts in rows or []:
            found.append({"source": "wayback", "month": f"{y}-{m:02d}", "url": u, "ts": ts})

if not found:
    raise SystemExit("neither source listed any Reuters gold pages for the test months")
found = pd.DataFrame(found).drop_duplicates(["source", "url"])
found["key"] = found["url"].map(slug_key)

# 4. Match to the ground truth and count covered report days per source and month
summary = []
truth["month"] = truth["day"].str[:7]
for (src, mon), grp in found.groupby(["source", "month"]):
    t = truth[truth["month"] == mon]
    hit = t[t["key"].map(lambda k: any(matches(k, g) for g in grp["key"]))]
    summary.append({"source": src, "month": mon, "archived_gold_urls": len(grp),
                    "truth_days": t["day"].nunique(), "days_covered": hit["day"].nunique()})
summary = pd.DataFrame(summary)
both = []
for mon in sorted(months):
    t = truth[truth["month"] == mon]
    keys = list(found.loc[found["month"] == mon, "key"])
    both.append({"source": "either", "month": mon, "truth_days": t["day"].nunique(),
                 "days_covered": t[t["key"].map(lambda k: any(matches(k, g) for g in keys))]["day"].nunique()})
summary = pd.concat([summary, pd.DataFrame(both)], ignore_index=True)
summary["share"] = (summary["days_covered"] / summary["truth_days"]).round(2)
print("\nREPORT DAYS COVERED\n" + summary.to_string(index=False))


# 5. Download a few pages from each source and check the text
def from_commoncrawl(rec) -> str:
    rng = f"bytes={rec['offset']}-{rec['offset'] + rec['length'] - 1}"
    r = s.get(f"https://data.commoncrawl.org/{rec['filename']}", headers={"Range": rng})
    if r is None or not r.ok:
        return ""
    raw = gzip.decompress(r.content)
    parts = raw.split(b"\r\n\r\n", 2)                     # WARC headers, HTTP headers, HTML
    return parts[2].decode("utf-8", errors="ignore") if len(parts) == 3 else ""


def from_wayback(rec) -> str:
    r = s.get(f"https://web.archive.org/web/{rec['ts']}id_/{rec['url']}")
    return r.text if r is not None and r.ok else ""


print("\nPAGE CHECKS")
checks = []
for src, fn in (("commoncrawl", from_commoncrawl), ("wayback", from_wayback)):
    sample = found[(found["source"] == src) & found["url"].str.contains("gold-")]
    for _, rec in sample.sample(min(4, len(sample)), random_state=1).iterrows():
        html = fn(rec)
        text = (trafilatura.extract(html, favor_precision=True) or "") if html else ""
        checks.append({"source": src, "url": rec["url"][-70:], "chars": len(text),
                       "has_dateline": "(Reuters)" in text[:600], "start": text[:120].replace("\n", " ")})
        print(f"  {src:11s} {len(text):6,} chars  dateline={'(Reuters)' in text[:600]}  {rec['url'][-60:]}")
        print(f"              {text[:150].replace(chr(10), ' ')}")
pd.DataFrame(checks).to_csv(OUT / "probe_fulltext_checks.csv", index=False)
summary.to_csv(OUT / "probe_fulltext_summary.csv", index=False)
print("\nsaved probe_fulltext_summary.csv and probe_fulltext_checks.csv in", OUT)
