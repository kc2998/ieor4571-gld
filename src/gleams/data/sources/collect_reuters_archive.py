"""Full text of Reuters gold reports from August 2020 to today, through the Wayback Machine
(Reuters itself refuses our requests). Resumable: stop with Ctrl-C, rerun to continue.

  1 listings  Wayback lists of Reuters gold page URLs, quarter by quarter and URL pattern
              (old site: /article/global-precious..., new site: /markets/commodities/gold-...).
              Listings the archive was too busy to answer are retried on the next run.
  2 match     Aug 2020 to Oct 2023: each report in Reuters' archive sitemaps is matched to an
              archived page with the same headline words (Jaccard >= 0.7) dated within 2 days.
              Nov 2023 on: archived new-site pages whose slug starts with "gold-".
  3 pages     Archived pages downloaded as archived ("id_"), text extracted and checked. One page
              per trading day first, then the other versions of the day.
  4 coverage  Share of weekdays per quarter with a full gold report, combining this run, the
              Reuters pages fetched directly in Apr to Jul 2020, and Kitco's reposts.

Run from the repo root, keeping the Mac awake:
    caffeinate -i uv run python src/gleams/data/sources/collect_reuters_archive.py
"""

from __future__ import annotations

import json
import re
import time
from datetime import date, datetime, timedelta

import pandas as pd
import trafilatura

from gleams.data.webfetch import PoliteSession, wayback_list
from gleams.paths import RAW_NEWS

CONTACT = "your_uni@columbia.edu"
OUT = RAW_NEWS / "collect_2020"
LISTINGS = OUT / "archive_listings.jsonl"
PAGES = OUT / "pages_reuters_archive.jsonl"
PREFIXES = ["reuters.com/article/global-precious", "reuters.com/article/us-global-precious",
            "reuters.com/markets/commodities/gold-", "reuters.com/business/gold-"]
FIRST, SITEMAP_END = date(2020, 8, 1), date(2023, 10, 31)
s = PoliteSession(CONTACT, delay=2.0, timeout=120)


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M}] {msg}", flush=True)


def read_jsonl(path):
    if not path.exists():
        return
    with open(path) as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                pass


def append(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def slug_key(url: str) -> frozenset:
    slug = url.split("?")[0].rstrip("/").split("/")[-1]
    slug = re.sub(r"-id[A-Z]{2}[A-Z0-9]+$", "", slug)
    slug = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", slug)
    return frozenset(w for w in slug.lower().split("-") if len(w) >= 3)


def url_date(url: str) -> date | None:
    m = re.search(r"-(\d{4})-(\d{2})-(\d{2})/?$", url.split("?")[0])
    return date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


# ---------------------------------------------------------------------------------------------
# 1. Listings, quarter by quarter (window runs 120 days past the quarter: pages get archived late)
# ---------------------------------------------------------------------------------------------
quarters = []
q = date(2020, 7, 1)
while q <= date.today():
    quarters.append(q)
    q = date(q.year + (q.month == 10), (q.month + 3 - 1) % 12 + 1, 1)
done = {(r["quarter"], r["prefix"]) for r in read_jsonl(LISTINGS) if r.get("done")}
todo = [(q, p) for q in quarters for p in PREFIXES if (q.isoformat(), p) not in done]
log(f"1 listings: {len(todo)} of {len(quarters) * len(PREFIXES)} still to do")
for i, (q, p) in enumerate(todo, 1):
    end = min(date.today(), q + timedelta(days=92 + 120))
    rows = wayback_list(s, p, q.strftime("%Y%m%d"), end.strftime("%Y%m%d"))
    if rows is None:
        log(f"   {q} {p}: archive did not answer, will retry on the next run")
        continue
    append(LISTINGS, [{"quarter": q.isoformat(), "prefix": p, "url": u.split("?")[0], "ts": ts}
                      for u, ts in rows] + [{"quarter": q.isoformat(), "prefix": p, "done": True}])
    if i % 10 == 0 or i == len(todo):
        log(f"   listings {i}/{len(todo)}")

# Earliest capture per URL across all listings = closest to publication
arch: dict[str, str] = {}
for r in read_jsonl(LISTINGS):
    if r.get("url") and (r["url"] not in arch or r["ts"] < arch[r["url"]]):
        arch[r["url"]] = r["ts"]
arch_df = pd.DataFrame({"url": list(arch), "ts": list(arch.values())})
arch_df["key"] = arch_df["url"].map(slug_key)
arch_df["date"] = [url_date(u) or date(int(t[:4]), int(t[4:6]), int(t[6:8]))
                   for u, t in zip(arch_df["url"], arch_df["ts"])]
log(f"   {len(arch_df):,} archived Reuters gold URLs in total")

# ---------------------------------------------------------------------------------------------
# 2. Match: sitemap reports (Aug 2020 to Oct 2023) to archived pages; new-site pages after that
# ---------------------------------------------------------------------------------------------
truth = []
with open(OUT / "reuters_sitemap_urls.jsonl") as f:
    for line in f:
        day = line[9:19]
        if "/gold-" not in line or not ("2020-08-01" <= day <= SITEMAP_END.isoformat()):
            continue
        r = json.loads(line)
        if r["url"].rstrip("/").split("/")[-1].startswith("gold-"):
            truth.append({"day": date.fromisoformat(day), "sitemap_url": r["url"], "key": slug_key(r["url"])})
by_date: dict[date, list] = {}
for rec in arch_df.itertuples():
    by_date.setdefault(rec.date, []).append(rec)

queue, seen = [], set()
for t in truth:
    best, score = None, 0.0
    for d in range(-2, 3):
        for rec in by_date.get(t["day"] + timedelta(d), []):
            j = len(t["key"] & rec.key) / len(t["key"] | rec.key) if t["key"] and rec.key else 0
            if j > score:
                best, score = rec, j
    if best is not None and score >= 0.7 and best.url not in seen:
        seen.add(best.url)
        queue.append({"day": t["day"].isoformat(), "url": best.url, "ts": best.ts,
                      "hint": " ".join(sorted(t["key"])), "sitemap_url": t["sitemap_url"], "match": round(score, 2)})
n_truth_days = len({t["day"] for t in truth})
log(f"2 match: {len(truth):,} sitemap reports on {n_truth_days} days; "
    f"{len(queue):,} matched to archived pages on {len({q['day'] for q in queue})} days")

new_site = arch_df[(arch_df["date"] > SITEMAP_END) & arch_df["url"].str.contains(r"/gold-", regex=True)]
for rec in new_site.itertuples():
    if rec.url not in seen:
        seen.add(rec.url)
        queue.append({"day": rec.date.isoformat(), "url": rec.url, "ts": rec.ts,
                      "hint": " ".join(sorted(rec.key)), "sitemap_url": None, "match": None})
log(f"   plus {len(new_site):,} new-site gold pages after Oct 2023")

# One page per day first (coverage early), then the remaining versions
queue = pd.DataFrame(queue)
queue["first_of_day"] = ~queue.duplicated("day")
queue = queue.sort_values(["first_of_day", "day"], ascending=[False, True]).to_dict("records")

# ---------------------------------------------------------------------------------------------
# 3. Pages
# ---------------------------------------------------------------------------------------------
def words(x: str) -> set:
    return set(re.findall(r"[a-z]{4,}", x.lower()))


retry = ("no_answer", "http_429", "http_5")
done_urls = {r["url"] for r in read_jsonl(PAGES) if r.get("ok") or not str(r.get("reason")).startswith(retry)}
todo = [q for q in queue if q["url"] not in done_urls]
log(f"3 pages: {len(todo):,} to fetch ({len(done_urls):,} already done)")
n_ok, t0 = 0, time.time()
try:
    for i, qq in enumerate(todo, 1):
        r = s.get(f"https://web.archive.org/web/{qq['ts']}id_/{qq['url']}")
        if r is None:
            res = {"ok": False, "reason": "no_answer"}
        elif not r.ok:
            res = {"ok": False, "reason": f"http_{r.status_code}"}
        else:
            text = trafilatura.extract(r.text, include_comments=False, include_tables=False, favor_precision=True) or ""
            meta = trafilatura.extract_metadata(r.text)
            title = (meta.title if meta and meta.title else "") or ""
            hw = words(qq["hint"])
            match = len(hw & words(title + " " + text[:800])) / len(hw) if hw else 0
            ok = len(text) >= 300 and match >= 0.5
            res = {"ok": ok, "reason": "ok" if ok else ("short" if len(text) < 300 else "mismatch"),
                   "n_chars": len(text), "page_title": title, "text": text}
        append(PAGES, [{**qq, **res, "fetched_at": datetime.now().isoformat(timespec="seconds")}])
        n_ok += res["ok"]
        if i % 25 == 0 or i == len(todo):
            eta = (time.time() - t0) / i * (len(todo) - i) / 60
            log(f"   pages {i:,}/{len(todo):,}  ok {n_ok / i:.0%}  ~{eta:.0f} min left")
except KeyboardInterrupt:
    log("stopped; rerun to continue")
    raise SystemExit

# ---------------------------------------------------------------------------------------------
# 4. Coverage: weekdays per quarter with a full gold report from any source
# ---------------------------------------------------------------------------------------------
full_days = {}
for name, path in (("archive", PAGES), ("reuters_direct", OUT / "pages_reuters.jsonl"),
                   ("kitco", OUT / "pages_kitco.jsonl"), ("reuters_wayback", OUT / "pages_reuters_wayback.jsonl")):
    full_days[name] = {date.fromisoformat(r["day"]) for r in read_jsonl(path)
                       if r.get("ok") and r.get("day") and "gold" in (r.get("url") or "")}
wk = pd.bdate_range(date(2020, 4, 1), date.today())
cov = pd.DataFrame({name: wk.isin(list(days)) for name, days in full_days.items()}, index=wk)
cov["any"] = cov.any(axis=1)
table = cov.groupby(cov.index.to_period("Q")).mean().round(2)
log("4 coverage: share of weekdays with a full gold report\n" + table.to_string())
table.to_csv(OUT / "coverage_by_quarter.csv")
log(f"done. Pages in {PAGES.name}, coverage in coverage_by_quarter.csv")
