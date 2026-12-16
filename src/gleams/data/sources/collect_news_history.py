"""Gold news before 2016 (default 2006 to 2015), to extend the headline file back through the 2011 peak and the
2012 to 2015 bear market. One script, one step per source, then a build step:

    uv run python src/gleams/data/sources/collect_news_history.py probe       # coverage of every source, about 10 to 30 min
    uv run python src/gleams/data/sources/collect_news_history.py labels      # Sinha and Khandait gold headlines (local copy)
    caffeinate -i uv run python src/gleams/data/sources/collect_news_history.py reuters --reports-only   # Reuters via the Wayback Machine
    uv run python src/gleams/data/sources/collect_news_history.py nyt         # needs NYT_API_KEY (developer.nytimes.com)
    uv run python src/gleams/data/sources/collect_news_history.py guardian    # needs GUARDIAN_API_KEY (open-platform.theguardian.com)
    uv run python src/gleams/data/sources/collect_news_history.py build       # -> data/processed/news_2006_2015_articles.parquet

Sources
  labels    10,570 hand labeled gold headlines, 2000 to 2019 (Sinha and Khandait 2020; CC BY-NC-ND 4.0, used for
            analysis only, not redistributed). Mostly MarketWatch and Indian business press. Headlines only.
  reuters   Reuters itself refuses our requests, so, as in collect_reuters_archive.py, archived copies from the
            Internet Archive: gold story URLs are listed per quarter on reuters.com and its uk and in editions, one
            capture per story id is downloaded (2 s apart), and title and text are extracted. Resumable.
  nyt       NYT Archive API, one call per month (10 a minute allowed), filtered locally to gold stories.
  guardian  Guardian Content API, gold and bullion searches in the business and money sections, with body text.
Each step writes data/raw/news/history/<source>.parquet (Reuters also keeps resumable .jsonl files); build
merges what exists, tags gold tiers and drivers with the same rules as the 2016+ files (gleams.data.news_rules),
and maps each story to the next GLD trading day (no look-ahead), with the columns of atn_articles.parquet.
Every step accepts --start and --end years.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from datetime import date, datetime

import pandas as pd

from gleams.data.news_rules import GOLD_RE, NOISE_WORDS_RE, tag_gold
from gleams.data.webfetch import PoliteSession, reuters_story_id, wayback_list
from gleams.paths import PROCESSED, RAW, RAW_NEWS, REPO_ROOT

CONTACT = "your_uni@columbia.edu"
OUT = RAW_NEWS / "history"
FINAL = PROCESSED / "news_2006_2015_articles.parquet"
LABEL_DIR = RAW_NEWS / "gold_headline_labels"
LABEL_REPO = "SaguaroCapital/sentiment-analysis-in-commodity-market-gold"
REUTERS_HOSTS = ["www.reuters.com", "uk.reuters.com", "in.reuters.com"]   # ca.reuters.com: nothing archived (probe, Dec 2026)
# slug words of gold stories; old slug-less URLs are reachable only through these section names
REUTERS_URL_RE = r".*(precious|gold|bullion|GCA-Commodities|commoditiesNews|metalsNews).*"
PUBLISHER = {"marketwatch.com": "MarketWatch", "economictimes.indiatimes.com": "Economic Times",
             "moneycontrol.com": "Moneycontrol", "thehindubusinessline.com": "Hindu BusinessLine",
             "metalsdaily.com": "MetalsDaily", "investing.com": "Investing.com", "reuters.com": "Reuters"}


def env_key(name: str) -> str | None:
    """API key from the environment or the repo's .env file (gitignored)."""
    if os.environ.get(name):
        return os.environ[name]
    f = REPO_ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == name:
                return v.strip().strip('"').strip("'")
    return None


def is_gold_title(t: pd.Series) -> pd.Series:
    tl = t.fillna("").str.lower()
    return tl.str.contains(GOLD_RE) & ~tl.str.contains(NOISE_WORDS_RE)


def aid(prefix: str, *parts) -> str:
    return prefix + "_" + hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:12]


def weekly_coverage(days: pd.Series, start: int, end: int) -> pd.DataFrame:
    """Per year: stories, and the share of Friday weeks with at least 1 and at least 3 stories."""
    d = pd.to_datetime(days); d = d[(d.dt.year >= start) & (d.dt.year <= end)]
    allw = pd.period_range(f"{start}-01-07", f"{end}-12-31", freq="W-FRI"); allw = allw[[w.end_time.year <= end for w in allw]]
    n = d.dt.to_period("W-FRI").value_counts().reindex(allw).fillna(0)
    yr = pd.Series([w.end_time.year for w in allw], index=allw)
    return pd.DataFrame({"stories": d.dt.year.value_counts().reindex(range(start, end + 1)).fillna(0).astype(int),
                         "weeks >=1": n.ge(1).groupby(yr).mean().round(2), "weeks >=3": n.ge(3).groupby(yr).mean().round(2),
                         "median per week": n.groupby(yr).median()})


# ---------------------------------------------------------------- labels
def load_labels() -> pd.DataFrame:
    if not any(LABEL_DIR.rglob("*.parquet")):
        from huggingface_hub import snapshot_download
        snapshot_download(LABEL_REPO, repo_type="dataset", local_dir=LABEL_DIR)
    return pd.concat([pd.read_parquet(f) for f in sorted(LABEL_DIR.rglob("*.parquet"))], ignore_index=True)


def step_labels(a) -> None:
    lab = load_labels()
    host = lab["URL"].str.extract(r"https?://(?:www\.)?([^/]+)")[0].fillna("")
    out = pd.DataFrame({
        "article_id": [aid("skh", u, t) for u, t in zip(lab["URL"], lab["News"])],
        "publication": host.map(lambda h: PUBLISHER.get(h, h)), "section": "gold headlines (Sinha and Khandait)",
        "title": lab["News"].astype(str).str.strip(), "url": lab["URL"], "article_clean": None,
        "day": pd.to_datetime(lab["Dates"], dayfirst=True, errors="coerce").dt.date, "source": "labels"})
    out = out.dropna(subset=["day"]); out = out[(pd.to_datetime(out.day).dt.year >= a.start) & (pd.to_datetime(out.day).dt.year <= a.end)]
    out = out.drop_duplicates("article_id")
    OUT.mkdir(parents=True, exist_ok=True); out.to_parquet(OUT / "labels.parquet", index=False)
    print(f"labels: {len(out):,} headlines {a.start}-{a.end} -> {OUT / 'labels.parquet'}")
    print(weekly_coverage(out.day, a.start, a.end).to_string())


# ---------------------------------------------------------------- reuters (Wayback Machine)
def url_day(url: str) -> date | None:
    m = re.search(r"/(20\d\d)/(\d\d)/(\d\d)/", url) or re.search(r"id[A-Z]{2}[A-Z0-9]+?(20\d\d)(\d\d)(\d\d)$", url.split("?")[0])
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    except ValueError:
        return None


# Narrow URL prefixes: the archive answers these quickly. A broad "reuters.com/article/" query times out.
#   slug prefixes  gold report URLs whose path starts with the story slug (about 2011 on)
#   date paths     /article/YYYY/MM/DD/<slug>-id... (about 2008 to 2014), listed month by month, gold words filtered
#   sections       slug-less older URLs that sit under a commodities section name
SLUG_PREFIXES = ["global-precious", "us-global-precious", "markets-precious", "us-markets-precious", "precious-",
                 "us-precious", "gold-", "us-gold-", "markets-gold", "us-markets-gold", "markets-bullion"]
SECTION_PREFIXES = ["GCA-Commodities/", "commoditiesNews/", "metalsNews/"]


def reuters_queries(start: int, end: int, months=None) -> list[tuple[str, str, str, str, str | None]]:
    """(host, prefix, from, to, url_regex) for every query of the listing. months: only these (y, m) for date paths."""
    q = []
    for host in REUTERS_HOSTS:
        for p in SLUG_PREFIXES + SECTION_PREFIXES:
            q.append((host, f"{host}/article/{p}", f"{start}0101", f"{end + 1}0630", None))
        ym = months if months is not None else [(y, m) for y in range(max(start, 2007), min(end, 2015) + 1) for m in range(1, 13)]
        for y, m in ym:
            q.append((host, f"{host}/article/{y}/{m:02d}/", f"{y}{m:02d}01", f"{end + 1}0630", r".*(precious|gold|bullion).*"))
    return q


def reuters_listing(s: PoliteSession, start: int, end: int, months=None, resume: bool = True) -> pd.DataFrame:
    """Archived gold-looking Reuters URLs from narrow prefix queries; finished queries are skipped on a rerun."""
    OUT.mkdir(parents=True, exist_ok=True); path = OUT / "reuters_listings.jsonl"
    done = set()
    if resume and path.exists():
        for line in path.open():
            r = json.loads(line)
            if r.get("kind") == "query":
                done.add(r["prefix"])
    rows, failed = [], 0
    for host, prefix, lo, hi, rx in reuters_queries(start, end, months):
        if prefix in done:
            continue
        t0 = time.time(); got = wayback_list(s, prefix, lo, hi, url_regex=rx)
        if got is None:
            failed += 1; print(f"  {prefix}: archive did not answer (rerun to retry)"); continue
        if got:
            print(f"  {prefix}: {len(got):,} urls ({time.time() - t0:.0f}s)", flush=True)
        rec = [{"host": host, "prefix": prefix, "url": u, "ts": ts, "kind": "url"} for u, ts in got]
        rows += rec
        if resume:
            with path.open("a") as f:
                f.write(json.dumps({"kind": "query", "prefix": prefix, "n": len(rec)}) + "\n")
                for r in rec:
                    f.write(json.dumps(r) + "\n")
    if failed:
        print(f"  {failed} queries got no answer; rerun the same command later to fill them in")
    if resume and path.exists():
        rows = [r for r in map(json.loads, path.open()) if r.get("kind") == "url"]
    L = pd.DataFrame(rows, columns=["host", "prefix", "url", "ts"])
    if L.empty:
        return L
    L["story"] = [reuters_story_id(u) or u.split("?")[0].lower() for u in L.url]
    L["day"] = [url_day(u) for u in L.url]
    L["slug_gold"] = L.url.str.lower().str.contains(r"precious|gold|bullion")
    return L.sort_values("ts").drop_duplicates("story")


def step_reuters(a) -> None:
    import trafilatura
    s = PoliteSession(CONTACT, delay=2.0, timeout=120)
    print("1 listings (quarter by quarter; finished quarters are skipped on a rerun)")
    L = reuters_listing(s, a.start, a.end)
    print(f"   {len(L):,} distinct gold-looking stories listed ({int(L.url.str.lower().str.contains('precious').sum()):,} daily precious metals reports)")
    if a.reports_only:      # the daily gold market report (PRECIOUS-), the same series as most of the 2016+ news
        L = L[L.url.str.lower().str.contains("precious")]
    print(f"   {len(L):,} stories to fetch")
    pages = OUT / "reuters_pages.jsonl"
    have = {json.loads(l)["story"] for l in pages.open()} if pages.exists() else set()
    todo = L[~L.story.isin(have)]
    print(f"2 pages: {len(have):,} already fetched, {len(todo):,} to go (~{len(todo) * 2.2 / 3600:.1f} h)")
    for i, r in enumerate(todo.itertuples(), 1):
        resp = s.get(f"https://web.archive.org/web/{r.ts}id_/{r.url}")
        rec = {"story": r.story, "url": r.url, "ts": r.ts, "status": resp.status_code if resp is not None else None}
        if resp is not None and resp.ok:
            html = resp.text; meta = trafilatura.extract_metadata(html)
            title = (meta.title if meta and meta.title else (re.findall(r"<title>(.*?)</title>", html, re.S) or [""])[0])
            rec.update(title=re.sub(r"\s*\|\s*Reuters.*$", "", title.strip()),
                       text=trafilatura.extract(html, include_comments=False, include_tables=False),
                       meta_date=meta.date if meta else None)
        with pages.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if i % 100 == 0:
            print(f"   {i:,}/{len(todo):,} pages", flush=True)
    P = pd.DataFrame([json.loads(l) for l in pages.open()])
    P = P[P.get("title").notna()] if "title" in P else P.iloc[0:0]
    P["day"] = [url_day(u) or (pd.to_datetime(md, errors="coerce").date() if md else None) or datetime.strptime(str(t)[:8], "%Y%m%d").date()
                for u, md, t in zip(P.url, P.get("meta_date", [None] * len(P)), P.ts)]
    P = P[is_gold_title(P.title)]
    from gleams.data.webfetch import norm_url
    out = pd.DataFrame({"article_id": [aid("rtw", x) for x in P.story], "publication": "Reuters", "section": "reuters archive",
                        "title": P.title.values, "url": P.url.values, "article_clean": P.text.values, "day": P.day.values,
                        "source": "reuters"})
    out = out[(pd.to_datetime(out.day).dt.year >= a.start) & (pd.to_datetime(out.day).dt.year <= a.end)]
    out.to_parquet(OUT / "reuters.parquet", index=False)
    print(f"reuters: {len(out):,} gold stories -> {OUT / 'reuters.parquet'}"); print(weekly_coverage(out.day, a.start, a.end).to_string())


# ---------------------------------------------------------------- NYT
def nyt_month(key: str, y: int, m: int):
    import requests
    for wait in (0, 30, 90):
        time.sleep(wait)
        r = requests.get(f"https://api.nytimes.com/svc/archive/v1/{y}/{m}.json", params={"api-key": key}, timeout=120)
        if r.status_code != 429:
            r.raise_for_status(); return r.json()["response"]["docs"]
    raise RuntimeError("NYT rate limit")


def nyt_rows(docs) -> pd.DataFrame:
    rows = [{"title": (d.get("headline") or {}).get("main"), "abstract": d.get("abstract") or "", "lead": d.get("lead_paragraph") or "",
             "url": d.get("web_url"), "ts": d.get("pub_date"), "section": d.get("section_name"),
             "kw": " ".join(k.get("value", "") for k in d.get("keywords", []))} for d in docs]
    D = pd.DataFrame(rows)
    if D.empty:
        return D
    gold = is_gold_title(D.title) | D.kw.str.lower().str.contains(r"\bgold\b") | is_gold_title(D.abstract)
    return D[gold]


def step_nyt(a) -> None:
    key = env_key("NYT_API_KEY")
    if not key:
        raise SystemExit("set NYT_API_KEY in .env (free key: developer.nytimes.com)")
    path = OUT / "nyt_months.jsonl"; OUT.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["ym"] for l in path.open()} if path.exists() else set()
    for y in range(a.start, a.end + 1):
        for m in range(1, 13):
            if f"{y}-{m:02d}" in done:
                continue
            D = nyt_rows(nyt_month(key, y, m)); time.sleep(7)
            with path.open("a") as f:
                f.write(json.dumps({"ym": f"{y}-{m:02d}", "rows": D.to_dict("records")}) + "\n")
            print(f"  NYT {y}-{m:02d}: {len(D)} gold stories", flush=True)
    D = pd.DataFrame([r for l in path.open() for r in json.loads(l)["rows"]])
    out = pd.DataFrame({"article_id": [aid("nyt", u) for u in D.url], "publication": "The New York Times", "section": D.section,
                        "title": D.title, "url": D.url, "article_clean": (D.abstract + " " + D.lead).str.strip(),
                        "day": pd.to_datetime(D.ts, utc=True).dt.tz_convert("America/New_York").dt.date, "source": "nyt"}).drop_duplicates("article_id")
    out.to_parquet(OUT / "nyt.parquet", index=False)
    print(f"nyt: {len(out):,} gold stories"); print(weekly_coverage(out.day, a.start, a.end).to_string())


# ---------------------------------------------------------------- Guardian
GUARDIAN_QUERIES = [("gold", "business"), ("gold", "money"), ("bullion", None)]


def guardian_search(key, q, section, y, page=1):
    import requests
    p = {"q": q, "from-date": f"{y}-01-01", "to-date": f"{y}-12-31", "page-size": 200, "page": page, "order-by": "oldest",
         "show-fields": "headline,trailText,bodyText", "api-key": key}
    if section:
        p["section"] = section
    for wait in (0, 30, 90):
        time.sleep(wait)
        r = requests.get("https://content.guardianapis.com/search", params=p, timeout=60)
        if r.status_code != 429:
            r.raise_for_status(); return r.json()["response"]
    raise RuntimeError("Guardian rate limit")


def step_guardian(a) -> None:
    key = env_key("GUARDIAN_API_KEY")
    if not key:
        raise SystemExit("set GUARDIAN_API_KEY in .env (free key: open-platform.theguardian.com/access)")
    path = OUT / "guardian_pages.jsonl"; OUT.mkdir(parents=True, exist_ok=True)
    done = {(r["q"], r["section"], r["y"], r["page"]) for r in map(json.loads, path.open())} if path.exists() else set()
    for y in range(a.start, a.end + 1):
        for q, sec in GUARDIAN_QUERIES:
            page, pages = 1, 1
            while page <= pages:
                if (q, sec, y, page) in done:
                    page += 1; pages = max(pages, page); continue
                R = guardian_search(key, q, sec, y, page); pages = R.get("pages", 1); time.sleep(1.2)
                res = [{"title": x["fields"].get("headline", x.get("webTitle")), "trail": x["fields"].get("trailText", ""),
                        "body": x["fields"].get("bodyText", ""), "url": x["webUrl"], "ts": x["webPublicationDate"],
                        "section": x.get("sectionName")} for x in R.get("results", [])]
                with path.open("a") as f:
                    f.write(json.dumps({"q": q, "section": sec, "y": y, "page": page, "results": res}) + "\n")
                print(f"  Guardian {q}/{sec} {y} page {page}/{pages}: {len(res)}", flush=True); page += 1
    D = pd.DataFrame([r for l in path.open() for r in json.loads(l)["results"]]).drop_duplicates("url")
    D = D[is_gold_title(D.title)]
    out = pd.DataFrame({"article_id": [aid("gdn", u) for u in D.url], "publication": "The Guardian", "section": D.section,
                        "title": D.title, "url": D.url, "article_clean": D.body.where(D.body.str.len() > 0, D.trail),
                        "day": pd.to_datetime(D.ts, utc=True).dt.tz_convert("Europe/London").dt.date, "source": "guardian"})
    out.to_parquet(OUT / "guardian.parquet", index=False)
    print(f"guardian: {len(out):,} gold stories"); print(weekly_coverage(out.day, a.start, a.end).to_string())


# ---------------------------------------------------------------- probe
def step_probe(a) -> None:
    print("== labels (local)")
    lab = load_labels(); d = pd.to_datetime(lab["Dates"], dayfirst=True, errors="coerce")
    print(weekly_coverage(d.dropna(), a.start, a.end).to_string())
    print("\n== reuters via the Wayback Machine: slug and section prefixes (all years) + April date paths, all editions")
    s = PoliteSession(CONTACT, delay=2.0, timeout=120)
    L = reuters_listing(s, a.start, a.end, months=[(y, 4) for y in range(max(a.start, 2007), min(a.end, 2015) + 1)], resume=False)
    if len(L):
        L["year"] = pd.to_datetime(L.day).dt.year.fillna(L.ts.str[:4].astype(int))
        L = L[(L.year >= a.start) & (L.year <= a.end)]
        print("distinct gold-looking stories by year (date paths only sampled in April):")
        print(L.groupby("year").agg(stories=("story", "size"), gold_in_url=("slug_gold", "sum"), days=("day", "nunique")).to_string())
        print("examples:", *L[L.slug_gold].url.sample(min(8, int(L.slug_gold.sum())), random_state=0).tolist(), sep="\n  ")
    else:
        print("  nothing listed")
    for name, key, fn in [("nyt", env_key("NYT_API_KEY"), lambda k: len(nyt_rows(nyt_month(k, 2013, 4)))),
                          ("guardian", env_key("GUARDIAN_API_KEY"), lambda k: guardian_search(k, "gold", "business", 2013)["total"])]:
        print(f"\n== {name}: " + ("no key in .env, skipped" if not key else f"April 2013 / year 2013 gold stories: {fn(key)}"))


# ---------------------------------------------------------------- build
def step_build(a) -> None:
    parts = [pd.read_parquet(OUT / f"{s}.parquet") for s in ["reuters", "labels", "nyt", "guardian"] if (OUT / f"{s}.parquet").exists()]
    if not parts:
        raise SystemExit("no source files yet: run labels, reuters, nyt or guardian first")
    A = pd.concat(parts, ignore_index=True)
    A["day"] = pd.to_datetime(A.day); A = A[(A.day.dt.year >= a.start) & (A.day.dt.year <= a.end)]
    # the same story from two sources (syndication): keep the one with text, Reuters first
    A["key"] = A.title.str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.split().str[:8].str.join(" ") + A.day.dt.strftime("%Y%m%d")
    A["has_text"] = A.article_clean.fillna("").str.len() >= 300
    A = A.sort_values(["has_text", "source"], ascending=[False, True]).drop_duplicates("key").drop(columns=["key"])
    # next GLD trading day after the publication day (a story is known by the next close at the latest)
    gld = pd.read_csv(RAW / "GLD_daily_2004_2026.csv", parse_dates=["Date"]); TR = pd.DatetimeIndex(sorted(gld.Date))
    pos = TR.searchsorted(A.day + pd.Timedelta(days=1)); A = A[pos < len(TR)]; A["trade_date"] = TR[pos[pos < len(TR)]].date
    A["publication"] = A.publication.fillna("unknown")
    A = tag_gold(A, assume_gold=A.source.eq("labels"))
    A["clean_len"] = A.article_clean.str.len(); A["body_usable"] = A.has_text
    A = A.assign(author=None, ts=A.day, has_time=False, body_source=A.source, is_brief=False, syndicated_from=None,
                 is_live_page=False, fed_core=False, data_core=False, macro_mention=False)
    cols = list(pd.read_parquet(PROCESSED / "atn_articles.parquet").columns)
    out = A[[c for c in cols if c in A.columns] + ["source"]].sort_values(["trade_date", "publication"]).reset_index(drop=True)
    assert out.article_id.is_unique
    out.to_parquet(FINAL, index=False)
    print(f"saved {len(out):,} stories ({int(out.gold_broad.sum()):,} gold broad) -> {FINAL}")
    print(pd.crosstab(pd.to_datetime(out.trade_date).dt.year, out.source).to_string())
    g = out[out.gold_broad]; print("\ngold broad coverage:"); print(weekly_coverage(g.trade_date, a.start, a.end).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["probe", "labels", "reuters", "nyt", "guardian", "build"])
    ap.add_argument("--start", type=int, default=2006)
    ap.add_argument("--end", type=int, default=2015)
    ap.add_argument("--reports-only", action="store_true", help="reuters: fetch only the daily precious metals reports (URL contains precious)")
    a = ap.parse_args()
    {"probe": step_probe, "labels": step_labels, "reuters": step_reuters, "nyt": step_nyt, "guardian": step_guardian, "build": step_build}[a.step](a)
