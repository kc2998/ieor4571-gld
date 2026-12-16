"""Collect gold and Fed news from April 2020 to today (overnight run, resumable).

Three sources run in parallel, each in its own thread and at its own polite pace:

  reuters  Reuters archive daily sitemaps (2019-06 for the overlap check, 2020-04-01 to 2023-10-31)
           -> every URL listed; pages fetched for gold URLs (direct, Wayback copy as fallback)
  kitco    Kitco off-the-wire sitemap (Kitco reposts Reuters; 2023 to today) -> gold pages;
           plus Wayback listings of Reuters' new-site gold pages (2023-11 to today) -> pages
  cnbc     CNBC daily sitemaps (2020-04-01 to yesterday) -> every headline; pages fetched for
           gold and Fed headlines

Everything is written as it arrives to data/raw/news/collect_2020/ and finished items are
skipped on a rerun, so the script can be stopped (Ctrl-C) and started again at any time.
A status table is printed every minute and saved to status.json.

Run from the repo root, keeping the Mac awake:
    caffeinate -i uv run python src/gleams/data/sources/collect_news_2020_2026.py
"""

from __future__ import annotations

import json
import re
import threading
import time
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path

import trafilatura

from gleams.data.webfetch import PoliteSession, cnbc_sitemap_day, wayback_list
from gleams.paths import RAW_NEWS

CONTACT = "your_uni@columbia.edu"
OUT = RAW_NEWS / "collect_2020"
OUT.mkdir(parents=True, exist_ok=True)

REUTERS_DAYS = (
    [date(2019, 6, 1) + timedelta(d) for d in range(30)]  # overlap check
    + [
        date(2020, 4, 1) + timedelta(d)
        for d in range((date(2023, 10, 31) - date(2020, 4, 1)).days + 1)
    ]
)
CNBC_DAYS = [date(2020, 4, 1) + timedelta(d) for d in range((date.today() - date(2020, 4, 1)).days)]
WAYBACK_MONTHS = [
    (y, m)
    for y in range(2023, date.today().year + 1)
    for m in range(1, 13)
    if (2023, 11) <= (y, m) <= (date.today().year, date.today().month)
]

GOLD_RE = re.compile(r"\bgold\b|bullion|precious")
FED_RE = re.compile(r"federal reserve|\bfed\b|fomc|powell|yellen|fed chair")
MIN_CHARS, MIN_MATCH = 300, 0.5

# ---------------------------------------------------------------------------------------------
# Shared helpers: append only JSON line files, progress table, page fetch and checks
# ---------------------------------------------------------------------------------------------

_lock = threading.Lock()
status: dict[str, dict] = {}
stop = threading.Event()


def append(path: Path, rows: list[dict]) -> None:
    with _lock, open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def read_jsonl(path: Path):
    """Rows of a JSON line file, read one line at a time (the Reuters URL list is large)."""
    if not path.exists():
        return
    with open(path) as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:  # a line cut off by Ctrl-C
                pass


def set_status(source: str, **kw) -> None:
    with _lock:
        status.setdefault(source, {}).update(kw, updated=datetime.now().strftime("%H:%M:%S"))


def words(s: str) -> set[str]:
    """Content words (4+ letters) of a headline, slug or page text."""
    return set(re.findall(r"[a-z]{4,}", s.lower()))


def slug_words(url: str) -> str:
    slug = re.sub(r"-id[A-Z]{2}[A-Z0-9]+/?$", "", url.rstrip("/").split("/")[-1].split("?")[0])
    slug = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", slug)
    return slug.replace("-", " ")


def check(html: str, hint: str) -> dict:
    """Article text from a page, accepted if long enough and the hint's words appear near the top."""
    text = (
        trafilatura.extract(
            html, include_comments=False, include_tables=False, favor_precision=True
        )
        or ""
    )
    meta = trafilatura.extract_metadata(html)
    page_title = (meta.title if meta and meta.title else "") or ""
    hw = words(hint)
    match = len(hw & words(page_title + " " + text[:800])) / len(hw) if hw else 0.0
    ok = len(text) >= MIN_CHARS and match >= MIN_MATCH
    return {
        "ok": ok,
        "reason": "ok" if ok else ("short" if len(text) < MIN_CHARS else "mismatch"),
        "n_chars": len(text),
        "page_title": page_title,
        "match": round(match, 2),
        "text": text,
    }


def fetch_page(s: PoliteSession, url: str, hint: str) -> dict:
    r = s.get(url, allow_redirects=True)
    if r is None:
        return {"ok": False, "reason": "no_answer"}
    if not r.ok:
        return {"ok": False, "reason": f"http_{r.status_code}"}
    return check(r.text, hint)


def fetch_wayback(s: PoliteSession, url: str, hint: str, ts: str | None = None) -> dict:
    """Earliest archived copy of `url` (or the one at `ts`), read as archived ("id_")."""
    if ts is None:
        found = wayback_list(
            s, re.sub(r"^https?://(www\.)?", "", url.split("?")[0]), "2000", "2030", limit=1
        )
        if found is None:
            return {"ok": False, "reason": "wayback_busy"}
        if not found:
            return {"ok": False, "reason": "no_snapshot"}
        url, ts = found[0][0], found[0][1]
    res = fetch_page(s, f"https://web.archive.org/web/{ts}id_/{url}", hint)
    return {**res, "snapshot": ts}


def run_pages(source: str, s: PoliteSession, queue: list[dict], out: Path, fetcher) -> None:
    """Fetch every queued page not yet in `out`, appending one JSON line per page."""
    # A page is finished unless it failed because a server was busy or refused us (401, 403,
    # 429): those are tried again on the next run
    retry_marks = ("no_answer", "wayback_busy", "http_401", "http_403", "http_429")
    done = {
        r["url"]
        for r in read_jsonl(out)
        if r.get("ok") or not any(m in f"{r.get('reason')};{r.get('attempts', '')}" for m in retry_marks)
    }
    todo = [q for q in queue if q["url"] not in done]
    n_ok, t0 = 0, time.time()
    set_status(source, stage="pages", done=0, total=len(todo), ok_rate=None, eta_min=None)
    for i, q in enumerate(todo, 1):
        if stop.is_set():
            return
        try:
            res = fetcher(q)
        except Exception as e:  # one bad page must not stop the night
            res = {"ok": False, "reason": f"error_{type(e).__name__}"}
        append(out, [{**q, **res, "fetched_at": datetime.now().isoformat(timespec="seconds")}])
        n_ok += bool(res.get("ok"))
        rate = (time.time() - t0) / i
        set_status(
            source, done=i, ok_rate=round(n_ok / i, 2), eta_min=round(rate * (len(todo) - i) / 60)
        )


# ---------------------------------------------------------------------------------------------
# Source 1: Reuters archive sitemaps -> gold pages
# ---------------------------------------------------------------------------------------------


def reuters() -> None:
    s = PoliteSession(CONTACT, delay=1.5)
    urls_file, days_file = OUT / "reuters_sitemap_urls.jsonl", OUT / "reuters_sitemap_days_done.txt"
    done_days = set(days_file.read_text().split()) if days_file.exists() else set()
    todo = [d for d in REUTERS_DAYS if d.isoformat() not in done_days]
    set_status("reuters", stage="sitemaps", done=0, total=len(todo))
    for i, d in enumerate(todo, 1):
        if stop.is_set():
            return
        r = s.get(f"https://www.reuters.com/service/archive-sitemap/{d.isoformat()}.xml")
        if r is not None and r.ok:
            rows = []
            for block in re.findall(r"<url>(.*?)</url>", r.text, re.S):
                loc = re.search(r"<loc>\s*([^<\s]+)", block)
                title = re.search(r"<news:title>(.*?)</news:title>", block, re.S)
                lastmod = re.search(r"<lastmod>([^<]+)", block)
                if loc:
                    rows.append(
                        {
                            "day": d.isoformat(),
                            "url": loc.group(1),
                            "title": title.group(1).strip() if title else None,
                            "lastmod": lastmod.group(1) if lastmod else None,
                        }
                    )
            append(urls_file, rows)
            with _lock, open(days_file, "a") as f:
                f.write(d.isoformat() + "\n")
        set_status("reuters", done=i)

    # Gold pages: URL slug (or sitemap title) with gold words, April 2020 onward
    seen, queue = set(), []
    for row in read_jsonl(urls_file):
        hint = row.get("title") or slug_words(row["url"])
        if row["day"] >= "2020-04-01" and GOLD_RE.search(hint.lower()) and row["url"] not in seen:
            seen.add(row["url"])
            queue.append({"source": "reuters", "day": row["day"], "url": row["url"], "hint": hint})

    # Direct only: the first night showed the Wayback Machine has no copies of these archive URLs
    # (0 of ~950 tries). Reuters started refusing (http 401) after ~1,000 quick requests, so pages
    # go at one per 4 s, and after 10 refusals in a row the thread pauses 30 min before trying
    # again. Refused pages are retried on the next run.
    s.delay = 4.0
    streak = [0]

    def fetcher(q):
        res = fetch_page(s, q["url"], q["hint"])
        streak[0] = streak[0] + 1 if res["reason"] in ("http_401", "http_403", "http_429") else 0
        if streak[0] >= 10:
            set_status("reuters", stage="paused (Reuters refusing)")
            print(f"  reuters: {streak[0]} refusals in a row, pausing 30 min", flush=True)
            stop.wait(1800)
            set_status("reuters", stage="pages")
            streak[0] = 0
        return {**res, "method": "direct", "attempts": f"direct:{res['reason']}"}

    run_pages("reuters", s, queue, OUT / "pages_reuters.jsonl", fetcher)
    set_status("reuters", stage="finished")


# ---------------------------------------------------------------------------------------------
# Source 2: Kitco reposts of Reuters, plus Wayback copies of Reuters' new-site gold pages
# ---------------------------------------------------------------------------------------------


def kitco() -> None:
    s = PoliteSession(CONTACT, delay=2.0)
    wb = PoliteSession(CONTACT, delay=2.0)
    set_status("kitco", stage="sitemap")
    r = s.get("https://www.kitco.com/static-sitemaps/off-the-wire.xml")
    queue = []
    if r is not None and r.ok:
        (OUT / "kitco_off_the_wire.xml").write_text(r.text)
        for url in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", r.text):
            m = re.search(r"/off-the-wire/(\d{4}-\d{2}-\d{2})/([^/?]+)", url)
            if m and GOLD_RE.search(m.group(2).replace("-", " ")):
                queue.append(
                    {
                        "source": "kitco",
                        "day": m.group(1),
                        "url": url,
                        "hint": m.group(2).replace("-", " "),
                    }
                )
    set_status("kitco", stage="wayback lists", listed=len(queue))

    # Reuters' new site through the Wayback Machine, month by month (complements Kitco's gaps)
    wb_file = OUT / "wayback_reuters_lists.jsonl"
    listed = {r["month"] for r in read_jsonl(wb_file)}
    for y, m in WAYBACK_MONTHS:
        if stop.is_set():
            return
        key = f"{y}-{m:02d}"
        if key in listed:
            continue
        end = (date(y + (m == 12), m % 12 + 1, 1) + timedelta(days=30)).strftime("%Y%m%d")
        found = wayback_list(wb, "reuters.com/markets/commodities/gold-", f"{y}{m:02d}01", end)
        if found is not None:
            append(
                wb_file,
                [{"month": key, "url": u, "ts": ts} for u, ts in found]
                or [{"month": key, "url": None}],
            )
    wb_queue, seen = [], set()
    for row in read_jsonl(wb_file):
        u = row.get("url")
        if not u:
            continue
        clean = u.split("?")[0]
        mdate = re.search(r"-(\d{4}-\d{2}-\d{2})/?$", clean)
        if mdate and mdate.group(1) >= "2023-11-01" and clean not in seen:
            seen.add(clean)
            wb_queue.append(
                {
                    "source": "reuters_wayback",
                    "day": mdate.group(1),
                    "url": clean,
                    "hint": slug_words(clean),
                    "ts": row["ts"],
                }
            )

    run_pages(
        "kitco",
        s,
        queue,
        OUT / "pages_kitco.jsonl",
        lambda q: {**fetch_page(s, q["url"], q["hint"]), "method": "direct"},
    )
    run_pages(
        "kitco",
        wb,
        wb_queue,
        OUT / "pages_reuters_wayback.jsonl",
        lambda q: {**fetch_wayback(wb, q["url"], q["hint"], q["ts"]), "method": "wayback"},
    )
    set_status("kitco", stage="finished")


# ---------------------------------------------------------------------------------------------
# Source 3: CNBC daily sitemaps -> gold and Fed pages
# ---------------------------------------------------------------------------------------------


def cnbc() -> None:
    s = PoliteSession(CONTACT, delay=1.5)
    rows_file, days_file = OUT / "cnbc_sitemap.jsonl", OUT / "cnbc_sitemap_days_done.txt"
    done_days = set(days_file.read_text().split()) if days_file.exists() else set()
    todo = [d for d in CNBC_DAYS if d.isoformat() not in done_days]
    set_status("cnbc", stage="sitemaps", done=0, total=len(todo))
    for i, d in enumerate(todo, 1):
        if stop.is_set():
            return
        items = cnbc_sitemap_day(s, d)
        if items is not None:
            append(rows_file, items)
            with _lock, open(days_file, "a") as f:
                f.write(d.isoformat() + "\n")
        set_status("cnbc", done=i)

    seen, queue = set(), []
    for row in read_jsonl(rows_file):
        t = (row.get("title") or "").lower()
        topic = "gold" if GOLD_RE.search(t) else ("fed" if FED_RE.search(t) else None)
        if topic and row["url"] not in seen and str(row["url_date"]) >= "2020-04-01":
            seen.add(row["url"])
            queue.append(
                {
                    "source": "cnbc",
                    "topic": topic,
                    "day": str(row["url_date"]),
                    "url": row["url"],
                    "hint": row["title"],
                }
            )
    queue.sort(key=lambda q: q["topic"] != "gold")  # gold first, then Fed
    run_pages(
        "cnbc",
        s,
        queue,
        OUT / "pages_cnbc.jsonl",
        lambda q: {**fetch_page(s, q["url"], q["hint"]), "method": "direct"},
    )
    set_status("cnbc", stage="finished")


# ---------------------------------------------------------------------------------------------
# Main: start the three sources, print the status table every minute
# ---------------------------------------------------------------------------------------------


def guarded(fn):
    def run():
        try:
            fn()
        except Exception:
            set_status(fn.__name__, stage="CRASHED (see run.log)")
            with open(OUT / "run.log", "a") as f:
                f.write(f"\n{datetime.now()} {fn.__name__} crashed:\n{traceback.format_exc()}")

    return run


def table() -> str:
    lines = [f"--- {datetime.now():%Y-%m-%d %H:%M}"]
    for src in ("reuters", "kitco", "cnbc"):
        st = status.get(src, {})
        prog = f"{st.get('done', 0):,}/{st.get('total', 0):,}" if "total" in st else ""
        extra = f"ok {st['ok_rate']:.0%}" if st.get("ok_rate") is not None else ""
        eta = f"~{st['eta_min']} min left in stage" if st.get("eta_min") is not None else ""
        lines.append(f"  {src:8s} {st.get('stage', 'starting'):16s} {prog:>14s}  {extra:8s} {eta}")
    return "\n".join(lines)


def main() -> None:
    print(__doc__.split("\n\n")[0])
    print(f"output: {OUT}\n")
    threads = [
        threading.Thread(target=guarded(fn), name=fn.__name__, daemon=True)
        for fn in (reuters, kitco, cnbc)
    ]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(60)
            print(table(), flush=True)
            with _lock:
                (OUT / "status.json").write_text(json.dumps(status, indent=1))
    except KeyboardInterrupt:
        print("\nstopping after the current requests (rerun to continue)...")
        stop.set()
        for t in threads:
            t.join(timeout=60)
    print(table())
    (OUT / "status.json").write_text(json.dumps(status, indent=1))
    print("\ndone. Pages are in", OUT)


if __name__ == "__main__":
    main()
