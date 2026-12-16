"""Polite web helpers for collecting news pages: a rate limited session, Wayback Machine
URL listings, and CNBC's daily sitemaps.

Used by studies/news_corpus/discover_news_urls.qmd (studies/news_corpus/fill_reuters_bodies.qmd has its own copy of
the session code, written before this module existed).

    from gleams.data.webfetch import PoliteSession, wayback_list, cnbc_sitemap_day
    s = PoliteSession(contact="you@columbia.edu")
    rows = wayback_list(s, "reuters.com/markets/", "20240601", "20240630", url_regex=".*gold.*")
"""

from __future__ import annotations

import re
import time
from datetime import date

import requests


class PoliteSession:
    """requests.Session that spaces requests by `delay` seconds and backs off on 429 / 502 / 503 / 504."""

    BACKOFF = (0, 30, 90, 300)          # seconds to wait before each try

    def __init__(self, contact: str, delay: float = 2.0, timeout: float = 30):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": f"ieor4571-gold-research/0.1 (Columbia course project; contact: {contact})",
            "Accept-Language": "en-US,en;q=0.9",
        })
        self.delay, self.timeout = delay, timeout
        self._last = 0.0

    def get(self, url: str, **kw) -> requests.Response | None:
        """GET with spacing and backoff. Returns None if the server never answered usefully."""
        for wait in self.BACKOFF:
            if wait:
                print(f"    server busy, waiting {wait}s")
                time.sleep(wait)
            time.sleep(max(0.0, self.delay - (time.time() - self._last)))
            self._last = time.time()
            try:
                r = self.session.get(url, **{"timeout": self.timeout, **kw})
            except requests.RequestException as e:
                print(f"    request error: {type(e).__name__}")
                continue
            if r.status_code not in (429, 502, 503, 504):      # rate limit or server overloaded: retry
                return r
        return None


def wayback_list(session: PoliteSession, url_prefix: str, start: str, end: str,
                 url_regex: str | None = None, limit: int = 100_000) -> list[tuple[str, str]] | None:
    """Archived URLs under `url_prefix` first captured between `start` and `end` (YYYYMMDD).

    One row per URL (the archive's first capture in the window) as (original_url, timestamp).
    `url_regex` filters URLs on the archive's side, e.g. ".*gold.*". Returns None if the
    archive did not answer, [] if it answered with no captures.
    """
    params = [("url", url_prefix), ("matchType", "prefix"), ("from", start), ("to", end),
              ("output", "json"), ("fl", "original,timestamp"), ("collapse", "urlkey"),
              ("filter", "statuscode:200"), ("limit", str(limit))]
    if url_regex:
        params.append(("filter", f"original:{url_regex}"))
    # Listings can take a while to build on the archive's side: allow 2 minutes
    r = session.get("https://web.archive.org/cdx/search/cdx", params=params, timeout=120)
    if r is None or not r.ok:
        print(f"    archive answered {r.status_code if r is not None else 'nothing'} for {url_prefix}")
        return None
    rows = r.json() if r.text.strip() else []
    return [(row[0], row[1]) for row in rows[1:]]          # row 0 is the header


# Article URLs: cnbc.com/YYYY/MM/DD/... or cnbc.com/<sub-site>/YYYY/MM/DD/... (make-it, investingclub)
CNBC_ARTICLE_RE = re.compile(r"cnbc\.com/(?:([a-z-]+)/)?(\d{4})/(\d{2})/(\d{2})/")


# The sitemap page embeds its article list as JSON: {"title":"...","url":"https:\u002F\u002Fwww.cnbc.com..."}
CNBC_JSON_ITEM_RE = re.compile(
    r'"title":"((?:[^"\\]|\\.)*)","url":"(https:\\u002F\\u002Fwww\.cnbc\.com(?:[^"\\]|\\.)*)"')


def cnbc_sitemap_day(session: PoliteSession, day: date) -> list[dict] | None:
    """Every article CNBC lists for one day, from https://www.cnbc.com/site-map/articles/YYYY/Month/D/ .

    CNBC lists a story under the day it was last UPDATED, so the publication date is taken from
    the URL (url_date). Returns url, title, sitemap_day, url_date, subsite ('' for main news, or make-it,
    investingclub, ...); None if the page was not read.
    """
    import json

    url = f"https://www.cnbc.com/site-map/articles/{day.year}/{day.strftime('%B')}/{day.day}/"
    r = session.get(url)
    if r is None or not r.ok:
        print(f"    {day}: {r.status_code if r is not None else 'no answer'}")
        return None
    out, seen = [], set()
    for raw_title, raw_url in CNBC_JSON_ITEM_RE.findall(r.text):
        href = json.loads(f'"{raw_url}"')                  # decodes \u002F and other escapes
        m = CNBC_ARTICLE_RE.search(href)
        if m and href not in seen:
            seen.add(href)
            out.append({"url": href, "title": json.loads(f'"{raw_title}"'), "sitemap_day": day,
                        "url_date": date(int(m.group(2)), int(m.group(3)), int(m.group(4))),
                        "subsite": m.group(1) or ""})
    return out


def norm_url(url: str) -> str:
    """URL without scheme, www, query string or trailing slash, lower case: for matching lists."""
    u = re.sub(r"^https?://", "", url.strip().lower())
    u = re.sub(r"^www\.", "", u).split("?")[0].split("#")[0]
    return u.rstrip("/")


REUTERS_ID_RE = re.compile(r"(id[A-Z]{2}[A-Z0-9]{6,})")


def reuters_story_id(url: str) -> str | None:
    """Story id of an old style Reuters URL (e.g. idUSL4N1DI06T), the same for every host and slug."""
    m = REUTERS_ID_RE.search(url)
    return m.group(1) if m else None


def slug_date(url: str) -> date | None:
    """Publication date in new style Reuters URLs, which end in -YYYY-MM-DD/ ."""
    m = re.search(r"-(\d{4})-(\d{2})-(\d{2})/?$", url.split("?")[0])
    return date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
