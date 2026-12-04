"""Quick probe of the news discovery routes: prints what each site returns.

Run from the repo root:  uv run python 01_data/probe_news_sources.py
Takes about a minute. Paste the output back for diagnosis.
"""
import sys
import time

import requests

CONTACT = "your_uni@columbia.edu"
H = {"User-Agent": f"ieor4571-gold-research/0.1 (Columbia course project; contact: {CONTACT})"}

print("python:", sys.executable)        # should end in ieor4571-project/.venv/bin/python


def show(label, url, params=None, timeout=60, n=5):
    t0 = time.time()
    try:
        r = requests.get(url, params=params, headers=H, timeout=timeout)
    except requests.RequestException as e:
        print(f"\n[{label}] request error after {time.time() - t0:.0f}s: {type(e).__name__}: {e}")
        return None
    print(f"\n[{label}] status {r.status_code}, {len(r.text):,} chars, {time.time() - t0:.1f}s, final url {r.url[:100]}")
    if not r.ok:
        print("   start of body:", r.text[:300].replace("\n", " "))
    return r


# 1. CNBC daily sitemap: how are article links written?
import re
for day in ("2019/June/5", "2024/June/5"):
    r = show(f"CNBC sitemap {day}", f"https://www.cnbc.com/site-map/articles/{day}/")
    if r is not None and r.ok:
        hrefs = re.findall(r'href="([^"]+)"', r.text)
        dated = [h for h in hrefs if re.search(r"/\d{4}/\d{2}/\d{2}/", h)]
        print(f"   {len(hrefs)} links, {len(dated)} with a /YYYY/MM/DD/ date; first dated links:")
        for h in dated[:5]:
            print("   ", h)
    time.sleep(2)

# 2. Wayback listings for Reuters' redesigned site (June 2024) and for Kitco's Reuters reposts
CDX = "https://web.archive.org/cdx/search/cdx"
base = {"output": "json", "fl": "original,timestamp", "collapse": "urlkey",
        "filter": "statuscode:200", "from": "20240601", "to": "20240630"}
tests = [
    ("Reuters commodities, gold filter", {"url": "reuters.com/markets/commodities/", "matchType": "prefix",
                                          "limit": "20", **base}, "original:.*gold.*"),
    ("Reuters commodities, no filter", {"url": "reuters.com/markets/commodities/", "matchType": "prefix",
                                        "limit": "10", **base}, None),
    ("Reuters whole site, gold filter", {"url": "reuters.com/", "matchType": "prefix",
                                         "limit": "10", **base}, "original:.*gold.*"),
    ("Kitco off-the-wire June 2024", {"url": "kitco.com/news/off-the-wire/2024-06", "matchType": "prefix",
                                      "limit": "10", **base}, None),
]
for label, p, extra in tests:
    params = list(p.items()) + ([("filter", extra)] if extra else [])
    r = show(label, CDX, params=params, timeout=120)
    if r is not None and r.ok:
        rows = r.json() if r.text.strip() else []
        print(f"   {max(len(rows) - 1, 0)} rows")
        for row in rows[1:6]:
            print("   ", row)
    time.sleep(3)
