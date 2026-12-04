"""Probe 2: can Reuters' own sitemaps (or Kitco's) list gold report URLs for 2020 to today?

Run from the repo root:  uv run python 01_data/probe_reuters_sitemaps.py
Takes about a minute. Paste the output back.
"""
import re
import time

import requests

CONTACT = "your_uni@columbia.edu"
H = {"User-Agent": f"ieor4571-gold-research/0.1 (Columbia course project; contact: {CONTACT})"}


def get(label, url):
    t0 = time.time()
    try:
        r = requests.get(url, headers=H, timeout=60)
    except requests.RequestException as e:
        print(f"\n[{label}] error: {type(e).__name__}")
        return None
    print(f"\n[{label}] status {r.status_code}, {len(r.text):,} chars, {time.time() - t0:.1f}s")
    if not r.ok:
        print("   start:", r.text[:200].replace("\n", " "))
    time.sleep(2)
    return r if r.ok else None


def locs(text):
    return re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", text)


# 1. Which sitemaps do the sites announce?
for label, url in [("Reuters robots.txt", "https://www.reuters.com/robots.txt"),
                   ("Kitco robots.txt", "https://www.kitco.com/robots.txt")]:
    r = get(label, url)
    if r is not None:
        for line in r.text.splitlines():
            if line.lower().startswith("sitemap"):
                print("  ", line.strip())

# 2. Reuters sitemap index: how far back does it go, and do the sub-sitemaps hold gold URLs?
for label, url in [("Reuters sitemap index", "https://www.reuters.com/arc/outboundfeeds/sitemap-index/?outputType=xml"),
                   ("Reuters sitemap index, page 2", "https://www.reuters.com/arc/outboundfeeds/sitemap-index/?outputType=xml&from=100")]:
    r = get(label, url)
    if r is not None:
        subs = locs(r.text)
        print(f"   {len(subs)} sub-sitemaps; first: {subs[:2]}; last: {subs[-2:]}")
        lastmods = re.findall(r"<lastmod>([^<]+)</lastmod>", r.text)
        if lastmods:
            print(f"   lastmod range: {min(lastmods)} .. {max(lastmods)}")
        for sub in subs[-1:]:                      # the oldest one listed, usually last
            r2 = get("   oldest listed sub-sitemap", sub)
            if r2 is not None:
                urls = locs(r2.text)
                gold = [u for u in urls if "/gold-" in u]
                dates = sorted(re.findall(r"-(20\d\d-\d\d-\d\d)/?$", " ".join(urls).replace(" ", "\n"), re.M))
                print(f"   {len(urls)} URLs, {len(gold)} with /gold-; slug dates {dates[:1]} .. {dates[-1:]}")
                for u in gold[:5]:
                    print("    ", u)
