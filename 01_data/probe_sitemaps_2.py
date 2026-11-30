"""Probe 3: Reuters' archive sitemap and Kitco's off-the-wire sitemap (Kitco reposts Reuters).

Run from the repo root:  uv run python 01_data/probe_sitemaps_2.py
Takes a minute or two. Paste the output back. Saves the raw XML it reads to
01_data/raw/news/discovery/ so it can be inspected.
"""
import re
import time
from collections import Counter
from pathlib import Path

import requests

CONTACT = "your_uni@columbia.edu"
H = {"User-Agent": f"ieor4571-gold-research/0.1 (Columbia course project; contact: {CONTACT})"}
OUT = Path(__file__).resolve().parent / "raw" / "news" / "discovery"
OUT.mkdir(parents=True, exist_ok=True)


def get(label, url, save_as=None):
    t0 = time.time()
    try:
        r = requests.get(url, headers=H, timeout=90)
    except requests.RequestException as e:
        print(f"\n[{label}] error: {type(e).__name__}")
        return None
    print(f"\n[{label}] status {r.status_code}, {len(r.text):,} chars, {time.time() - t0:.1f}s")
    if not r.ok:
        print("   start:", r.text[:200].replace("\n", " "))
    elif save_as:
        (OUT / save_as).write_text(r.text)
    time.sleep(2)
    return r if r.ok else None


def locs(text):
    return re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", text)


def summarize(urls, gold_pat, date_pat):
    gold = [u for u in urls if re.search(gold_pat, u)]
    years = Counter(m.group(1)[:4] for u in gold if (m := re.search(date_pat, u)))
    print(f"   {len(urls):,} URLs, {len(gold):,} gold; gold by year: {dict(sorted(years.items()))}")
    for u in gold[:3] + gold[-3:]:
        print("    ", u)


# 1. Reuters archive sitemap: an index of sub-sitemaps, or URLs directly?
r = get("Reuters archive sitemap", "https://www.reuters.com/service/archive-sitemap/sitemap.xml",
        save_as="reuters_archive_sitemap.xml")
if r is not None:
    subs = locs(r.text)
    print(f"   {len(subs)} <loc> entries; first {subs[:3]}; last {subs[-3:]}")
    for sub in [s for s in subs if s.endswith(".xml") or "sitemap" in s][:2]:   # look inside two
        r2 = get("   sub-sitemap", sub)
        if r2 is not None:
            summarize(locs(r2.text), r"/gold-|precious", r"(20\d\d-\d\d-\d\d)")

# 2. Kitco off-the-wire sitemap (and the news one, for comparison)
for label, url, name in [("Kitco off-the-wire sitemap", "https://www.kitco.com/static-sitemaps/off-the-wire.xml",
                          "kitco_off_the_wire.xml"),
                         ("Kitco news sitemap", "https://www.kitco.com/static-sitemaps/news.xml", "kitco_news.xml")]:
    r = get(label, url, save_as=name)
    if r is not None:
        entries = locs(r.text)
        if entries and entries[0].endswith(".xml"):                # an index: look inside the first
            print(f"   index of {len(entries)} sitemaps; first {entries[:2]}; last {entries[-2:]}")
            r2 = get("   first sub-sitemap", entries[0])
            if r2 is not None:
                summarize(locs(r2.text), r"gold", r"/(20\d\d-\d\d-\d\d)/")
        else:
            summarize(entries, r"gold", r"/(20\d\d-\d\d-\d\d)/")
