"""What data is present, where it came from, and which signals it unlocks.

    gl.check()                 table: input, present, date range, matches manifest, needed by, how to build
    gleams check               the same from the command line
    gleams manifest            record the current data files' hashes in data/manifest.csv

data/manifest.csv lists every data file the pipeline reads with its size and SHA-256, so a
teammate can confirm they have exactly the inputs a result was made from.
"""

from __future__ import annotations

import hashlib
from datetime import date

import pandas as pd

from gleams.data.market import INPUTS, load_market_data
from gleams.paths import DATA, REPO_ROOT

MANIFEST = DATA / "manifest.csv"
TRACKED_DIRS = [DATA / "raw", DATA / "processed", DATA / "processed" / "finbert"]


def sha256(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def data_files() -> list:
    out = []
    for d in TRACKED_DIRS:
        if d.is_dir():
            out += sorted(p for p in d.iterdir() if p.is_file() and not p.name.startswith("."))
    return out


def write_manifest() -> pd.DataFrame:
    rows = [dict(file=str(p.relative_to(REPO_ROOT)), bytes=p.stat().st_size, sha256=sha256(p),
                 recorded=str(date.today())) for p in data_files()]
    m = pd.DataFrame(rows)
    m.to_csv(MANIFEST, index=False)
    return m


def read_manifest() -> pd.DataFrame:
    return pd.read_csv(MANIFEST) if MANIFEST.is_file() else pd.DataFrame(columns=["file", "sha256"])


def _manifest_status(path, manifest: pd.DataFrame) -> str:
    rel = str(path.relative_to(REPO_ROOT))
    row = manifest[manifest.file == rel]
    if not path.is_file():
        return "missing"
    if row.empty:
        return "not in manifest"
    return "matches" if sha256(path) == row.sha256.iloc[0] else "differs from manifest"


def check(data=None, verbose: bool = True) -> pd.DataFrame:
    from gleams.signals import PRESETS, signal
    data = data or load_market_data()
    manifest = read_manifest()
    needed_by = {k: [] for k in INPUTS}
    for preset in PRESETS:
        for n in signal(preset).needs:
            needed_by[n].append(preset)
    rows = []
    for name, info in INPUTS.items():
        obj = getattr(data, name)
        present = obj is not None
        rng = ""
        if present:
            if name == "macro":
                obj = obj.drop(columns=[c for c in obj.columns if not pd.api.types.is_float_dtype(obj[c])])
            if name == "news":
                from gleams.features.news_topics import NEWS_FEATURES
                obj = obj[NEWS_FEATURES]
            idx = (obj.dropna(how="all").index if isinstance(obj, pd.DataFrame) else obj.dropna().index)
            rng = f"{idx.min().date()} to {idx.max().date()}" if len(idx) else ""
        rows.append(dict(input=name, present=present, dates=rng,
                         file=str(info["file"].relative_to(REPO_ROOT)),
                         manifest=_manifest_status(info["file"], manifest),
                         needed_by=len(needed_by[name]), how_to_build=info["build"]))
    out = pd.DataFrame(rows)
    if verbose:
        skipped = [p for p in PRESETS if not data.has(signal(p).needs)]
        print(out.drop(columns="how_to_build").to_string(index=False))
        print(f"\n{len(PRESETS) - len(skipped)} of {len(PRESETS)} signals can run"
              + (f"; skipped until their data exists: {', '.join(skipped)}" if skipped else ""))
        if data.macro is not None:
            ready = data.macro_ready()
            print(f"\nMacro panel: every feature present from {ready[ready].index.min().date()} "
                  "(features_ready). Each macro signal starts when its own inputs exist:")
            for p in PRESETS:
                sig = signal(p)
                if "macro" in sig.needs:
                    print(f"  {p:<20} {data.start_of(sig).date()}")
    return out
