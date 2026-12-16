"""Disk cache for slow, deterministic computations (ARIMA forecasts, top detection).

A result is stored under data/interim/cache/ with a name built from the computation's
settings and a fingerprint of the price data, so changing either recomputes it. Delete the
folder (or call clear()) to force a rebuild.
"""

from __future__ import annotations

import hashlib
import json
import shutil

import pandas as pd

from gleams.paths import DATA

CACHE = DATA / "interim" / "cache"


def fingerprint(data) -> str:
    p = data.prices
    raw = f"{len(p)}|{p.index[0]}|{p.index[-1]}|{float(p['Close'].sum()):.6f}"
    if getattr(data, "assets", None) is not None:
        raw += f"|{len(data.assets)}|{float(data.assets.sum().sum()):.6f}"
    return hashlib.sha1(raw.encode()).hexdigest()[:10]


def cached(data, name: str, settings: dict, compute, enabled: bool = True) -> pd.DataFrame | pd.Series:
    """Return compute(), reading it from memory or disk when the same settings ran before."""
    key = f"{name}-{hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:10]}-{fingerprint(data)}"
    if key in data.cache:
        return data.cache[key]
    path = CACHE / f"{key}.parquet"
    if enabled and path.exists():
        out = pd.read_parquet(path)
        out = out.iloc[:, 0] if out.shape[1] == 1 and out.columns[0] == "__series__" else out
    else:
        out = compute()
        if enabled:
            CACHE.mkdir(parents=True, exist_ok=True)
            frame = out.to_frame("__series__") if isinstance(out, pd.Series) else out
            frame.to_parquet(path)
    data.cache[key] = out
    return out


def clear() -> None:
    shutil.rmtree(CACHE, ignore_errors=True)
