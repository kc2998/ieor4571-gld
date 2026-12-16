"""Settings: defaults in code, overridden by gleams.yaml at the repo root, overridden by
arguments to any call.

    gl.config()                     the merged settings
    gl.config("evaluate.cost_bp")   one value

See docs/parameters.md for every setting.
"""

from __future__ import annotations

from copy import deepcopy

import yaml

from gleams.paths import REPO_ROOT

CONFIG_FILE = REPO_ROOT / "gleams.yaml"

DEFAULTS = {
    "evaluate": {
        "window": "recent",          # "full" (2005 on, price signals) | "recent" (2016 on, every signal)
        "protocols": "all",          # "all" or a list of single_split, walk_forward, leave_one_year_out
        "execution": "open",         # "open": fill at the next open | "close": fill at today's close
        "cost_bp": 5.0,              # one-way cost per unit change in weight, basis points
        "spa_reps": 2000,            # bootstrap draws for the Hansen SPA test (0 = skip)
    },
    "windows": {
        "full": {"start": "2005-03-01", "split": "2017-01-01", "first_walk_forward_year": 2009,
                 "first_loyo_year": 2009, "purge_years": 1, "end": None},
        "recent": {"start": "2016-01-01", "split": "2022-01-01", "first_walk_forward_year": 2019,
                   "first_loyo_year": 2016, "purge_years": 1, "end": None},
    },
    "cache": True,                   # cache slow signals (ARIMA, top model) in data/interim/cache
}


def _merge(a: dict, b: dict) -> dict:
    out = deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def config(key: str | None = None):
    cfg = DEFAULTS
    if CONFIG_FILE.is_file():
        cfg = _merge(DEFAULTS, yaml.safe_load(CONFIG_FILE.read_text()) or {})
    if key is None:
        return cfg
    for part in key.split("."):
        cfg = cfg[part]
    return cfg
