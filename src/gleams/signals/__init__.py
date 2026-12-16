"""Every teammate's method as a GLEAMS signal.

    gl.signal("trend", rule="vote")          one signal, any parameters (docs/parameters.md)
    gl.signal("ma_vote")                     a named preset (the published configuration)
    gl.suite("all")                          every preset, the set the benchmark runs
    gl.list_signals()                        table of kinds, presets, owners and needs

To add a method: write a module with make_<kind>(name=None, **params) returning a Signal,
plus KINDS and PRESETS dicts, and list the module in MODULES.
"""

from __future__ import annotations

from importlib import import_module

import pandas as pd

from gleams.signals.base import Signal

MODULES = [
    "gleams.signals.reference",
    "gleams.signals.moving_average",      # Vanessa: trend
    "gleams.signals.volatility_timing",   # Vanessa: volatility_filter, volatility_target
    "gleams.signals.news_events",         # Vanessa: news_events
    "gleams.signals.macro_rules",         # Siyuan: macro_rules
    "gleams.signals.macro_gbdt",          # Siyuan: gbdt
    "gleams.signals.arima",               # Fei: arima; Yutong: arimax
    "gleams.signals.xgboost_weighted",    # Yutong: xgboost_weighted
    "gleams.signals.top_detection",       # Kevin: top_detection
    "gleams.signals.news_tone",           # Kevin: news_tone
]


def _collect():
    kinds, presets = {}, {}
    for m in MODULES:
        mod = import_module(m)
        kinds.update(mod.KINDS)
        presets.update(mod.PRESETS)
    return kinds, presets


KINDS, PRESETS = _collect()


def signal(kind: str, name: str | None = None, **params) -> Signal:
    """Make a signal by kind (with any parameters) or by preset name."""
    if kind in PRESETS and kind not in KINDS:
        base_kind, base_params, label = PRESETS[kind]
        return signal(base_kind, name=name or label, **{**base_params, **params})
    if kind not in KINDS:
        raise KeyError(f"unknown signal {kind!r}. Kinds: {sorted(KINDS)}; presets: {sorted(PRESETS)}")
    make, defaults = KINDS[kind]
    unknown = set(params) - set(defaults)
    if unknown:
        raise TypeError(f"{kind} has no parameter(s) {sorted(unknown)}; valid: {sorted(defaults)}")
    return make(name=name, **params)


GROUPS = {
    "price": ["buy_and_hold", "ma_1_10", "ma_best_plain", "ma_best_filtered", "ma_vote", "ma_fraction",
              "v1_ewma", "v2_ewma", "v1_garch", "v2_garch", "top_detection", "spread_rule", "arima"],
    "macro": [p for p in PRESETS if p.startswith(("macro_", "gbdt_"))],
    "news": ["news_event_buy", "news_event_sell", "news_tone"],
    "cross_asset": ["arimax", "arimax_silver", "xgboost_weighted"],
}
GROUPS["all"] = list(dict.fromkeys(GROUPS["price"] + GROUPS["macro"] + GROUPS["news"]
                                   + GROUPS["cross_asset"]))
GROUPS["fast"] = [p for p in GROUPS["all"] if p not in ("arima", "arimax", "arimax_silver", "top_detection")]

# The three questions the team's methods test (README, "Pipeline"):
#   direction_price    does the path of the GLD price say where it goes next?
#   direction_outside  do rates, the dollar, silver or the news say where it goes next?
#   risk               if direction cannot be forecast, does holding less in turbulence help?
THEMES = {
    "direction_price": ["ma_1_10", "ma_best_plain", "ma_best_filtered", "ma_vote", "ma_fraction",
                        "arima", "top_detection", "spread_rule"],
    "direction_outside": GROUPS["macro"] + ["arimax", "arimax_silver", "xgboost_weighted"] + GROUPS["news"],
    "risk": ["v1_ewma", "v2_ewma", "v1_garch", "v2_garch"],
}
GROUPS.update(THEMES)
THEME_OF = {p: t for t, ps in THEMES.items() for p in ps}


def suite(names="all") -> list[Signal]:
    """A list of signals: a group name ("all", "price", "macro", "news", "cross_asset",
    "fast" = all but the slow ARIMA and top model; or a theme, "direction_price",
    "direction_outside", "risk"), or a list of presets and Signals."""
    if isinstance(names, str):
        names = GROUPS[names]
    return [n if isinstance(n, Signal) else signal(n) for n in names]


def list_signals() -> pd.DataFrame:
    rows = []
    for preset, (kind, params, label) in PRESETS.items():
        s = signal(preset)
        rows.append(dict(preset=preset, name=label, theme=THEME_OF.get(preset, ""), kind=kind, owner=s.owner, family=s.family,
                         needs=" ".join(s.needs), settings=", ".join(f"{k}={v}" for k, v in params.items())))
    return pd.DataFrame(rows)
