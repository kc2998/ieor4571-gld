"""Strategy cores from each teammate, behind one interface (see base.py).

registry() lists every strategy the benchmark runs. To add a method, write a module with
a strategies() function returning Strategy objects and add it to MODULES.
"""

from importlib import import_module

MODULES = [
    "gold.models.reference",
    "gold.models.moving_average",
    "gold.models.volatility_timing",
    "gold.models.macro_rules",
    "gold.models.macro_gbdt",
    "gold.models.news_events",
]


def registry():
    out = []
    for name in MODULES:
        out += import_module(name).strategies()
    names = [s.name for s in out]
    assert len(names) == len(set(names)), "strategy names must be unique"
    return out
