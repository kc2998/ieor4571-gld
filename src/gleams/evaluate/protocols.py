"""Train and test splits shared by every strategy in the benchmark.

Three protocols, each a list of folds (train days, test days):

single_split   one cut: fit on everything before it, test on everything after.
walk_forward   one fold per test year: fit on every earlier year in the window, test on
               that year. Nothing from the future is ever used.
leave_one_year_out
               one fold per test year: fit on every other year in the window except the
               years right next to it (purge), test on that year. Uses future years to fit,
               so it asks "is the rule good in general", not "could we have traded it".

Masks are boolean Series on the decision dates of the price index. Indicator warm up
uses the full price history; only fitting and scoring are restricted to the window.

Windows:
full    2005-03 onwards, the window of Vanessa's moving average and volatility work
        (single split at 2017). Only price based strategies have data this far back.
recent  2016 onwards, where Siyuan's macro panel and Vanessa's news factors exist
        (single split at 2022, Siyuan's test start). Price strategies run here too, so
        every method can be compared on the same days.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Window:
    name: str
    start: str
    split: str
    first_walk_forward_year: int
    first_loyo_year: int
    purge_years: int = 1
    end: str | None = None


def _windows() -> dict[str, Window]:
    from gleams.config import config
    return {name: Window(name, **{k: (str(v) if k in ("start", "split", "end") and v is not None else v)
                                  for k, v in w.items()})
            for name, w in config("windows").items()}


WINDOWS = _windows()
PROTOCOLS = ["single_split", "walk_forward", "leave_one_year_out"]


@dataclass(frozen=True)
class Fold:
    protocol: str
    label: str
    train: pd.Series
    test: pd.Series


def in_window(index: pd.DatetimeIndex, window: Window) -> pd.Series:
    end = pd.Timestamp(window.end) if window.end else index[-1]
    return pd.Series((index >= pd.Timestamp(window.start)) & (index <= end), index=index)


def folds(index: pd.DatetimeIndex, window: Window, protocol: str) -> list[Fold]:
    inside = in_window(index, window)
    year = pd.Series(index.year, index=index)
    last_year = int(year[inside].max())
    out = []
    if protocol == "single_split":
        cut = pd.Timestamp(window.split)
        out.append(Fold(protocol, f"test from {cut.date()}",
                        inside & (index < cut), inside & (index >= cut)))
    elif protocol == "walk_forward":
        for y in range(window.first_walk_forward_year, last_year + 1):
            out.append(Fold(protocol, str(y), inside & (year < y), inside & (year == y)))
    elif protocol == "leave_one_year_out":
        for y in range(window.first_loyo_year, last_year + 1):
            train = inside & ((year - y).abs() > window.purge_years)
            out.append(Fold(protocol, str(y), train, inside & (year == y)))
    else:
        raise ValueError(f"unknown protocol {protocol}")
    for f in out:
        assert not (f.train & f.test).any(), "train and test overlap"
    return out
