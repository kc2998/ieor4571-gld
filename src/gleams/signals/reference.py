"""Buy and hold: the benchmark every signal and portfolio is compared with."""

import pandas as pd

from gleams.signals.base import Signal, no_fit

BUY_AND_HOLD_DEFAULTS: dict = {}


def make_buy_and_hold(name=None, **params):
    return Signal(name or "Buy and hold", "buy_and_hold", "team", "benchmark", {}, no_fit,
                  lambda data, fitted: pd.Series(1.0, index=data.close.index),
                  note="always 100% GLD")


KINDS = {"buy_and_hold": (make_buy_and_hold, BUY_AND_HOLD_DEFAULTS)}
PRESETS = {"buy_and_hold": ("buy_and_hold", {}, "Buy and hold")}
