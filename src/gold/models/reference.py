"""Benchmarks every strategy is compared with."""

import pandas as pd

from gold.models.base import Strategy, no_fit


def strategies():
    return [
        Strategy("Buy and hold", "team", "benchmark", no_fit,
                 lambda data, params: pd.Series(1.0, index=data.close.index),
                 note="always 100% GLD"),
    ]
