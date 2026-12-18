"""Paired bootstrap integrity, reproducibility and complete-date validation."""

import numpy as np
import pandas as pd
import pytest

from gleams.evaluate.volatility_inference import paired_inference


def test_identical_paths_have_zero_paired_differences_in_every_draw():
    index = pd.bdate_range("2020-01-01", periods=150)
    benchmark = np.random.default_rng(4).normal(.0004, .01, len(index))
    returns = pd.DataFrame({"Buy and hold": benchmark, "V1 EWMA": benchmark}, index=index)
    table, draws = paired_inference(returns, reps=12)
    assert set(table.scheme) == {"stationary_10", "stationary_20", "stationary_60", "quarterly"}
    assert table[["observed", "ci_lower", "ci_upper"]].eq(0).all().all()
    for sample in draws.values():
        assert sample.eq(0).all().all()


def test_paired_inference_is_seeded_and_does_not_align_incomplete_paths():
    index = pd.bdate_range("2020-01-01", periods=150)
    benchmark = np.random.default_rng(4).normal(.0004, .01, len(index))
    returns = pd.DataFrame({"Buy and hold": benchmark, "V2 EWMA": .5 * benchmark}, index=index)
    first, draws = paired_inference(returns, reps=12, seed=7)
    second, again = paired_inference(returns, reps=12, seed=7)
    pd.testing.assert_frame_equal(first, second)
    assert first.loc[first.metric.eq("sharpe_diff"), "observed"].eq(0).all()
    assert first.loc[first.metric.eq("mean_excess_annual"), "observed"].iloc[0] == pytest.approx(
        -.5 * benchmark.mean() * 252)
    for key in draws:
        pd.testing.assert_frame_equal(draws[key], again[key])
    returns.iloc[10, 1] = np.nan
    with pytest.raises(ValueError, match="common dates"):
        paired_inference(returns, reps=12)
