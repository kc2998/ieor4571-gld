"""Checks on the shared engine, protocols and strategies. Run: uv run --group ml pytest"""

import numpy as np
import pandas as pd
import pytest

from gold.backtest.engine import decision_returns, strategy_returns
from gold.backtest.ledger import self_test
from gold.data.market import MarketData, load_prices
from gold.models import registry
from gold.validation.protocols import PROTOCOLS, WINDOWS, folds

PRICES = load_prices()


def test_close_execution_matches_team_engine():
    pos = (PRICES.Close > PRICES.Close.rolling(10).mean()).astype(float)
    team = strategy_returns(PRICES.Close, pos.to_frame("x"))["x"]
    ours = decision_returns(PRICES, pos, execution="close").iloc[:, 0]
    pd.testing.assert_series_equal(ours.shift(1).iloc[2:], team.iloc[2:], check_names=False)


def test_open_execution_timing():
    pos = pd.Series(0.0, index=PRICES.index)
    pos.iloc[100] = 1.0
    r = decision_returns(PRICES, pos, cost=0, execution="open").iloc[:, 0]
    o = PRICES.Open
    assert r.iloc[100] == pytest.approx(o.iloc[102] / o.iloc[101] - 1)
    assert r.drop(r.index[100]).fillna(0).eq(0).all()


@pytest.mark.parametrize("window", sorted(WINDOWS))
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_folds(window, protocol):
    w = WINDOWS[window]
    for f in folds(PRICES.index, w, protocol):
        assert f.test.any() and f.train.any()
        assert not (f.train & f.test).any()
        train_years = set(PRICES.index[f.train].year)
        test_years = set(PRICES.index[f.test].year)
        if protocol in ("single_split", "walk_forward"):
            assert PRICES.index[f.train].max() < PRICES.index[f.test].min()
        else:
            assert all(abs(a - b) > w.purge_years for a in train_years for b in test_years)


def _price_strategies():
    return [s for s in registry() if s.needs == ("prices",)]


@pytest.mark.parametrize("strategy", _price_strategies(), ids=lambda s: s.name)
def test_no_look_ahead(strategy):
    """Changing prices after a cut must not change any position decided before it."""
    cut = pd.Timestamp("2018-01-02")
    train = pd.Series((PRICES.index >= pd.Timestamp("2005-03-01")) & (PRICES.index < pd.Timestamp("2017-01-01")),
                      index=PRICES.index)
    base, _ = strategy.run(MarketData(PRICES.copy()), train)
    shocked = PRICES.copy()
    later = shocked.index >= cut
    rng = np.random.default_rng(0)
    shocked.loc[later, ["Open", "Close"]] *= np.exp(rng.normal(0, 0.03, (later.sum(), 1))).cumprod(axis=0)
    shocked["Close"] = shocked["Close"].round(2)
    moved, _ = strategy.run(MarketData(shocked), train)
    before = PRICES.index < cut
    pd.testing.assert_series_equal(base[before], moved[before])
    assert base.between(0, 1).all()


def test_siyuan_executor():
    self_test()
