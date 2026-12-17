"""Checks on the shared engine, protocols, signals and portfolios. Run: uv run pytest"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

from gleams.backtest.engine import decision_returns, strategy_returns
from gleams.backtest.ledger import self_test
from gleams.data.market import MarketData, load_prices
from gleams.evaluate.protocols import PROTOCOLS, WINDOWS, folds
from gleams.paths import REPO_ROOT
from gleams.portfolio import PORTFOLIO_DEFAULTS, portfolio
from gleams.signals import GROUPS, KINDS, signal

warnings.filterwarnings("ignore", message=".*feature_weights.*")
PRICES = load_prices()
TRAIN = pd.Series((PRICES.index >= pd.Timestamp("2005-03-01")) & (PRICES.index < pd.Timestamp("2017-01-01")),
                  index=PRICES.index)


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


FAST_PRICE = [p for p in GROUPS["price"] if p not in ("arima", "top_detection")]


def _shocked(cut):
    shocked = PRICES.copy()
    later = shocked.index >= cut
    rng = np.random.default_rng(0)
    mult = np.exp(rng.normal(0, 0.03, later.sum())).cumprod()
    for c in ("Open", "High", "Low", "Close"):
        shocked.loc[later, c] *= mult
    shocked["Close"] = shocked["Close"].round(2)
    return shocked


@pytest.mark.parametrize("preset", FAST_PRICE)
def test_no_look_ahead(preset):
    """Changing prices after a cut must not change any weight or score decided before it."""
    s = signal(preset)
    cut = pd.Timestamp("2018-01-02")
    a = MarketData(PRICES.copy()); fa = s.fit(a, TRAIN)
    b = MarketData(_shocked(cut)); fb = s.fit(b, TRAIN)
    before = PRICES.index < cut
    pd.testing.assert_series_equal(s.position(a, fa)[before], s.position(b, fb)[before])
    pd.testing.assert_series_equal(s.score(a, fa)[before], s.score(b, fb)[before])
    assert s.position(a, fa).between(0, 1).all() and s.score(a, fa).between(-1, 1).all()


def test_news_event_selection_purges_incomplete_training_labels():
    """Changing prices outside a training mask cannot change a selected news rule."""
    from gleams.features.news_topics import NEWS_FEATURES

    idx = PRICES.index
    rng = np.random.default_rng(12)
    news = pd.DataFrame(rng.uniform(size=(len(idx), len(NEWS_FEATURES))), index=idx,
                        columns=NEWS_FEATURES)
    news["news_available"] = True
    train = pd.Series((idx >= "2019-01-01") & (idx < "2022-01-01"), index=idx)
    shocked_prices = _shocked("2022-01-01")
    future = shocked_prices.index >= "2022-01-01"
    shocked_prices.loc[future, ["Open", "High", "Low", "Close"]] *= 0.01
    shocked_prices["Close"] = shocked_prices["Close"].round(2)
    data_a = MarketData(PRICES.copy(), news=news)
    data_b = MarketData(shocked_prices, news=news.copy())
    signal_ = signal("news_event_buy")
    fit_a = signal_.fit(data_a, train)
    fit_b = signal_.fit(data_b, train)
    assert fit_a["rule"] == fit_b["rule"]
    assert fit_a["selection_annual_mean"] == pytest.approx(fit_b["selection_annual_mean"])
    from gleams.portfolio.combine import _purged
    purged = train & ~_purged(train, span=3)
    assert purged.sum() == 2
    assert purged.index[purged].tolist() == idx[train.to_numpy()][-2:].tolist()
    leave_year_out = pd.Series((idx.year <= 2019) | (idx.year >= 2023), index=idx)
    gap_purged = leave_year_out & ~_purged(leave_year_out, span=3)
    assert gap_purged.index[gap_purged].tolist() == \
        idx[(leave_year_out & (idx.year == 2019)).to_numpy()][-2:].tolist() + \
        idx[leave_year_out.to_numpy()][-2:].tolist()


@pytest.mark.parametrize("combine", ["equal", "inverse_vol", "factor", "regime"])
def test_portfolio_fits_on_training_days_only(combine):
    """Ensemble weights must not move when prices after the training period change."""
    members = ["ma_vote", "v1_ewma", "ma_1_10"]
    cut = pd.Timestamp("2017-01-01")
    pa = portfolio(members, combine=combine)
    wa, fa = pa.run(MarketData(PRICES.copy()), TRAIN)
    wb, fb = pa.run(MarketData(_shocked(cut)), TRAIN)
    assert fa.get("weights") == fb.get("weights")
    before = PRICES.index < cut
    pd.testing.assert_series_equal(wa[before], wb[before])
    assert wa.between(0, 1).all()


def test_vol_target_sizing_reproduces_v2():
    """Always-long signal sized by vol target = Vanessa's V2 standalone weight."""
    d = MarketData(PRICES.copy())
    v2, _ = signal("v2_ewma").run(d, TRAIN)
    port, _ = portfolio("buy_and_hold", sizing="vol_target").run(d, TRAIN)
    pd.testing.assert_series_equal(v2, port, check_names=False)


def test_parameters_are_validated():
    with pytest.raises(TypeError):
        signal("trend", windw=10)
    with pytest.raises(TypeError):
        portfolio("ma_vote", combne="factor")
    assert signal("trend", rule="fixed", fast=5, slow=20).name == "MA 5-20"


def test_parameters_doc_lists_every_setting():
    """docs/parameters.md must mention every signal and portfolio parameter."""
    doc = (REPO_ROOT / "docs" / "parameters.md").read_text()
    names = set(PORTFOLIO_DEFAULTS)
    for _, defaults in KINDS.values():
        names |= set(defaults)
    missing = [n for n in sorted(names) if not re.search(rf"`{n}`", doc)]
    assert not missing, f"undocumented parameters: {missing}"


def test_siyuan_executor():
    self_test()
