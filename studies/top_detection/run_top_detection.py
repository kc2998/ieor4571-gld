"""Reproduce the top detection results and the strategy backtest.

Steps (about 3 to 5 minutes on a laptop):
    1. Weekly GLD bars and features, zigzag tops at 5% with their type, candidate weeks
    2. Held-out detection (grouped 5-fold CV over rally episodes): lead models for all tops, blow-off tops, tops
       followed by a 10%+ fall; features kept per fold; time-shift null for the all-tops model
    3. News (2016-2026): news head, price model, and their rank average on the same weeks; null with misaligned news;
       pre-top vs post-top head and the headlines furthest along it
    4. Walk-forward signals and the accumulate/offload backtest vs buy and hold and the spread-only rule
Outputs: results/top_detection/*.csv (gitignored), report/figures/top_detection/*.png

Usage (repo root):
    uv run python studies/top_detection/run_top_detection.py            # full run
    uv run python studies/top_detection/run_top_detection.py --quick    # 2 deals, 10 shifts
"""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from gleams.paths import REPO_ROOT, RESULTS
from gleams.topmodel.cv import cv_predict, evaluate_tops, folds, mean_prauc, shift_null
from gleams.topmodel.data import episodes, load_gld_daily, weekly_bars
from gleams.topmodel.features import price_features
from gleams.topmodel.labels import candidate_weeks, label_known, lead_label, tops_table
from gleams.topmodel.news import FINBERT, _headline_embeddings, fit_head, head_direction, load_gold_articles, weekly_headline_embeddings
from gleams.topmodel.selection import nested_bayes
from gleams.topmodel.strategy import backtest, buy_and_hold, past_percentile, walk_forward_news, walk_forward_price

OUT = RESULTS / "top_detection"; FIG = REPO_ROOT / "report" / "figures" / "top_detection"


def main(quick: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    seeds = range(2 if quick else 5); n_null = 10 if quick else 40

    # 1. data, features, tops, candidates
    d = load_gld_daily(); close = d.Close; W = weekly_bars(d); F = price_features(W)
    F = F.loc[F.dropna().index[0]:]; ep = episodes(F.index, close)
    T = tops_table(close, F); cand = candidate_weeks(W, F.index)
    T.to_csv(OUT / "tops_typed.csv", index=False)
    print(f"weeks {len(F)} ({F.index[0].date()} to {F.index[-1].date()}), tops {len(T)}: {T.type.value_counts().to_dict()}")

    # 2. held-out detection, 2006-2026
    groups = {"all tops": T, "blow-off tops": T[T.type == "blowoff"], "tops before a 10%+ fall": T[T.decline <= -0.10]}
    rows, kept = [], {}
    for name, sub in groups.items():
        y = lead_label(F.index, sub.week).where(cand); log = []
        P, ya = cv_predict(F, y, ep, nested_bayes(ep, log=log), seeds=seeds)
        rows.append({"model": f"price lead model | {name}", **evaluate_tops(P, ya, list(sub.week), W.c)})
        kept[name] = (pd.Series([f for k in log for f in k]).value_counts() / len(log)).round(2)
        if name == "all tops":
            real = mean_prauc(P, ya)
            null = shift_null(y, cand, lambda ys: mean_prauc(*cv_predict(F, ys, ep, nested_bayes(ep, B=30), seeds=range(1))), n=n_null)
            rows[-1]["shift-null p"] = round(float(np.mean(null >= real)), 3)
    det = pd.DataFrame(rows).set_index("model"); det.to_csv(OUT / "detection_cv.csv")
    pd.DataFrame(kept).fillna(0).to_csv(OUT / "features_kept.csv")
    print("\nheld-out detection:\n", det.to_string()); print("\nfeatures kept per fold:\n", pd.DataFrame(kept).fillna(0).head(8).to_string())

    # 3. news, 2016-2026
    E = weekly_headline_embeddings(); X = F.join(E, how="inner"); X = X[X.notna().all(axis=1)]
    ecols = list(E.columns); pcols = list(F.columns); epx = ep.loc[X.index]; cx = cand.loc[X.index]
    tws = [w for w in T.week if w in X.index]; y = lead_label(X.index, tws).where(cx)
    head = lambda Xtr, ytr, Xte: fit_head(Xtr[ecols], ytr)[0](Xte[ecols])
    Pp, ya = cv_predict(X, y, epx, nested_bayes(epx, cols=pcols), seeds=seeds)
    Pn, _ = cv_predict(X, y, epx, head, seeds=seeds)
    Pe = 0.5 * Pp.rank(pct=True) + 0.5 * Pn.rank(pct=True)
    rng = np.random.default_rng(3); null = []
    for _ in range(500):
        sh = int(rng.integers(13, len(Pn) - 13))
        Pns = pd.DataFrame(np.roll(Pn.values, sh, axis=0), index=Pn.index, columns=Pn.columns)
        null.append(mean_prauc(0.5 * Pp.rank(pct=True) + 0.5 * Pns.rank(pct=True), ya))
    nrows = [{"model": "price lead model", **evaluate_tops(Pp, ya, tws, W.c)},
             {"model": "news head (FinBERT headlines, 16 PCs)", **evaluate_tops(Pn, ya, tws, W.c)},
             {"model": "rank average price + news", **evaluate_tops(Pe, ya, tws, W.c),
              "misaligned-news null p": round(float(np.mean(np.array(null) >= mean_prauc(Pe, ya))), 3)}]
    news = pd.DataFrame(nrows).set_index("model"); news.to_csv(OUT / "news_cv.csv"); print("\nnews, 2016-2026:\n", news.to_string())
    # pre-top vs post-top head (descriptive: post-top news reports the fall, so this is not a trading signal)
    pre = pd.Series(np.nan, index=X.index)
    for w in tws:
        i = X.index.get_loc(w); pre.iloc[i + 1: i + 4] = 0; pre.iloc[max(0, i - 2): i + 1] = 1
    ok = pre.notna(); auc = []
    for s in seeds:
        sc = pd.Series(np.nan, index=X.index)
        for fe in folds(epx[ok].values, 5, s):
            te = ok & epx.isin(fe); tr = ok & ~epx.isin(fe); sc[te] = fit_head(X.loc[tr, ecols], pre[tr])[0](X.loc[te, ecols])
        auc.append(roc_auc_score(pre[ok], sc[ok]))
    _, parts = fit_head(X.loc[ok, ecols], pre[ok]); direction = head_direction(parts)
    A = load_gold_articles(); Eh, ids = _headline_embeddings(); pos = pd.Series(np.arange(len(ids)), index=ids)
    A = A[A.article_id.isin(pos.index)].assign(score=lambda a: Eh[pos.loc[a.article_id].values] @ direction)
    A = A.drop_duplicates("title").sort_values("score")
    pd.concat([A.tail(25).iloc[::-1].assign(side="pre-top"), A.head(25).assign(side="post-top")])[
        ["side", "td", "publication", "title", "score"]].to_csv(OUT / "pre_vs_post_headlines.csv", index=False)
    print(f"\npre-top vs post-top news head, held-out ROC-AUC {np.mean(auc):.3f}")

    # 4. walk-forward signals and the strategy
    big = T[T.decline <= -0.10]; y_big = lead_label(F.index, big.week).where(cand)
    known = label_known(F.index, d.Close)  # a label is used only once its top's outcome was final
    p_big, kept_by_year = walk_forward_price(F, y_big, ep, cand, range(2011, 2027), known=known)
    sig_big = (past_percentile(p_big) >= 0.90).fillna(False)
    spr = F.spr; ret = W.c.reindex(F.index).pct_change().fillna(0); sell_spr = spr > 0.12
    rows, curves = [], {}
    for start in ["2011-01-01", "2016-01-01", "2018-01-01"]:
        st, eq = buy_and_hold(ret, start); rows.append({"from": start[:4], "strategy": "buy and hold", **st}); curves[(start, "bh")] = eq
        st, eq, _ = backtest(spr, ret, sell_spr.to_dict(), start, drift=0.02, rebuy=False)
        rows.append({"from": start[:4], "strategy": "spread rule (sell 25%/wk above 12%)", **st}); curves[(start, "v0")] = eq
        st, eq, ex = backtest(spr, ret, (sell_spr | sig_big).to_dict(), start)
        rows.append({"from": start[:4], "strategy": "spread rule + top model (10%+ tops) + buy-back", **st}); curves[(start, "top")] = (eq, ex)
    bt = pd.DataFrame(rows).round(2); bt.to_csv(OUT / "strategy_walkforward.csv", index=False)
    pd.Series({y: ", ".join(k) for y, k in kept_by_year.items()}, name="features").to_csv(OUT / "walkforward_features_by_year.csv")
    print("\nstrategy, walk-forward:\n", bt.to_string(index=False))

    # figure: signals vs tops, equity and exposure, from 2011
    st0 = "2011-01-01"; c = W.c.loc[st0:]; eq_top, ex_top = curves[(st0, "top")]
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 7.4), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.2, 0.6]})
    ax[0].plot(c.index, c, color="0.2", lw=1, label="GLD weekly close")
    s = sig_big.loc[st0:][sig_big.loc[st0:]]; ax[0].scatter(s.index, c.reindex(s.index), s=12, color="#e76f51", zorder=3, label="top model signal")
    b = big[big.top >= st0]; ax[0].scatter(b.top, close.reindex(b.top), marker="v", s=40, color="#2c5aa0", zorder=4, label="top before a 10%+ fall")
    ax[0].set_yscale("log"); ax[0].set_ylabel("GLD ($, log)"); ax[0].legend(loc="upper left")
    ax[0].set_title("Walk-forward top signals (model trained only on earlier tops)")
    for eq, lab, col in [(curves[(st0, "bh")], "buy and hold", "0.55"), (curves[(st0, "v0")], "spread rule", "#2c5aa0"),
                         (eq_top, "spread rule + top model", "#e76f51")]:
        ax[1].plot(eq.index, eq, lw=1.3, color=col, label=f"{lab} (MaxDD {100 * (eq / eq.cummax() - 1).min():.0f}%)")
    ax[1].set_ylabel("Growth of $1"); ax[1].legend(loc="upper left")
    ax[2].fill_between(ex_top.index, 0, 100 * ex_top, step="post", color="#e76f51", alpha=0.5, lw=0)
    ax[2].set_ylim(0, 105); ax[2].set_ylabel("Exposure (%)")
    ax[2].xaxis.set_major_locator(mdates.YearLocator(2)); ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for a_ in ax: a_.margins(x=0.01)
    fig.tight_layout(); fig.savefig(FIG / "top_model_strategy.png", dpi=200); plt.close(fig)
    print(f"\nsaved tables to {OUT} and figure to {FIG}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
