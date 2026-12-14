"""Rebuild retained-news counts and run chronological GLD regime experiments.

Run from the repo root (scikit-learn comes from the ml dependency group):
    uv run --group ml python 05_backtest/news_regimes.py
Inputs: 01_data/raw/GLD_daily_2004_2026_yfinance.csv and the three article files from the team Drive
(news_2006_2015_articles.parquet, atn_articles.parquet, news_2020_2026_articles.parquet)
in 01_data/raw/. Outputs go to results/news_regimes/ (figures in its figures/ folder) and
derived data to 01_data/processed/. Use --inventory-only to profile the files currently
present. Raw files are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import pickle
import re
import sys
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import exchange_calendars as xc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from arch.bootstrap import SPA, StationaryBootstrap
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (adjusted_rand_score, balanced_accuracy_score, brier_score_loss,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "01_data/raw"
DERIVED = ROOT / "01_data/processed"
OUT = ROOT / "results/news_regimes"
FIG = OUT / "figures"
SEED = 4571
COST = .0005
DATE = "2026-12-08"
FILES = ["news_2006_2015_articles.parquet", "atn_articles.parquet",
         "news_2020_2026_articles.parquet"]
TOPICS = {
    "fed": r"\b(fed|federal reserve|interest rate|rates|monetary|powell|yellen|bernanke)\b",
    "dollar": r"\b(dollar|greenback|usd|currency|currencies)\b",
    "inflation": r"\b(inflation|inflationary|cpi|consumer prices|deflation)\b",
    "geopolitics": r"\b(war|wars|military|attack|conflict|iran|russia|ukraine|terror|missile)\b",
    "trade": r"\b(tariff|tariffs|trade war|trade deal|trade tension|sanctions)\b",
    "physical": r"\b(jewell?ery|physical|bullion|central banks|demand|imports|mine|mining|supply)\b",
    "equities": r"\b(stocks|equities|equity|wall street|s&p|stock market)\b",
    "uncertainty": r"\b(uncertain|uncertainty|risk|risks|fear|fears|worry|worries|volatile|volatility|crisis)\b",
    "forward": r"\b(expect|expects|expected|forecast|outlook|will|may|could|likely|target|sees|seen)\b",
    "retrospective": r"\b(rose|fell|gained|lost|ended|closed|yesterday|last week|last month)\b",
}
UP = r"\b(up|rise|rises|rising|rose|gain|gains|gained|rally|rallies|rallied|higher|high|surge|surges|jump|jumps|climb|climbs|advance|advances|strengthen|bullish)\b"
DOWN = r"\b(down|fall|falls|falling|fell|drop|drops|dropped|lower|low|slide|slides|slid|slump|slumps|decline|declines|declined|loss|losses|weak|weaker|bearish)\b"
NEWS_FEATURES = [*TOPICS, "gold_up", "gold_down", "disagreement"]
PRICE_FEATURES = ["return_1", "return_5", "return_20", "vol_20", "trend_20", "trend_100"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def save_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, default=str) + "\n")


def table(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(OUT / name, index=False)


def normalized(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


def pubday(s):
    try:
        t = pd.Timestamp(s)
        if pd.isna(t):
            return pd.NaT
        if t.tzinfo:
            t = t.tz_convert("America/New_York").tz_localize(None)
        return t.normalize()
    except (ValueError, TypeError):
        return pd.NaT


def load_inventory():
    frames, inv, cols, profiles, nulls, times = [], [], [], [], [], []
    for name in FILES:
        path = RAW / name
        if not path.is_file():
            continue
        d = pd.read_parquet(path)
        inv.append(dict(file=name, bytes=path.stat().st_size, sha256=sha(path),
                        rows=len(d), columns=len(d.columns)))
        cols.extend(dict(file=name, column=c, dtype=str(d[c].dtype)) for c in d)
        for c in d:
            nulls.append(dict(file=name, column=c, missing=int(d[c].isna().sum()),
                              fraction_missing=float(d[c].isna().mean())))
        d["collection_channel"] = (name + " / " + d["channel"].fillna("unknown").astype(str)) if "channel" in d else name
        d["input_file"] = name
        d["input_row"] = np.arange(len(d))
        d["publication_day"] = d.ts.map(pubday)
        for c in ["publication", "source", "body_source", "gold_kept_by"]:
            if c not in d:
                d[c] = "unknown"
            for label, n in d[c].fillna("missing").value_counts().items():
                profiles.append(dict(file=name, field=c, value=label, rows=n))
        for c in ["ts", "trade_date"]:
            parsed = d[c].map(pubday)
            times.append(dict(file=name, field=c, first=parsed.min(), last=parsed.max(),
                              parse_failures=int(parsed.isna().sum())))
        frames.append(d)
    table("article_inventory.csv", inv)
    table("article_columns.csv", cols)
    table("article_missingness.csv", nulls)
    table("article_provenance.csv", profiles)
    table("article_dates.csv", times)
    return pd.concat(frames, ignore_index=True), inv


def calendar_prices():
    p = pd.read_csv(RAW / "GLD_daily_2004_2026_yfinance.csv", parse_dates=["Date"]).set_index("Date")
    cal = xc.get_calendar("XNYS", start="2004-01-01", end="2026-12-31")
    schedule = cal.schedule.copy()
    schedule.index = pd.DatetimeIndex(schedule.index).tz_localize(None)
    expected = schedule.loc[p.index.min():p.index.max()].index
    missing = expected.difference(p.index)
    extra = p.index.difference(expected)
    save_json("calendar_check.json", dict(missing_price_sessions=list(missing),
              unexpected_price_dates=list(extra), price_rows=len(p), calendar="XNYS",
              price_sha256=sha(RAW / "GLD_daily_2004_2026_yfinance.csv")))
    assert not len(missing) and not len(extra) and not p.index.duplicated().any()
    p["cutoff"] = schedule.loc[p.index, "close"] + pd.Timedelta(minutes=30)
    p["fill_time"] = schedule.loc[p.index, "open"].shift(-1)
    p["order_time"] = p.fill_time - pd.Timedelta(minutes=5)
    p["target_end"] = schedule.loc[p.index, "open"].shift(-2)
    p["target"] = p.Open.shift(-2) / p.Open.shift(-1) - 1
    r = p.Close.pct_change()
    p["return_1"], p["return_5"], p["return_20"] = r, p.Close.pct_change(5), p.Close.pct_change(20)
    p["vol_20"] = r.rolling(20).std()
    p["trend_20"] = p.Close / p.Close.rolling(20).mean() - 1
    p["trend_100"] = p.Close / p.Close.rolling(100).mean() - 1
    return p, schedule


def articles_daily(d, schedule):
    d = d.copy()
    d["row_key"] = d.input_file + ":" + d.input_row.astype(str)
    d["headline_key"] = d.title.fillna("").map(normalized)
    d["url_key"] = d.url.fillna("").astype(str).str.lower().str.replace(r"[?#].*$", "", regex=True).str.rstrip("/")
    d["body_hash"] = d.article_clean.fillna("").map(lambda s: hashlib.sha256(str(s).encode()).hexdigest() if str(s).strip() else "")
    d["has_body"] = d.article_clean.fillna("").astype(str).str.strip().ne("")
    d["publication"] = d.publication.fillna("unknown")
    d["source"] = d.source.fillna("unknown")
    d["strict_eligible"] = False
    d["strict_exclusion"] = "no contemporaneous exact-version availability evidence; retrospectively filtered corpus"
    d["exact_version_observed_at"] = pd.NaT
    bound = (d.publication_day + pd.Timedelta(days=2)).dt.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous=False).dt.tz_convert("UTC")
    d["assumed_available_by"] = bound
    closes = schedule["close"]
    positions = closes.searchsorted(bound + pd.Timedelta(hours=1))
    d["decision_date"] = [closes.index[i] if i < len(closes) and pd.notna(b) else pd.NaT for i,b in zip(positions,bound)]
    d["assigned_cutoff"] = pd.to_datetime(d.decision_date.map(schedule["close"])) + pd.Timedelta(minutes=30)
    valid = d.assumed_available_by.notna() & d.assigned_cutoff.notna()
    assert (d.loc[valid, "assumed_available_by"] + pd.Timedelta(hours=1) <= d.loc[valid, "assigned_cutoff"]).all()
    d = d.sort_values(["publication_day", "input_file", "input_row"], kind="stable")
    seen_url, seen_head, recent = set(), {}, {}
    near_pairs=[]
    duplicate, kinds = [], []
    for row in d.itertuples():
        kind = ""
        if not row.headline_key or pd.isna(row.publication_day):
            kind = "missing_headline_or_date"
        elif bool(row.is_live_page):
            kind = "live_page"
        elif row.url_key and row.url_key in seen_url:
            kind = "earlier_url"
        elif row.headline_key in seen_head and (row.publication_day-seen_head[row.headline_key]).days<=2:
            kind = "earlier_exact_headline"
        else:
            prior = recent.get(row.publication, [])
            prior = [(dt,h) for dt,h in prior if (row.publication_day-dt).days <= 2]
            for dt,h in prior:
                if min(len(h),len(row.headline_key))<26 or min(len(h),len(row.headline_key))/max(len(h),len(row.headline_key))<.94:
                    continue
                if re.findall(r"\d+",h)!=re.findall(r"\d+",row.headline_key):
                    continue
                matcher=SequenceMatcher(None,h,row.headline_key)
                if matcher.quick_ratio()>=.94 and matcher.ratio() >= .94:
                    kind = "earlier_near_headline"
                    near_pairs.append(dict(earlier_date=dt,later_date=row.publication_day,publication=row.publication,earlier_headline=h,later_headline=row.headline_key))
                    break
            prior.append((row.publication_day,row.headline_key))
            recent[row.publication] = prior
        duplicate.append(bool(kind))
        kinds.append(kind or "retained")
        if row.url_key:
            seen_url.add(row.url_key)
        if row.headline_key:
            seen_head[row.headline_key]=row.publication_day
    d["excluded_from_headline_features"],d["dedup_reason"] = duplicate,kinds
    titles = d.title.fillna("").str.lower()
    for name, pattern in TOPICS.items():
        d[name] = titles.str.contains(pattern.replace("\\b(","\\b(?:"), regex=True).astype(float)
    gold_clause = titles.str.extract(r"((?:gold|bullion|precious metal)[^.;:]{0,85})",expand=False).fillna("")
    d["gold_up"] = gold_clause.str.contains(UP.replace("\\b(","\\b(?:"),regex=True).astype(float)
    d["gold_down"] = gold_clause.str.contains(DOWN.replace("\\b(","\\b(?:"),regex=True).astype(float)
    ledgercols = ["row_key","article_id","input_file","collection_channel","publication","source","body_source","ts","has_time","trade_date","publication_day","decision_date","assumed_available_by","assigned_cutoff","exact_version_observed_at","strict_eligible","strict_exclusion","has_body","body_hash","dedup_reason","excluded_from_headline_features"]
    d[ledgercols].to_parquet(DERIVED / "news_availability_ledger.parquet",index=False)
    table("duplicate_summary.csv",d.groupby(["input_file","dedup_reason"]).size().rename("rows").reset_index())
    table("near_duplicate_pairs.csv",near_pairs)
    identity=[]
    for file,g in d.groupby("input_file"):
        identity.append(dict(file=file,duplicate_ids=int(g.article_id.duplicated().sum()),duplicate_urls=int(g.url_key.ne("").sum()-g.loc[g.url_key.ne(""),"url_key"].nunique()),duplicate_body_hashes=int(g.body_hash.ne("").sum()-g.loc[g.body_hash.ne(""),"body_hash"].nunique()),date_only_rows=int((~g.has_time.fillna(False)).sum()),midnight_timestamps=int(g.ts.map(lambda z:pd.Timestamp(z).hour==0 if pd.notna(z) else False).sum()),missing_publication_dates=int(g.publication_day.isna().sum()),inherited_body_usable=int(g.body_usable.fillna(False).sum()),live_pages=int(g.is_live_page.fillna(False).sum())))
    table("article_identity_timing.csv",identity)
    lag=(pd.to_datetime(d.trade_date)-d.publication_day).dt.days
    table("stored_date_lags.csv",pd.DataFrame(dict(input_file=d.input_file,lag_calendar_days=lag)).groupby(["input_file","lag_calendar_days"],dropna=False).size().rename("rows").reset_index())
    coverage,calendar_panels,session_panels=[],[],[]
    for (file,outlet),g in d.groupby(["input_file","publication"]):
        byday=g.groupby("publication_day").agg(retained_file_rows=("row_key","size"),body_rows=("has_body","sum"),deduplicated_headline_rows=("excluded_from_headline_features",lambda x:int((~x).sum())))
        byday=byday.reindex(pd.date_range(g.publication_day.min(),g.publication_day.max()),fill_value=0)
        byday.index.name="publication_day"
        byday["input_file"],byday["publication"]=file,outlet
        byday["collection_status"]=np.where(byday.retained_file_rows.gt(0),"observed_articles","zero_observed_collection_unknown")
        calendar_panels.append(byday.reset_index())
        idx = schedule.loc[g.decision_date.min():g.decision_date.max()].index
        bysession=g.groupby("decision_date").agg(retained_file_rows=("row_key","size"),body_rows=("has_body","sum"),deduplicated_headline_rows=("excluded_from_headline_features",lambda x:int((~x).sum())))
        bysession=bysession.reindex(idx,fill_value=0)
        bysession.index.name="decision_date"
        bysession["input_file"],bysession["publication"]=file,outlet
        bysession["collection_status"]=np.where(bysession.retained_file_rows.gt(0),"observed_articles","zero_observed_collection_unknown")
        session_panels.append(bysession.reset_index())
        counts=bysession.retained_file_rows
        zeros=counts.eq(0)
        runs=zeros.groupby((~zeros).cumsum()).sum()
        coverage.append(dict(file=file,outlet=outlet,sessions=len(idx),zero_observed_sessions=int(zeros.sum()),max_zero_observed_run=int(runs.max()),median_rows=float(counts.median()),p95_rows=float(counts.quantile(.95)),max_rows=int(counts.max())))
    table("outlet_coverage.csv",coverage)
    rawdaily=pd.concat(calendar_panels,ignore_index=True)
    tradecounts=pd.concat(session_panels,ignore_index=True)
    assert int(rawdaily.retained_file_rows.sum())==len(d)
    assert int(tradecounts.retained_file_rows.sum())==len(d)
    rawdaily.to_csv(DERIVED / "news_outlet_calendar_daily.csv",index=False)
    tradecounts.to_csv(DERIVED / "news_outlet_session_daily.csv",index=False)
    kept=d.loc[~d.excluded_from_headline_features].copy()
    return d,kept


def daily_features(kept, p, supported=None):
    q=kept if supported is None else kept.loc[kept.channel.isin(supported)]
    cols=NEWS_FEATURES[:-1]
    sums=q.groupby("decision_date")[cols].sum().reindex(p.index,fill_value=0).rolling(5,min_periods=1).sum()
    counts=q.groupby("decision_date").size().reindex(p.index,fill_value=0).rolling(5,min_periods=1).sum()
    f=sums.div(counts.replace(0,np.nan),axis=0)
    f["disagreement"]=2*np.minimum(f.gold_up,f.gold_down)
    f["news_count_5"]=counts
    f["news_available"]=counts.gt(0)
    return f


def model_hash(obj):
    return hashlib.sha256(pickle.dumps(obj,protocol=5)).hexdigest()


def fit_states(x,train_end, family):
    train=x.loc["2016-01-01":train_end].dropna()
    early=train.loc[:"2018-12-31"]
    hold=train.loc["2019-01-01":]
    search=[]
    for k in [2,3,4]:
        s=StandardScaler().fit(early)
        km=KMeans(n_clusters=k,random_state=SEED,n_init=20).fit(s.transform(early))
        a=km.predict(s.transform(hold))
        occupancy=np.bincount(a,minlength=k)/len(a)
        score=silhouette_score(s.transform(hold),a,sample_size=min(1000,len(a)),random_state=SEED) if len(np.unique(a))>1 else -1
        search.append(dict(family=family,k=k,holdout_silhouette=score,min_occupancy=float(occupancy.min()),acceptable=bool(occupancy.min()>=.10)))
    good=[v for v in search if v["acceptable"]]
    best=max(good or search,key=lambda z:z["holdout_silhouette"])
    scaler=StandardScaler().fit(train)
    model=KMeans(n_clusters=best["k"],random_state=SEED,n_init=30).fit(scaler.transform(train))
    states=pd.Series(-1,index=x.index,dtype=int)
    valid=x.notna().all(axis=1)
    states.loc[valid]=model.predict(scaler.transform(x.loc[valid]))
    distance=pd.Series(np.nan,index=x.index)
    distance.loc[valid]=model.transform(scaler.transform(x.loc[valid])).min(axis=1)
    threshold=float(distance.loc[train.index].quantile(.99))
    centers=pd.DataFrame(scaler.inverse_transform(model.cluster_centers_),columns=x.columns)
    centers.insert(0,"state",np.arange(len(centers)))
    early_scaler=StandardScaler().fit(early)
    early_model=KMeans(n_clusters=best["k"],random_state=SEED,n_init=30).fit(early_scaler.transform(early))
    stability=adjusted_rand_score(early_model.predict(early_scaler.transform(hold)),model.predict(scaler.transform(hold)))
    table(f"{family}_centroids.csv",centers)
    save_json(f"{family}_model.json",dict(k=best["k"],fit_start=str(train.index.min()),fit_end=str(train.index.max()),rows=len(train),feature_columns=list(x),object_hash=model_hash((scaler,model)),distance_threshold_99=threshold,development_assignment_stability_ari=stability))
    with (OUT / f"{family}_model.pkl").open("wb") as handle:
        pickle.dump((scaler,model),handle)
    return states,distance,threshold,search


def net_returns(pos,target,cost=COST):
    turnover=pos.diff().abs()
    turnover.iloc[0]=abs(pos.iloc[0])
    return pos*target-cost*turnover,turnover


def metrics(r,pos=None,turnover=None,cost=COST):
    wealth=np.r_[1,np.cumprod(1+r.to_numpy())]
    risk=r.std(ddof=1)
    return dict(sessions=len(r),daily_mean_pct=r.mean()*100,daily_risk_pct=risk*100,
                annual_mean_pct=r.mean()*252*100,annual_risk_pct=risk*np.sqrt(252)*100,
                total_return_pct=(wealth[-1]-1)*100,max_drawdown_pct=np.min(wealth/np.maximum.accumulate(wealth)-1)*100,
                sharpe=r.mean()/risk*np.sqrt(252) if risk>0 else np.nan,
                turnover=float(turnover.sum()) if turnover is not None else np.nan,
                trades=int(turnover.gt(0).sum()) if turnover is not None else 0,
                mean_exposure_pct=pos.mean()*100 if pos is not None else np.nan,
                cash_sessions_pct=pos.eq(0).mean()*100 if pos is not None else np.nan,
                charged_cost_pct=float(turnover.sum()*cost*100) if turnover is not None else 0)


def eda(d,kept,p):
    kept["channel"]=kept.publication.astype(str)
    dev=kept.loc[kept.decision_date.between(pd.Timestamp("2016-01-01"),pd.Timestamp("2022-12-31"))]
    supported=sorted(kept.loc[kept.decision_date.between(pd.Timestamp("2016-01-01"),pd.Timestamp("2019-12-31")),"channel"].unique())
    f=daily_features(kept,p,supported)
    allf=daily_features(kept,p)
    f.to_parquet(DERIVED / "news_daily_features.parquet")
    desc=f.loc["2016":"2022",NEWS_FEATURES].describe().T
    desc["lag_1_autocorrelation"]=f.loc["2016":"2022",NEWS_FEATURES].apply(lambda z:z.autocorr())
    desc["missing_fraction"]=f.loc["2016":"2022",NEWS_FEATURES].isna().mean()
    table("factor_eda.csv",desc.reset_index(names="factor"))
    f.loc["2016":"2022",NEWS_FEATURES].corr().to_csv(OUT / "factor_correlations.csv")
    mix=dev.groupby(["publication","collection_channel"])[NEWS_FEATURES[:-1]].mean()
    table("development_factor_by_channel.csv",mix.reset_index())
    counts=d.groupby([d.publication_day.dt.to_period("M").dt.to_timestamp(),"publication"]).size().unstack(fill_value=0)
    table("monthly_outlet_counts.csv",counts.reset_index())
    year=d.groupby(d.publication_day.dt.year).agg(rows=("row_key","size"),body_rows=("has_body","sum"),duplicates=("excluded_from_headline_features","sum"),strict_rows=("strict_eligible","sum"))
    table("yearly_article_coverage.csv",year.reset_index(names="year"))
    fig,axes=plt.subplots(2,1,figsize=(7,7.2),sharex=True,layout="constrained")
    grouped=counts.reindex(columns=["Reuters","CNBC","MarketWatch"],fill_value=0).copy()
    grouped["Other publishers"]=counts.drop(columns=["Reuters","CNBC","MarketWatch"]).sum(axis=1)
    axes[0].stackplot(grouped.index,*[grouped[c] for c in grouped],labels=list(grouped),colors=["#2166ac","#67a9cf","#8c6bb1","#bdbdbd"],linewidth=0)
    axes[0].set(title="Article collection changes across the sample",ylabel="Articles per month",xlabel="")
    axes[0].legend(fontsize=13,ncol=1,loc="upper left",frameon=False)
    axes[0].set_xlim(pd.Timestamp("2006-01-01"),pd.Timestamp("2027-01-01"))
    annual_dates=pd.to_datetime(year.index.astype(str)+"-07-01")
    axes[1].plot(annual_dates,year.body_rows/year.rows*100,color="#2166ac",marker="o",markersize=3)
    axes[1].set(title="Body availability; 2026 ends November 19",ylabel="% of that year's articles",xlabel="Publication year",ylim=(-3,108))
    axes[1].text(.02,.76,"Exact-version verified:\n0% in every year",transform=axes[1].transAxes,va="top",fontsize=13,bbox=dict(facecolor="white",edgecolor="none",pad=2))
    ticks=pd.to_datetime(["2006-01-01","2010-01-01","2014-01-01","2018-01-01","2022-01-01","2026-01-01"])
    axes[1].set_xticks(ticks,labels=[str(t.year) for t in ticks])
    axes[0].annotate("Partial November",xy=(grouped.index[-1],float(grouped.iloc[-1].sum())),xytext=(pd.Timestamp("2021-01-01"),950),textcoords="data",ha="left",va="bottom",fontsize=13,color="#555555",bbox=dict(facecolor="white",edgecolor="none",pad=2),arrowprops=dict(arrowstyle="-",color="#777777",lw=1,connectionstyle="angle,angleA=0,angleB=90,rad=0"))
    finishfig(fig,"coverage")
    fig,ax=plt.subplots(figsize=(7,5.4),layout="constrained")
    values=f.loc["2016":"2022",NEWS_FEATURES[:-1]].mean().sort_values()
    labels={"fed":"Fed policy","dollar":"Dollar","inflation":"Inflation","geopolitics":"Geopolitical events","trade":"Trade and tariffs","physical":"Physical supply/demand","equities":"Equities","uncertainty":"Uncertainty words","forward":"Forward-looking words","retrospective":"Retrospective words","gold_up":"Gold rising words","gold_down":"Gold falling words"}
    ax.barh([labels[k] for k in values.index],values*100,color="#2166ac")
    ax.set(xlabel="Daily mean headline share (%)",xlim=(0,45),xticks=[0,10,20,30,40])
    fig.suptitle("Headline topics, 2016–2022",fontsize=17)
    for i,v in enumerate(values):
        if v==values.max():
            ax.text(v*100-.7,i,f"{v*100:.1f}",ha="right",va="center",fontsize=13,color="white")
        else:
            ax.text(v*100+.4,i,f"{v*100:.1f}",va="center",fontsize=13)
    ax.grid(axis="x",alpha=.16)
    finishfig(fig,"factors")
    save_json("feature_contract.json",dict(news_window_sessions=5,topics=TOPICS,gold_up_regex=UP,gold_down_regex=DOWN,
        sentiment_limitation="direction words within 85 characters after gold/bullion; lexical price-direction proxy, not validated sentiment",
        supported_publishers=supported,availability_assumption="headline at end of next New York calendar day after reported publication day, plus one hour buffer; first eligible exchange close, next open fill",
        sensitivity_assumption="continuing publishers treated as comparable across collection changes; new publishers excluded; guarded channel switch falls back for unseen collection channels",
        strict_news_eligible=int(d.strict_eligible.sum()),all_news_denominator_available=False,body_used_in_models=False))
    return f,allf,kept,supported


def finishfig(fig,name):
    for ax in fig.axes:
        ax.spines[["top","right"]].set_visible(False)
        if name=="factors":
            ax.grid(False,axis="y")
        else:
            ax.grid(axis="y",alpha=.16)
        ax.set_axisbelow(True)
    fig.savefig(FIG / f"{DATE}_news_{name}.png",dpi=160)
    plt.close(fig)


def fit_logistic(x,y,train,c):
    means=x.loc[train].median().fillna(0)
    z=x.fillna(means)
    scaler=StandardScaler().fit(z.loc[train])
    model=LogisticRegression(C=c,max_iter=2000,random_state=SEED).fit(scaler.transform(z.loc[train]),y.loc[train].gt(0))
    predictions=pd.Series(model.predict_proba(scaler.transform(z))[:,1],index=x.index)
    return predictions,model_hash((means,scaler,model))


def fit_ar(p,train,order):
    x=pd.DataFrame({f"lag_{j}":p.target.shift(j+1) for j in range(1,order+1)},index=p.index)
    design=np.column_stack([np.ones(len(p)),x.to_numpy()])
    valid=np.isfinite(design).all(axis=1)
    use=train & valid
    coef=np.linalg.lstsq(design[use],p.target.loc[use],rcond=None)[0]
    pred=pd.Series(design@coef,index=p.index)
    return pred,model_hash(coef)


def forecast_methods(p,f,write=True):
    positions=pd.DataFrame(index=p.index)
    forecasts=pd.DataFrame(index=p.index)
    positions["buy_hold"],positions["cash"]=1.,0.
    ma_names,filtered=[],[]
    for fast in [1,5,10,20]:
        for slow in [10,20,50,100,200]:
            if fast>=slow:
                continue
            ratio=p.Close.rolling(fast).mean()/p.Close.rolling(slow).mean()-1
            name=f"ma_{fast}_{slow}"
            positions[name]=ratio.gt(0).astype(float)
            ma_names.append(name)
            for threshold in [.005,.01]:
                name=f"ma_{fast}_{slow}_filter_{threshold}"
                positions[name]=ratio.gt(threshold).astype(float)
                filtered.append(name)
    positions["ma_fixed_1_10"]=positions.ma_1_10
    positions["ma_majority"]=(positions[ma_names].mean(axis=1)>.5).astype(float)
    positions["ma_fraction"]=positions[ma_names].mean(axis=1)
    xprice=p[PRICE_FEATURES].copy()
    xnews=pd.concat([xprice,f[NEWS_FEATURES]],axis=1)
    xnews["missing_news"]=~f.news_available
    knownprice=xprice.notna().all(axis=1)
    xprice=xprice.fillna(0)
    close_r=p.Close.pct_change().fillna(0)
    ewma=np.sqrt(close_r.pow(2).ewm(alpha=.06,adjust=False).mean()*252)
    folds,choices,hashes,params=[],[],[],[]
    for year,end in [(2020,"2020-12-31"),(2021,"2021-12-31"),(2022,"2022-12-31"),(2023,"2026-12-31")]:
        start=pd.Timestamp(f"{year}-01-01")
        cutoff=p.loc[p.index<start,"cutoff"].iloc[-1]
        train=(p.index>=pd.Timestamp("2016-01-01")) & (p.index<start) & (p.target_end<=cutoff) & p.target.notna() & knownprice
        inner_start=pd.Timestamp(f"{year-1}-01-01")
        inner_cutoff=p.loc[p.index<inner_start,"cutoff"].iloc[-1]
        innertrain=(p.index>=pd.Timestamp("2016-01-01")) & (p.index<inner_start) & (p.target_end<=inner_cutoff) & p.target.notna() & knownprice
        inner=(p.index>=inner_start) & (p.index<start) & (p.target_end<=cutoff) & p.target.notna() & knownprice
        test=(p.index>=start)&(p.index<=pd.Timestamp(end))&p.target.notna()&knownprice
        folds.append(dict(fold=year,train_first=p.index[train].min(),train_last=p.index[train].max(),max_training_target_end=p.loc[train,"target_end"].max(),fit_cutoff=cutoff,inner_start=inner_start,test_first=p.index[test].min(),test_last=p.index[test].max(),test_sessions=int(test.sum()),parameters_frozen_to_2026=(year==2023)))
        assert (p.loc[train,"target_end"]<=cutoff).all()
        for alias,names in [("ma_selected",ma_names),("ma_filtered_selected",filtered)]:
            scores={name:net_returns(positions.loc[inner,name],p.loc[inner,"target"])[0].mean() for name in names}
            chosen=max(scores,key=scores.get)
            positions.loc[test,alias]=positions.loc[test,chosen]
            choices.append(dict(fold=year,family=alias,chosen=chosen,criterion="past-year net mean",inner_score=scores[chosen]))
        for family,x,eligible in [("logistic_price",xprice,pd.Series(True,index=p.index)),("logistic_news",xnews,f.news_available)]:
            scores={}
            for c in [.1,1.,10.]:
                prob,_=fit_logistic(x,p.target,innertrain & eligible,c)
                scores[c]=brier_score_loss(p.loc[inner & eligible,"target"].gt(0),prob.loc[inner & eligible])
            chosen=min(scores,key=scores.get)
            for c in [.1,1.,10.]:
                prob,h=fit_logistic(x,p.target,train & eligible,c)
                name=f"{family}_c{c}"
                forecasts.loc[test,name]=prob.loc[test]
                positions.loc[test,name]=prob.loc[test].gt(.5).astype(float)
                if family=="logistic_news":
                    fallback=positions.loc[test,f"logistic_price_c{c}"]
                    positions.loc[test,name]=positions.loc[test,name].where(f.news_available.loc[test],fallback)
                    forecasts.loc[test,name]=forecasts.loc[test,name].where(f.news_available.loc[test],forecasts.loc[test,f"logistic_price_c{c}"])
                hashes.append(dict(fold=year,method=name,hash=h))
            alias=f"{family}_c{chosen}"
            positions.loc[test,family]=positions.loc[test,alias]
            forecasts.loc[test,family]=forecasts.loc[test,alias]
            choices.append(dict(fold=year,family=family,chosen=alias,criterion="past-year Brier",inner_score=scores[chosen]))
        ar_scores={}
        for order in [0,1,5]:
            pred,_=fit_ar(p,innertrain,order)
            ar_scores[order]=float(np.mean((pred.loc[inner]-p.loc[inner,"target"])**2))
            pred,h=fit_ar(p,train,order)
            name=f"ar_{order}"
            positions.loc[test,name]=pred.loc[test].gt(0).astype(float)
            forecasts.loc[test,name]=pred.loc[test]
            hashes.append(dict(fold=year,method=name,hash=h))
        chosen=min(ar_scores,key=ar_scores.get)
        positions.loc[test,"ar_selected"]=positions.loc[test,f"ar_{chosen}"]
        forecasts.loc[test,"ar_selected"]=forecasts.loc[test,f"ar_{chosen}"]
        choices.append(dict(fold=year,family="ar_selected",chosen=f"ar_{chosen}",criterion="past-year MSE",inner_score=ar_scores[chosen]))
        forecasts.loc[test,"zero_return"]=0.
        forecasts.loc[test,"majority_probability"]=p.loc[train,"target"].gt(0).mean()
        positions.loc[test,"majority_direction"]=float(p.loc[train,"target"].gt(0).mean()>=.5)
        target_vol=close_r.loc[train].std()*np.sqrt(252)
        gate=ewma.loc[train].median()
        positions.loc[test,"ewma_gate"]=ewma.loc[test].lt(gate).astype(float)
        positions.loc[test,"ewma_target"]=(target_vol/ewma.loc[test]).clip(0,1)
        gfit=arch_model(close_r.loc[train]*100,mean="Constant",vol="GARCH",p=1,q=1,rescale=False).fit(disp="off",show_warning=False)
        par=gfit.params
        if gfit.convergence_flag!=0:
            raise RuntimeError(f"GARCH did not converge for {year}")
        gvol=pd.Series(np.nan,index=p.index)
        variance=float(gfit.conditional_volatility.iloc[-1]**2)
        last_r=float(close_r.loc[train].iloc[-1]*100)
        variance=par["omega"]+par["alpha[1]"]*(last_r-par["mu"])**2+par["beta[1]"]*variance
        update=(p.index>p.index[train].max()) & (p.index<=pd.Timestamp(end))
        for dt in p.index[update]:
            variance=par["omega"]+par["alpha[1]"]*(close_r.loc[dt]*100-par["mu"])**2+par["beta[1]"]*variance
            gvol.loc[dt]=np.sqrt(variance*252)/100
        ggate=float(np.median(gfit.conditional_volatility)*np.sqrt(252)/100)
        positions.loc[test,"garch_gate"]=gvol.loc[test].lt(ggate).astype(float)
        positions.loc[test,"garch_target"]=(target_vol/gvol.loc[test]).clip(0,1)
        params.append(dict(fold=year,target_vol=target_vol,ewma_gate=gate,garch_gate=ggate,**par.to_dict()))
        hashes.append(dict(fold=year,method="garch",hash=model_hash(par)))
    singles=["buy_hold","cash","ma_fixed_1_10","ma_selected","ma_filtered_selected","ma_majority","ma_fraction","logistic_price","logistic_news","ar_selected","majority_direction","ewma_gate","ewma_target","garch_gate","garch_target"]
    if write:
        table("fold_boundaries.csv",folds)
        table("method_selection.csv",choices)
        table("fitted_hashes.csv",hashes)
        table("volatility_parameters.csv",params)
        positions.to_parquet(DERIVED / "news_method_positions.parquet")
        forecasts.to_parquet(DERIVED / "news_method_forecasts.parquet")
    return positions,forecasts,singles,pd.DataFrame(hashes),pd.DataFrame(choices)


def choose_map(states,positions,p,singles,valid):
    scores={n:net_returns(positions.loc[valid,n],p.loc[valid,"target"])[0] for n in singles if n!="cash"}
    means={n:r.mean() for n,r in scores.items()}
    global_method=max(means,key=means.get)
    mapping={}
    rows=[]
    for state in sorted(states.loc[valid].unique()):
        mask=states.loc[valid].eq(state)
        n=int(mask.sum())
        best=max(scores,key=lambda name:scores[name].loc[mask].mean()) if state>=0 and n>=126 else global_method
        mapping[int(state)]=best
        for method,r in scores.items():
            rows.append(dict(state=state,sessions=n,method=method,annual_mean_pct=r.loc[mask].mean()*252*100,selected=method==best,fallback=state<0 or n<126))
    return global_method,mapping,rows


def apply_switch(states,mapping,global_method,positions):
    methods=states.map(mapping).fillna(global_method)
    vals=np.array([positions.loc[dt,name] for dt,name in methods.items()])
    return pd.Series(vals,index=states.index),methods


def bootstrap_indices(n,reps,block,rng):
    starts=rng.integers(n,size=(reps,n),dtype=np.int32)
    restart=rng.random((reps,n))<1/block
    for j in range(1,n):
        starts[:,j]=np.where(restart[:,j],starts[:,j],(starts[:,j-1]+1)%n)
    return starts


def sample_statistics(a):
    mean=a.mean(axis=1)
    sd=a.std(axis=1,ddof=1)
    sharpe=np.divide(mean*np.sqrt(252),sd,out=np.zeros_like(mean),where=sd>0)
    wealth=np.concatenate([np.ones((len(a),1)),np.cumprod(1+a,axis=1)],axis=1)
    dd=(wealth/np.maximum.accumulate(wealth,axis=1)-1).min(axis=1)
    return np.column_stack([mean*252,sharpe,dd])


def inference(returns,comparisons,reps=5000):
    rng=np.random.default_rng(SEED)
    rows=[]
    actual={name:sample_statistics(returns[name].to_numpy()[None,:])[0] for name in returns}
    for label,block in [("stationary_10",10),("stationary_20",20),("stationary_60",60),("calendar_quarter",None)]:
        if block:
            ix=bootstrap_indices(len(returns),reps,block,rng)
        else:
            groups=[np.flatnonzero(returns.index.to_period("Q")==q) for q in returns.index.to_period("Q").unique()]
            ix=np.empty((reps,len(returns)),dtype=np.int32)
            for b in range(reps):
                chosen=[]
                while sum(len(z) for z in chosen)<len(returns):
                    chosen.append(groups[rng.integers(len(groups))])
                ix[b]=np.concatenate(chosen)[:len(returns)]
        names=set(n for pair in comparisons for n in pair)
        samples={name:sample_statistics(returns[name].to_numpy()[ix]) for name in names}
        for lhs,rhs in comparisons:
            point=actual[lhs]-actual[rhs]
            boot=samples[lhs]-samples[rhs]
            for j,metric in enumerate(["annual_mean_difference","sharpe_difference","max_drawdown_difference"]):
                lo,hi=np.quantile(boot[:,j],[.025,.975])
                pv=float((1+np.sum(np.abs(boot[:,j]-point[j])>=abs(point[j])))/(reps+1))
                rows.append(dict(block=label,lhs=lhs,rhs=rhs,metric=metric,estimate=point[j],ci_low=lo,ci_high=hi,centered_bootstrap_p=pv,reps=reps))
    table("paired_bootstrap.csv",rows)
    spa=[]
    candidates=returns.drop(columns=["buy_hold","cash"],errors="ignore")
    equivalent=[]
    distinct={}
    for name in candidates:
        values=candidates[name]
        if (values-returns.buy_hold).std()<1e-12:
            equivalent.append(dict(method=name,representative="buy_hold",reason="zero-variance loss differential"))
            continue
        digest=hashlib.sha256(values.to_numpy().tobytes()).hexdigest()
        if digest in distinct:
            equivalent.append(dict(method=name,representative=distinct[digest],reason="identical return path"))
        else:
            distinct[digest]=name
    other=candidates[list(distinct.values())]
    table("spa_equivalent_rules.csv",equivalent)
    for block in [10,20,60]:
        test=SPA(-returns.buy_hold.to_numpy(),-other.to_numpy(),block_size=block,reps=reps,seed=SEED)
        test.compute()
        spa.append(dict(block=block,strategies=len(other.columns),registered_candidates=len(candidates.columns),reps=reps,**test.pvalues.to_dict()))
    table("spa.csv",spa)


def run_experiment(p,f,allf,kept,supported,schedule,inv):
    news_x=f[NEWS_FEATURES]
    price_x=p[PRICE_FEATURES]
    joint_x=pd.concat([news_x,price_x],axis=1)
    states,searches,distances,thresholds={},[],{},{}
    for family,x in [("news",news_x),("price",price_x),("joint",joint_x)]:
        state,dist,threshold,search=fit_states(x,"2019-12-31",family)
        states[family],distances[family],thresholds[family]=state,dist,threshold
        searches.extend(search)
    table("regime_search.csv",searches)
    positions,forecasts,singles,hashes,choices=forecast_methods(p,f)
    mapping_cutoff=p.loc[p.index<pd.Timestamp("2023-01-01"),"cutoff"].iloc[-1]
    valid=(p.index>=pd.Timestamp("2020-01-01"))&(p.index<=pd.Timestamp("2022-12-31"))&p.target.notna()&(p.target_end<=mapping_cutoff)
    final=(p.index>=pd.Timestamp("2023-01-01"))&p.target.notna()
    test_index=p.index[final]
    stateframe=pd.DataFrame(states)
    switch_names=[]
    maps={}
    selections=[]
    for family,state in states.items():
        eligible_singles=[n for n in singles if family!="price" or n!="logistic_news"]
        global_method,mapping,rows=choose_map(state,positions,p,eligible_singles,valid)
        maps[family]=dict(global_method=global_method,state_mapping=mapping,validation_sessions=int(valid.sum()),min_state_sessions=126,freeze_cutoff=mapping_cutoff,max_validation_target_end=p.loc[valid,"target_end"].max())
        table(f"{family}_validation_scores.csv",rows)
        pos,method=apply_switch(state.loc[test_index],mapping,global_method,positions)
        positions.loc[test_index,f"{family}_switch"]=pos
        switch_names.append(f"{family}_switch")
        positions.loc[test_index,f"{family}_global"]=positions.loc[test_index,global_method]
        selections.extend(dict(date=dt,family=family,state=int(state.loc[dt]),method=method.loc[dt],fallback=int(state.loc[dt])<0) for dt in test_index)
    guarded=kept.copy()
    guarded["channel"]=guarded.publication.astype(str)+" / "+guarded.collection_channel.astype(str)
    past_channels=set(guarded.loc[guarded.decision_date<pd.Timestamp("2020-01-01"),"channel"])
    guarded_f=daily_features(guarded,p,past_channels)
    with (OUT / "news_model.pkl").open("rb") as handle:
        scaler,model=pickle.load(handle)
    guarded_state=pd.Series(-1,index=test_index,dtype=int)
    guard_valid=guarded_f.loc[test_index,NEWS_FEATURES].notna().all(axis=1)
    if guard_valid.any():
        guarded_state.loc[guard_valid]=model.predict(scaler.transform(guarded_f.loc[test_index[guard_valid],NEWS_FEATURES]))
    guard_pos,guard_method=apply_switch(guarded_state,maps["news"]["state_mapping"],maps["news"]["global_method"],positions)
    positions.loc[test_index,"channel_guarded_news_switch"]=guard_pos
    switch_names.append("channel_guarded_news_switch")
    table("channel_guarded_test_states.csv",pd.DataFrame(dict(date=test_index,state=guarded_state,method=guard_method,news_count_5=guarded_f.loc[test_index,"news_count_5"])))
    strict_singles=[n for n in singles if n!="logistic_news"]
    strict_global,_,_=choose_map(pd.Series(0,index=p.index),positions,p,strict_singles,valid)
    positions.loc[test_index,"strict_news_switch"]=positions.loc[test_index,strict_global]
    maps["strict_news"]=dict(global_method=strict_global,state_mapping={},reason="zero articles pass exact-version and upstream-selection guard")
    save_json("frozen_switch_map.json",maps)
    table("test_method_choices.csv",selections)
    daily=pd.DataFrame(index=test_index)
    metricrows=[]
    for name in positions:
        if positions.loc[test_index,name].isna().any():
            continue
        r,turn=net_returns(positions.loc[test_index,name],p.loc[test_index,"target"])
        daily[name]=r
        metricrows.append(dict(method=name,**metrics(r,positions.loc[test_index,name],turn)))
    metricframe=pd.DataFrame(metricrows)
    table("test_metrics_all_trials.csv",metricframe)
    presented=singles+switch_names+["news_global","price_global","joint_global","strict_news_switch"]
    table("test_metrics.csv",metricframe.loc[metricframe.method.isin(presented)])
    byyear=[]
    bystate=[]
    for name in presented:
        r=daily[name]
        for year,g in r.groupby(r.index.year):
            byyear.append(dict(method=name,year=year,**metrics(g)))
        for family,state in states.items():
            for label in sorted(state.loc[test_index].unique()):
                g=r.loc[state.loc[test_index].eq(label)]
                bystate.append(dict(method=name,family=family,state=label,sessions=len(g),annual_mean_pct=g.mean()*252*100,daily_risk_pct=g.std()*100))
    table("test_metrics_by_year.csv",byyear)
    table("test_metrics_by_regime.csv",bystate)
    forecasts_out=[]
    for name in forecasts:
        pred=forecasts.loc[test_index,name]
        target=p.loc[test_index,"target"]
        if "logistic" in name or name=="majority_probability":
            forecasts_out.append(dict(method=name,target="open-to-open direction",sessions=len(pred),directional_accuracy=float(pred.gt(.5).eq(target.gt(0)).mean()),balanced_accuracy=balanced_accuracy_score(target.gt(0),pred.gt(.5)),brier=brier_score_loss(target.gt(0),pred),mae=np.nan,rmse=np.nan))
        else:
            forecasts_out.append(dict(method=name,target="open-to-open return",sessions=len(pred),directional_accuracy=float(pred.ge(0).eq(target.gt(0)).mean()),balanced_accuracy=balanced_accuracy_score(target.gt(0),pred.ge(0)),brier=np.nan,mae=float((pred-target).abs().mean()),rmse=float(np.sqrt(((pred-target)**2).mean()))))
    table("test_forecast_scores.csv",forecasts_out)
    daily.to_parquet(OUT / "test_daily_returns.parquet")
    pd.concat([p.loc[test_index,["cutoff","order_time","fill_time","target_end","target"]],stateframe.loc[test_index],positions.loc[test_index,presented].add_prefix("position_")],axis=1).to_parquet(OUT / "test_decision_ledger.parquet")
    zero=[]
    for n in presented:
        r,turn=net_returns(positions.loc[test_index,n],p.loc[test_index,"target"],cost=0)
        zero.append(dict(method=n,**metrics(r,positions.loc[test_index,n],turn,cost=0)))
    table("test_zero_cost.csv",zero)
    regimediag=[]
    for family,state in states.items():
        for phase,mask in [("training",(p.index>=pd.Timestamp("2016-01-01"))&(p.index<=pd.Timestamp("2019-12-31"))),("validation",valid),("test",final)]:
            s=state.loc[mask]
            for label,n in s.value_counts().items():
                regimediag.append(dict(family=family,phase=phase,state=label,sessions=int(n),occupancy_pct=n/len(s)*100,same_next_session_pct=float(s.iloc[:-1].eq(s.shift(-1).iloc[:-1]).mean()*100),out_of_training_support_pct=float(distances[family].loc[mask].gt(thresholds[family]).mean()*100)))
    table("regime_diagnostics.csv",regimediag)
    coverage=[]
    for year in range(2006,2027):
        mask=p.index.year==year
        coverage.append(dict(year=year,sessions=int(mask.sum()),supported_news_sessions=int(f.loc[mask,"news_available"].sum()),any_channel_news_sessions=int(allf.loc[mask,"news_available"].sum()),strict_eligible_news_sessions=0))
    table("news_session_coverage.csv",coverage)
    confounding_diagnostics(kept,p,states,final)
    comparisons=[("news_switch",n) for n in singles if n!="news_switch"]
    comparisons.extend([("news_switch","news_global"),("price_switch","buy_hold"),("joint_switch","buy_hold"),("strict_news_switch","buy_hold")])
    inference(daily,comparisons)
    implementation_checks(p,f,kept,supported,states,positions,hashes,choices,schedule)
    registry=[]
    for name in daily:
        registry.append(dict(trial=name,family="switch" if "switch" in name else "single",search_adjustment="included in buy-hold SPA",final_test_used_for_selection=False))
    table("trial_registry.csv",registry)
    plot_results(daily,positions,p,states,f,final,presented)
    save_json("run_manifest.json",dict(run_at_utc=datetime.now(timezone.utc),seed=SEED,cost_per_unit_turnover=COST,inputs=inv,
              code_sha256=sha(Path(__file__)),dependencies={m:importlib.metadata.version(m) for m in ["pandas","numpy","scipy","scikit-learn","exchange-calendars","arch","pyarrow","matplotlib"]},python=sys.version,
              validation_start="2020-01-01",validation_end="2022-12-31",final_first_signal=str(test_index.min()),final_last_signal=str(test_index.max()),final_first_fill=str(p.loc[test_index,"fill_time"].min()),final_last_target_end=str(p.loc[test_index,"target_end"].max()),test_sessions=len(test_index),strict_news_eligible=0,strict_news_global=strict_global,
              limitations=["processed corpus selection and exact headline versions are not historically certified","final block previously studied in other project work; simulation is not prospective","all-news attention denominators unavailable","news and joint results conditional on historical headline availability","same-direction lexical proxy is not validated gold sentiment","prices not independently reverified in this run"]))
    print("FULL RUN COMPLETE",flush=True)


def confounding_diagnostics(kept,p,states,final):
    counts=kept.groupby(["decision_date","channel"]).size().unstack(fill_value=0).reindex(p.index,fill_value=0).rolling(5,min_periods=1).sum()
    dominant=counts.idxmax(axis=1).where(counts.sum(axis=1)>0,"no observed news")
    tables=[]
    for family,state in states.items():
        for phase,start,end in [("development","2016","2022"),("test","2023","2026")]:
            selected=state.loc[start:end].index
            selected=selected[p.loc[selected,"target"].notna()]
            ct=pd.crosstab(state.loc[selected],dominant.loc[selected])
            chi2=chi2_contingency(ct)[0]
            v=np.sqrt(chi2/(ct.to_numpy().sum()*max(1,min(ct.shape)-1)))
            tables.append(dict(family=family,phase=phase,cramers_v=float(v),sessions=int(ct.to_numpy().sum())))
            ct.to_csv(OUT / f"{family}_{phase}_source_crosstab.csv")
    table("regime_source_association.csv",tables)


def implementation_checks(p,f,kept,supported,states,positions,hashes,choices,schedule):
    checks=[]
    def check(name,ok,detail):
        checks.append(dict(check=name,passed=bool(ok),detail=detail))
        assert ok,name
    cut=pd.Timestamp("2024-01-01")
    changed=kept.copy()
    changed.loc[changed.decision_date>=cut,NEWS_FEATURES[:-1]]=1-changed.loc[changed.decision_date>=cut,NEWS_FEATURES[:-1]]
    f2=daily_features(changed,p,supported)
    check("future headline perturbation",f.loc[f.index<cut].equals(f2.loc[f2.index<cut]),"Changed every later headline factor; earlier daily vectors identical")
    p2=p.copy()
    m=p2.index>=cut
    p2.loc[m,"Close"]*=1.3
    p2.loc[m,"Open"]*=.8
    for n in [1,5,20]:
        p2[f"return_{n}"]=p2.Close.pct_change(n)
    p2["vol_20"]=p2.Close.pct_change().rolling(20).std()
    for n in [20,100]:
        p2[f"trend_{n}"]=p2.Close/p2.Close.rolling(n).mean()-1
    p2["target"]=p2.Open.shift(-2)/p2.Open.shift(-1)-1
    pos2,_,_,hash2,choice2=forecast_methods(p2,f2,write=False)
    compare=positions.columns.intersection(pos2.columns)
    check("future prices and news: positions",np.allclose(positions.loc[positions.index<cut,compare],pos2.loc[pos2.index<cut,compare],equal_nan=True),"Rebuilt complete annual models after altering 2024+ inputs")
    check("future perturbation: model hashes",hashes.equals(hash2),"All 2020/2021/2022/2023 fitted objects identical")
    check("future perturbation: method choices",choices.equals(choice2),"Inner-validation choices identical")
    for family,x in [("news",f[NEWS_FEATURES]),("price",p[PRICE_FEATURES]),("joint",pd.concat([f[NEWS_FEATURES],p[PRICE_FEATURES]],axis=1))]:
        x2={"news":f2[NEWS_FEATURES],"price":p2[PRICE_FEATURES],"joint":pd.concat([f2[NEWS_FEATURES],p2[PRICE_FEATURES]],axis=1)}[family]
        with (OUT/f"{family}_model.pkl").open("rb") as handle:
            scaler,model=pickle.load(handle)
        good=x.notna().all(axis=1)&(x.index<cut)
        check(f"future perturbation: {family} states",np.array_equal(model.predict(scaler.transform(x.loc[good])),model.predict(scaler.transform(x2.loc[good]))),"Frozen model and earlier states identical")
    check("early-close cutoff",schedule.loc["2026-11-27","close"].tz_convert("America/New_York").hour==13,"XNYS 2026-11-27 closes 13:00 New York")
    check("DST",schedule.loc["2024-03-08","open"].hour==14 and schedule.loc["2024-03-11","open"].hour==13,"09:30 local open remains correct across DST")
    check("holiday",pd.Timestamp("2024-12-25") not in schedule.index,"Christmas has no session")
    check("label purge",bool((pd.read_csv(OUT/"fold_boundaries.csv").max_training_target_end<=pd.read_csv(OUT/"fold_boundaries.csv").fit_cutoff).all()),"Every completed training interval ends by fit cutoff")
    freeze=p.loc[p.index<pd.Timestamp("2023-01-01"),"cutoff"].iloc[-1]
    map_valid=(p.index>=pd.Timestamp("2020-01-01"))&(p.index<pd.Timestamp("2023-01-01"))&p.target.notna()&(p.target_end<=freeze)
    mapping=json.loads((OUT/"frozen_switch_map.json").read_text())
    check("mapping validation purge",map_valid.sum()==754 and p.loc[map_valid,"target_end"].max()<=freeze,"Two unfinished year-end validation intervals excluded before mapping; 754 completed intervals remain")
    changed_targets=p.copy()
    changed_targets.loc[p.target_end>freeze,"target"]=.5
    unchanged=True
    candidate_singles=["buy_hold","cash","ma_fixed_1_10","ma_selected","ma_filtered_selected","ma_majority","ma_fraction","logistic_price","logistic_news","ar_selected","majority_direction","ewma_gate","ewma_target","garch_gate","garch_target"]
    for family,state in states.items():
        names=[n for n in candidate_singles if family!="price" or n!="logistic_news"]
        global_name,state_map,_=choose_map(state,positions,changed_targets,names,map_valid)
        expected={int(k):v for k,v in mapping[family]["state_mapping"].items()}
        unchanged &= global_name==mapping[family]["global_method"] and state_map==expected
    check("post-freeze targets cannot change method maps",unchanged,"Perturbed all labels unfinished at the 2022 freeze; global and state choices identical")
    ledger=pd.read_parquet(DERIVED/"news_availability_ledger.parquet")
    check("strict availability quarantine",not ledger.strict_eligible.any() and ledger.exact_version_observed_at.isna().all(),"No version evidence: all article rows quarantined from strict news trading")
    check("no-news fallback",states["news"].loc[~f.news_available].eq(-1).all(),"No observed news is state -1; no neutral imputation")
    calendar=json.loads((OUT/"calendar_check.json").read_text())
    check("missing exchange sessions",not calendar["missing_price_sessions"] and not calendar["unexpected_price_dates"],"Independent XNYS calendar matches all price dates")
    pairs=pd.read_csv(OUT/"near_duplicate_pairs.csv")
    check("dedup earliest retention",bool((pd.to_datetime(pairs.earlier_date)<=pd.to_datetime(pairs.later_date)).all()),"Every removed near duplicate has an earlier/equal publication date; numeric tokens match")
    finite=positions.to_numpy()[np.isfinite(positions.to_numpy())]
    check("position bounds",bool(((finite>=0)&(finite<=1)).all()),"All positions long or cash, without leverage")
    def next_cutoff(t):
        return schedule.index[schedule.close.searchsorted(pd.Timestamp(t)+pd.Timedelta(hours=1))]
    check("after-close update and holiday buffer",next_cutoff("2024-05-24 20:30:00Z")==pd.Timestamp("2024-05-28"),"Friday after-close version cannot enter before Tuesday after Memorial Day")
    check("early-close article buffer",next_cutoff("2024-07-03 17:30:00Z")==pd.Timestamp("2024-07-05"),"After the 13:00 close and July 4 holiday, next eligible close is July 5")
    check("one-day-later repost",next_cutoff("2024-05-29 12:00:00Z")>next_cutoff("2024-05-28 12:00:00Z"),"Later observed version never inherits an earlier availability cutoff")
    check("initial-loss drawdown",metrics(pd.Series([-.1,.05]))["max_drawdown_pct"]<=-9.999,"Wealth starts at one before first evaluated return")
    table("implementation_checks.csv",checks)


def plot_results(daily,positions,p,states,f,final,presented):
    show=["buy_hold","price_switch","joint_switch","ewma_target"]
    fig,ax=plt.subplots(figsize=(7,4.8),layout="constrained")
    palette={"buy_hold":"#2166ac","price_switch":"#9970ab","joint_switch":"#b8860b","ewma_target":"#555555"}
    labels={"buy_hold":"Buy-hold / news switch","price_switch":"Price-state switch","joint_switch":"Joint-state switch","ewma_target":"EWMA volatility target"}
    end_dates=pd.DatetimeIndex(p.loc[daily.index,"target_end"]).tz_convert("America/New_York").tz_localize(None).normalize()
    start_date=pd.Timestamp(p.loc[daily.index[0],"fill_time"]).tz_convert("America/New_York").tz_localize(None).normalize()
    for n in show:
        wealth=pd.Series(np.r_[1,np.cumprod(1+daily[n])],index=end_dates.insert(0,start_date))
        ax.plot(wealth.index,wealth,label=labels[n],color=palette[n],linewidth=2.5,linestyle="--" if n=="joint_switch" else "-")
    ax.set(title="Frozen test through November 17, 2026",ylabel="Wealth per $1 initial capital",xlabel="Valuation date",xlim=(start_date,end_dates[-1]))
    ax.legend(loc="upper left",fontsize=13,ncol=1)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xticks([start_date,pd.Timestamp("2024-01-01"),pd.Timestamp("2025-01-01"),pd.Timestamp("2026-01-01")],labels=["2023","2024","2025","2026"])
    finishfig(fig,"wealth")
    fig,ax=plt.subplots(figsize=(7,4.2),layout="constrained")
    s=states["news"].loc[final]
    occ=pd.crosstab(s.index.year,s,normalize="index")*100
    occ=occ.rename(columns={-1:"No-news fallback",0:"Lower Fed share",1:"Higher Fed share"})
    occ.plot.bar(stacked=True,ax=ax,color=["#67a9cf","#2166ac"],rot=0)
    ax.set(ylabel="% of year's test sessions",xlabel="Signal year (2026 through Nov 13)",ylim=(0,105))
    ax.set_title("News-state composition in the final test",pad=45)
    ax.legend(fontsize=13,ncol=2,loc="lower center",bbox_to_anchor=(.5,1.01),frameon=False)
    finishfig(fig,"states")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--inventory-only",action="store_true")
    ap.add_argument("--figures-only",action="store_true")
    args=ap.parse_args()
    for path in [OUT,DERIVED,FIG]:
        path.mkdir(parents=True,exist_ok=True)
    from matplotlib import font_manager
    font=Path("/System/Library/Fonts/SFNS.ttf")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
    family=font_manager.FontProperties(fname=str(font)).get_name() if font.is_file() else "DejaVu Sans"
    plt.rcParams.update({"font.family":family,"font.size":15,"axes.titlesize":17,"axes.labelsize":15,"legend.fontsize":13})
    d,inv=load_inventory()
    p,schedule=calendar_prices()
    d,kept=articles_daily(d,schedule)
    print(json.dumps(dict(inventory=inv,missing=[f for f in FILES if not (RAW/f).is_file()],strict_eligible=int(d.strict_eligible.sum()))),flush=True)
    if args.inventory_only:
        return
    missing=[f for f in FILES if not (RAW/f).is_file()]
    if missing:
        raise SystemExit("Full run requires: "+", ".join(missing))
    f,allf,kept,supported=eda(d,kept,p)
    if args.figures_only:
        ledger=pd.read_parquet(OUT/"test_decision_ledger.parquet")
        states={n:ledger[n].reindex(p.index) for n in ["news","price","joint"]}
        daily=pd.read_parquet(OUT/"test_daily_returns.parquet")
        final=(p.index>=pd.Timestamp("2023-01-01"))&p.target.notna()
        plot_results(daily,None,p,states,f,final,[])
        save_json("figure_manifest.json",dict(code_sha256=sha(Path(__file__)),figures={v.name:sha(v) for v in FIG.glob(f"{DATE}_news_*.png")}))
        print("FIGURES REFRESHED",flush=True)
        return
    run_experiment(p,f,allf,kept,supported,schedule,inv)


if __name__=="__main__":
    main()
