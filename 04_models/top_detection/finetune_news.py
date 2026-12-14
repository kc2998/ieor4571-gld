"""Fine-tune FinBERT to tell news in the 2 weeks before a GLD top from news in other near-high weeks.

Why: the frozen FinBERT embedding mostly encodes sentiment. Fine-tuning lets the encoder learn what is specific to the
run-up to a top. Every fold fine-tunes a fresh copy on its training weeks only (same grouped, purged 5-fold CV over
rally episodes as run_top_detection.py), so the held-out weeks never touch the weights that score them.

Per fold: each article inherits its week's label (lead week = 1, other candidate week = 0); weights make every week
count once and the two classes count equally. The top `--unfreeze` encoder layers and a linear head on the mean-pooled
last layer are trained; a week's score is the mean logit of its articles.

Compared on the same folds: price lead model, frozen news head, fine-tuned news, and price + news rank averages.
Outputs: results/top_detection/finetune/{tag}_weekly_scores.parquet and {tag}_comparison.csv

Usage (repo root; keep the Mac awake):
    caffeinate -i uv run python 04_models/top_detection/finetune_news.py                     # headlines, 3 deals
    caffeinate -i uv run python 04_models/top_detection/finetune_news.py --quick             # 1 deal, 1 epoch, smoke test
    caffeinate -i uv run python 04_models/top_detection/finetune_news.py --text body --seeds 0   # headline + body start
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from gold.features.news import load_articles
from gold.paths import RESULTS
from gold.topmodel.cv import cv_predict, evaluate_tops, mean_prauc
from gold.topmodel.data import episodes, load_gld_daily, weekly_bars
from gold.topmodel.features import price_features
from gold.topmodel.labels import candidate_weeks, lead_label, tops_table
from gold.topmodel.news import fit_head, weekly_headline_embeddings
from gold.topmodel.selection import nested_bayes

MODEL = os.environ.get("FINBERT_MODEL", "ProsusAI/finbert")
TAG_RE = r"^((?:UPDATE \d+|REFILE|CORRECTED|RPT)-)*(?:[A-Z][A-Z .&]+-)?"
OUT = RESULTS / "top_detection" / "finetune"


def build_articles(weeks: pd.DatetimeIndex, text: str) -> pd.DataFrame:
    cols = ["article_id", "title", "trade_date", "gold_broad"] + (["article_clean"] if text == "body" else [])
    a = load_articles(columns=cols)
    a = a[a.gold_broad.fillna(False).astype(bool)].copy()
    a["wk"] = pd.to_datetime(a.trade_date).dt.to_period("W-FRI").dt.end_time.dt.normalize()
    a = a[a.wk.isin(weeks)]
    head = a.title.fillna("").str.replace(TAG_RE, "", regex=True).str.strip()
    a["text"] = head if text == "headline" else head + ". " + a.article_clean.fillna("").str[:1500]
    return a[a.text.str.len() > 0].reset_index(drop=True)


def make_finetuner(arts, args, dev, log):
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(MODEL)
    max_len = 64 if args.text == "headline" else 256

    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = AutoModel.from_pretrained(MODEL, attn_implementation="eager")  # MPS sdpa has no dropout in training
            for p in self.enc.parameters(): p.requires_grad = False
            for layer in self.enc.encoder.layer[-args.unfreeze:]:
                for p in layer.parameters(): p.requires_grad = True
            self.drop = nn.Dropout(0.1); self.head = nn.Linear(self.enc.config.hidden_size, 1)

        def forward(self, ids, mask):
            h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).to(h.dtype)
            return self.head(self.drop((h * m).sum(1) / m.sum(1))).squeeze(-1)

    def encode(texts):
        e = tok(list(texts), padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
        return e["input_ids"], e["attention_mask"]

    def fit_predict(Xtr, ytr, Xte):
        t0 = time.time(); torch.manual_seed(len(log)); np.random.seed(len(log))
        tr = arts[arts.wk.isin(ytr.index)]; lab = ytr.loc[tr.wk].values.astype(np.float32)
        w = 1.0 / tr.groupby("wk").wk.transform("size").values
        w = w * np.where(lab == 1, w[lab == 0].sum() / max(w[lab == 1].sum(), 1e-9), 1.0); w = w / w.mean()
        ids, mask = encode(tr.text)
        model = Scorer().to(dev)
        params = [{"params": [p for p in model.enc.parameters() if p.requires_grad], "lr": args.lr},
                  {"params": model.head.parameters(), "lr": 1e-3}]
        opt = torch.optim.AdamW(params, weight_decay=0.01)
        steps = args.epochs * int(np.ceil(len(tr) / args.batch))
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        yt, wt = torch.tensor(lab), torch.tensor(w, dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(reduction="none"); model.train()
        for ep_ in range(args.epochs):
            perm = torch.randperm(len(tr))
            for i in range(0, len(tr), args.batch):
                b = perm[i:i + args.batch]
                logit = model(ids[b].to(dev), mask[b].to(dev))
                loss = (loss_fn(logit, yt[b].to(dev)) * wt[b].to(dev)).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval(); te = arts[arts.wk.isin(Xte.index)]; tids, tmask = encode(te.text); out = []
        with torch.no_grad():
            for i in range(0, len(te), 128):
                out.append(model(tids[i:i + 128].to(dev), tmask[i:i + 128].to(dev)).float().cpu().numpy())
        s = pd.Series(np.concatenate(out), index=te.wk.values).groupby(level=0).mean()
        log.append(time.time() - t0)
        print(f"    fold {len(log)}: trained on {len(tr):,} articles, scored {len(te):,} in {log[-1] / 60:.1f} min", flush=True)
        return s.reindex(Xte.index).fillna(s.median()).values

    return fit_predict


def main(args) -> None:
    import torch
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True); tag = f"{args.text}_u{args.unfreeze}_e{args.epochs}"
    d = load_gld_daily(); close = d.Close; W = weekly_bars(d); F = price_features(W); F = F.loc[F.dropna().index[0]:]
    ep = episodes(F.index, close); T = tops_table(close, F); cand = candidate_weeks(W, F.index)
    E = weekly_headline_embeddings(); X = F.join(E, how="inner"); X = X[X.notna().all(axis=1)]
    weeks = X.index; y = lead_label(weeks, [w for w in T.week if w in weeks]).where(cand.loc[weeks])
    tws = [w for w in T.week if w in weeks]; epx = ep.loc[weeks]; ecols = list(E.columns); pcols = list(F.columns)
    arts = build_articles(weeks, args.text)
    print(f"device {dev} | model {MODEL} | weeks {len(weeks)} | lead weeks {int(y.sum())} | articles {len(arts):,} | text {args.text}", flush=True)

    seeds = [0] if args.quick else args.seeds
    if args.quick: args.epochs = 1
    print("price model and frozen news head ...", flush=True)
    Pp, ya = cv_predict(X, y, epx, nested_bayes(epx, cols=pcols), seeds=seeds)
    Pf, _ = cv_predict(X, y, epx, lambda a, b, c: fit_head(a[ecols], b)[0](c[ecols]), seeds=seeds)
    log = []; ft = make_finetuner(arts, args, dev, log)
    print(f"fine-tuning: {len(seeds)} deal(s) x 5 folds, {args.epochs} epoch(s), top {args.unfreeze} layers ...", flush=True)
    Pt, _ = cv_predict(X, y, epx, ft, seeds=seeds)
    Pt.to_parquet(OUT / f"{tag}_weekly_scores.parquet")
    rk = lambda P: P.rank(pct=True)
    rows = {"price lead model": Pp, "news: frozen FinBERT head": Pf, "news: fine-tuned FinBERT": Pt,
            "price + frozen news (rank avg)": 0.5 * rk(Pp) + 0.5 * rk(Pf),
            "price + fine-tuned news (rank avg)": 0.5 * rk(Pp) + 0.5 * rk(Pt),
            "price + frozen + fine-tuned (rank avg)": (rk(Pp) + rk(Pf) + rk(Pt)) / 3}
    R = pd.DataFrame([{"model": k, **evaluate_tops(P, ya, tws, W.c)} for k, P in rows.items()]).set_index("model")
    R.to_csv(OUT / f"{tag}_comparison.csv")
    pd.set_option("display.width", 220); print("\n", R.to_string())
    print(f"\nPR-AUC per deal, fine-tuned news: {[round(mean_prauc(Pt[[s]], ya), 3) for s in Pt]}")
    print(f"total fine-tune time {sum(log) / 60:.1f} min; saved to {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", choices=["headline", "body"], default="headline")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--unfreeze", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args())
