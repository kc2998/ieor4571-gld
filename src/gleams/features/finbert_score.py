"""FinBERT sentiment and embeddings for the news and for the labeled gold headlines.

For every text it saves the probabilities of positive, negative and neutral, a score
sent = P(positive) - P(negative), and an embedding (the mean of FinBERT's last layer, 768 numbers).

  labels     the hand labeled gold headlines (Sinha and Khandait), to check FinBERT on gold news
  headlines  every story in gleams.features.news.load_articles() (wire tags such as PRECIOUS- removed)
  headlines_hist  the 2006 to 2015 stories of news_2006_2015_articles.parquet, same treatment
  bodies     every story with a usable body (first 512 tokens of article_clean)

Outputs in data/processed/finbert/: <kind>_scores.parquet (one row per text) and
<kind>_emb.npy (float16, same row order). Work is saved in chunks of 2,000 texts, so the run
can be stopped (Ctrl-C) and restarted; finished chunks are skipped.

Run from the repo root (first: uv sync --group news --group nlp):
    caffeinate -i uv run python src/gleams/features/finbert_score.py
On a recent Mac (Apple GPU) expect about 15 to 40 minutes, mostly for the bodies.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from gleams.features.news import HIST_FILE, load_articles
from gleams.paths import PROCESSED, RAW_NEWS

MODEL = os.environ.get("FINBERT_MODEL", "ProsusAI/finbert")
OUT = PROCESSED / "finbert"
LABEL_REPO = "SaguaroCapital/sentiment-analysis-in-commodity-market-gold"
LABEL_DIR = RAW_NEWS / "gold_headline_labels"
CHUNK = 2000
TAG_RE = r"^((?:UPDATE \d+|REFILE|CORRECTED|RPT)-)*(?:[A-Z][A-Z .&]+-)?"   # wire tags: PRECIOUS-, UPDATE 2-


def load_model():
    """FinBERT on the fastest device here. Returns encode(texts, max_len, batch) -> (probs, emb) and the label names."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(dev).eval()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    print(f"model {MODEL} on {dev}; labels {labels}", flush=True)

    def encode(texts: list[str], max_len: int, batch: int):
        probs, embs = [], []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=max_len,
                          return_tensors="pt").to(dev)
                out = model(**enc, output_hidden_states=True)
                probs.append(torch.softmax(out.logits, dim=-1).float().cpu().numpy())
                h = out.hidden_states[-1]
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                embs.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())   # mean over real tokens
        return np.vstack(probs), np.vstack(embs)

    return encode, labels


def run_kind(kind: str, ids: pd.Series, texts: pd.Series, encode, labels, max_len: int, batch: int) -> None:
    """Score one kind of text in chunks (resumable), then merge into <kind>_scores.parquet and <kind>_emb.npy."""
    chunk_dir = OUT / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    order = np.argsort(ids.to_numpy())                    # fixed order, so chunks mean the same on a rerun
    ids, texts = ids.iloc[order].reset_index(drop=True), texts.iloc[order].reset_index(drop=True)
    n_chunks = (len(ids) + CHUNK - 1) // CHUNK
    t0, done_now = time.time(), 0
    for c in range(n_chunks):
        path = chunk_dir / f"{kind}_{c:04d}.npz"
        if path.exists():
            continue
        cid, ctext = ids[c * CHUNK:(c + 1) * CHUNK], texts[c * CHUNK:(c + 1) * CHUNK]
        by_len = np.argsort(ctext.str.len().to_numpy())    # similar lengths together: less padding, faster
        probs, emb = encode(ctext.iloc[by_len].tolist(), max_len, batch)
        back = np.argsort(by_len)
        np.savez(path, ids=cid.to_numpy(dtype=str), probs=probs[back], emb=emb[back].astype(np.float16))
        done_now += len(cid)
        left = (len(ids) - (c + 1) * CHUNK) / max(done_now, 1) * (time.time() - t0) / 60
        print(f"  {kind}: chunk {c + 1}/{n_chunks}  ({done_now:,} texts this run, ~{max(left, 0):.0f} min left)", flush=True)

    parts = [np.load(chunk_dir / f"{kind}_{c:04d}.npz") for c in range(n_chunks)]
    got = np.concatenate([p["ids"] for p in parts])
    if not np.array_equal(got, ids.to_numpy(dtype=str)):
        raise SystemExit(f"{kind}: saved chunks do not match the current input (the data changed). "
                         f"Delete {chunk_dir}/{kind}_*.npz and rerun.")
    probs = np.vstack([p["probs"] for p in parts])
    scores = pd.DataFrame(probs, columns=[f"p_{lab}" for lab in labels])
    scores.insert(0, "id", got)
    scores["sent"] = scores["p_positive"] - scores["p_negative"]
    scores["label"] = np.array(labels)[probs.argmax(1)]
    scores.to_parquet(OUT / f"{kind}_scores.parquet", index=False)
    np.save(OUT / f"{kind}_emb.npy", np.vstack([p["emb"] for p in parts]))
    print(f"{kind}: saved {len(scores):,} rows -> {kind}_scores.parquet, {kind}_emb.npy", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    encode, labels = load_model()

    # 1. Labeled gold headlines (downloaded once; same files as archive/gold_news_sentiment_plan.qmd)
    if not any(LABEL_DIR.rglob("*.parquet")):
        from huggingface_hub import snapshot_download
        snapshot_download(LABEL_REPO, repo_type="dataset", local_dir=LABEL_DIR)
    lab = pd.concat([pd.read_parquet(f).assign(split=f.name.split("-")[0])
                     for f in sorted(LABEL_DIR.rglob("*.parquet"))], ignore_index=True)
    lab_ids = lab["split"] + "_" + lab.groupby("split").cumcount().astype(str).str.zfill(5)
    run_kind("labels", lab_ids, lab["News"].astype(str), encode, labels, max_len=64, batch=64)

    # 2. Headlines of every story; 3. bodies where usable
    arts = load_articles(columns=["article_id", "title", "article_clean", "body_usable", "trade_date"])
    assert arts["article_id"].is_unique, "article_id must be unique across both periods"
    head = arts["title"].fillna("").str.replace(TAG_RE, "", regex=True).str.strip()
    keep = head.str.len() > 0
    run_kind("headlines", arts.loc[keep, "article_id"], head[keep], encode, labels, max_len=64, batch=64)
    if HIST_FILE.exists():   # 2006 to 2015 headlines (collect_news_history.py), kept apart so the 2016+ chunks stay valid
        h = pd.read_parquet(HIST_FILE, columns=["article_id", "title"])
        ht = h["title"].fillna("").str.replace(TAG_RE, "", regex=True).str.strip()
        run_kind("headlines_hist", h.loc[ht.str.len() > 0, "article_id"], ht[ht.str.len() > 0], encode, labels, max_len=64, batch=64)
    body = arts[arts["body_usable"].fillna(False).astype(bool)]
    run_kind("bodies", body["article_id"], body["article_clean"].str[:3000], encode, labels, max_len=512, batch=16)
    print("done", flush=True)


if __name__ == "__main__":
    main()
