"""Weekly FinBERT headline embeddings and the contrastive news head.

The head is PCA (16 components) plus an L2 logistic regression on the weekly mean headline embedding of gold articles.
Trained on "lead weeks before a top" vs "other near-high weeks", it scores how much a week's news reads like the run-up
to a top: record highs, safe-haven rushes. It is always fit inside a training fold (or on past years only).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from gold.paths import PROCESSED

FINBERT = PROCESSED / "finbert"


def load_gold_articles() -> pd.DataFrame:
    """Gold articles 2016-2026: All the News (to 2020-04-01) + scraped set (from 2020-04-02)."""
    cols = ["article_id", "trade_date", "publication", "title", "gold_broad"]
    atn = pd.read_parquet(PROCESSED / "atn_articles.parquet", columns=cols)
    new = pd.read_parquet(PROCESSED / "news_2020_2026_articles.parquet", columns=cols)
    A = pd.concat([atn, new], ignore_index=True); A["td"] = pd.to_datetime(A.trade_date)
    A = A[~(A.article_id.isin(atn.article_id) & (A.td >= "2020-04-02"))]
    return A[A.gold_broad].copy()


def _headline_embeddings() -> tuple[np.ndarray, np.ndarray]:
    """FinBERT headline embeddings (float32) and their article ids, same row order."""
    E = np.load(FINBERT / "headlines_emb.npy").astype(np.float32)
    ids = pd.read_parquet(FINBERT / "headlines_scores.parquet", columns=["id"]).id.values
    return E, ids


def weekly_headline_embeddings(min_articles: int = 3) -> pd.DataFrame:
    """Mean FinBERT headline embedding per Friday week, for weeks with at least `min_articles` gold articles."""
    E, ids = _headline_embeddings()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    A = load_gold_articles(); A = A[A.article_id.isin(pos.index)].copy(); A["row"] = pos.loc[A.article_id].values
    A["wk"] = A.td.dt.to_period("W-FRI").dt.end_time.dt.normalize()
    g = A.groupby("wk"); n = g.size()
    M = np.vstack([E[r].mean(0) for _, r in g.row])
    return pd.DataFrame(M, index=n.index, columns=[f"e{i}" for i in range(M.shape[1])])[n >= min_articles]


def fit_head(X: pd.DataFrame, y, n_pc: int = 16, C: float = 0.1):
    """Returns (scorer, parts). scorer(X_new) gives the head's log odds for new weeks."""
    sc = StandardScaler().fit(X); pca = PCA(n_pc, random_state=0).fit(sc.transform(X))
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(pca.transform(sc.transform(X)), y)
    return (lambda Xn: lr.decision_function(pca.transform(sc.transform(Xn)))), (sc, pca, lr)


def head_direction(parts) -> np.ndarray:
    """The head's direction in embedding space, to rank individual headlines by how 'pre-top' they read."""
    sc, pca, lr = parts
    return (lr.coef_[0] @ pca.components_) / sc.scale_
