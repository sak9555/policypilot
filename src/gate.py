"""Learned refusal gate. Version 1 refused when ONE hand-made 'evidence' number was below a threshold. This version combines six simple signals with a tiny
logistic regression (weights are stored in plain JSON, models/gate.json, so you can read them) and is trained on the development questions only."""
import json
import numpy as np
from .text import terms, sentences

FEATURES = ["coverage", "cosine", "bm25_norm", "margin", "best_sentence_cov", "evidence_v1", "missing_idf_share"]
FEATURES_V3 = FEATURES + ["bigram_cov", "lsa_cos"]   # v3 adds: adjacent word pairs of the question found in the passage, and semantic (LSA) similarity


def features(q, ix, names=None):
    """names: which signals to return (default: the 7 v2 signals, so old gate files keep working)."""
    names = names or FEATURES
    allf = _all_features(q, ix)
    return [allf[n] for n in names]


def _pairs(seq):
    return set(zip(seq, seq[1:]))


def _all_features(q, ix):
    qt = set(terms(q))
    hits = ix.search(q, k=2)
    top = hits[0][0]
    if not qt:
        return {n: (1.0 if n == "missing_idf_share" else 0.0) for n in FEATURES_V3}
    cov = len(qt & set(ix.docs[top])) / len(qt)
    cos = float(ix.cosine(q)[top])
    bound = sum(ix.idf.get(t, 0.0) for t in qt) * (ix.k1 + 1) + 1e-9
    bm = float(ix.bm25(q)[top]) / bound
    margin = (hits[0][1] - hits[1][1]) / (hits[0][1] + 1e-9) if len(hits) > 1 else 1.0
    bsc = max((len(qt & set(terms(s))) / len(qt) for s in sentences(ix.chunks[top]["text"])), default=0.0)
    # share of the question's "information weight" that the best passage does not contain; words the corpus has never seen get the highest weight
    mx = max(ix.idf.values())
    wts = {t: ix.idf.get(t, mx) for t in qt}
    miss = sum(w for t, w in wts.items() if t not in set(ix.docs[top])) / (sum(wts.values()) + 1e-9)
    qseq = terms(q)
    qp = _pairs(qseq)
    bigram = len(qp & _pairs(ix.docs[top])) / len(qp) if qp else cov   # one-word questions fall back to plain coverage
    lsa_cos = float(ix.lsa(q)[top])
    return {"coverage": cov, "cosine": cos, "bm25_norm": bm, "margin": margin, "best_sentence_cov": bsc,
            "evidence_v1": ix.evidence(q, top), "missing_idf_share": miss, "bigram_cov": bigram, "lsa_cos": lsa_cos}


def fit(X, y, C=2.0, steps=4000, lr=0.2, names=None):
    """standardise + L2-regularised logistic regression by gradient descent (no external dependency beyond numpy)."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1]); b = 0.0
    wt = np.where(y == 1, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))  # balance the two classes
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = (p - y) * wt
        w -= lr * (Z.T @ g / len(y) + w / (C * len(y)))
        b -= lr * g.mean()
    return {"features": list(names or FEATURES), "mean": mu.tolist(), "scale": sd.tolist(), "coef": w.tolist(), "intercept": float(b)}


def prob(model, x):
    z = (np.asarray(x, float) - np.asarray(model["mean"])) / np.asarray(model["scale"])
    return float(1 / (1 + np.exp(-(z @ np.asarray(model["coef"]) + model["intercept"]))))


def load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None
