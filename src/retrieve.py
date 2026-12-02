"""Hybrid retrieval: BM25 (exact words) + TF-IDF cosine (soft overlap), fused by a weighted sum of max-normalised scores.
Optional dense embeddings are used automatically if `sentence-transformers` is installed (not required)."""
import math
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .text import terms


class Index:
    def __init__(self, chunks, k1=1.5, b=0.75, dense=False):
        self.chunks = chunks
        self.docs = [terms(c["title"] + " " + c["section"] + " " + c["text"]) for c in chunks]
        N = len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        self.idf = {t: math.log(1 + (N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.avg = sum(len(d) for d in self.docs) / N
        self.tf = [Counter(d) for d in self.docs]
        self.k1, self.b = k1, b
        self.vec = TfidfVectorizer(analyzer=terms, sublinear_tf=True)
        self.M = self.vec.fit_transform([c["title"] + " " + c["section"] + " " + c["text"] for c in chunks])
        self.emb = None
        if dense:
            try:
                from sentence_transformers import SentenceTransformer
                self.st = SentenceTransformer("all-MiniLM-L6-v2")
                self.emb = self.st.encode([c["text"] for c in chunks], normalize_embeddings=True)
            except Exception:
                self.emb = None

    def bm25(self, q):
        qt = terms(q)
        s = np.zeros(len(self.docs))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            L = len(d)
            for t in set(qt):
                if t in tf:
                    f = tf[t]
                    s[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
        return s

    def cosine(self, q):
        v = self.vec.transform([q])
        return (self.M @ v.T).toarray().ravel()

    def dense(self, q):
        return self.emb @ self.st.encode([q], normalize_embeddings=True)[0] if self.emb is not None else None

    def scores(self, q, mode="hybrid"):
        b, c = self.bm25(q), self.cosine(q)
        norm = lambda x: x / (x.max() + 1e-9)
        if mode == "bm25":
            return b
        if mode == "tfidf":
            return c
        h = 0.5 * norm(b) + 0.5 * norm(c)
        d = self.dense(q)
        return 0.7 * h + 0.3 * norm(np.clip(d, 0, None)) if d is not None else h

    def search(self, q, k=5, mode="hybrid"):
        s = self.scores(q, mode)
        order = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in order]

    def evidence(self, q, top_idx):
        """how much the best chunk really covers the question: share of question terms found + raw cosine"""
        qt = set(terms(q))
        if not qt:
            return 0.0
        cov = len(qt & set(self.docs[top_idx])) / len(qt)
        cos = float(self.cosine(q)[top_idx])
        return 0.5 * cov + 0.5 * min(1.0, 2 * cos)
