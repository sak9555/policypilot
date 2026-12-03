"""Hybrid retrieval: BM25 (exact words) + TF-IDF cosine (soft overlap), fused by a weighted sum of max-normalised scores.
Optional dense embeddings are used automatically if `sentence-transformers` is installed (not required)."""
import math
from collections import Counter
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from .text import terms


class Index:
    def __init__(self, chunks, k1=1.5, b=0.75, dense=False, prf=0.0):
        self.chunks = chunks
        self.docs = [terms(c["title"] + " " + c["section"] + " " + c["text"]) for c in chunks]
        N = len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        self.idf = {t: math.log(1 + (N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.avg = sum(len(d) for d in self.docs) / N
        self.tf = [Counter(d) for d in self.docs]
        self.k1, self.b = k1, b
        self.prf = prf  # Rocchio pseudo-relevance feedback weight for the TF-IDF part of SEARCH (0 = off). Never used for the refusal evidence.
        self.vec = TfidfVectorizer(analyzer=terms, sublinear_tf=True)
        self.M = self.vec.fit_transform([c["title"] + " " + c["section"] + " " + c["text"] for c in chunks])
        # LSA ("latent semantic analysis"): words that appear in the same passages end up close together, so a question can match a passage
        # that uses a different word for the same idea. Offline, no model download; a light stand-in for neural embeddings.
        k = max(2, min(24, self.M.shape[0] - 1, self.M.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0).fit(self.M)
        Z = self.svd.transform(self.M)
        self.Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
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

    def cosine(self, q, expand=False):
        v = self.vec.transform([q])
        s = (self.M @ v.T).toarray().ravel()
        if expand and self.prf > 0 and s.max() > 0:
            top = np.argsort(-s)[:3]
            centroid = np.asarray(self.M[top].mean(axis=0))
            s = (self.M @ (v.toarray() + self.prf * centroid).T).ravel()
        return s

    def lsa(self, q):
        z = self.svd.transform(self.vec.transform([q]))[0]
        return self.Z @ (z / (np.linalg.norm(z) + 1e-9))

    def dense(self, q):
        return self.emb @ self.st.encode([q], normalize_embeddings=True)[0] if self.emb is not None else None

    def scores(self, q, mode="hybrid"):
        b, c = self.bm25(q), self.cosine(q, expand=(mode == "hybrid"))
        norm = lambda x: x / (x.max() + 1e-9)
        if mode == "bm25":
            return b
        if mode == "tfidf":
            return c
        if mode == "lsa":
            return np.clip(self.lsa(q), 0, None)
        if mode == "hybrid3":
            return 0.4 * norm(b) + 0.4 * norm(c) + 0.2 * norm(np.clip(self.lsa(q), 0, None))
        h = 0.5 * norm(b) + 0.5 * norm(c)
        d = self.dense(q)
        return 0.7 * h + 0.3 * norm(np.clip(d, 0, None)) if d is not None else h

    def search(self, q, k=5, mode="hybrid", context=None, ctx_weight=0.5):
        s = self.scores(q, mode)
        if context:  # follow-up question: blend in how well each passage matches the previous question (weaker weight)
            n = lambda x: x / (x.max() + 1e-9)
            s = n(s) + ctx_weight * n(self.scores(context, mode))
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


def add_documents(index, new_chunks):
    """Add chunks (for example from an uploaded file) and rebuild the index. Returns a new Index; chunk ids must be unique."""
    have = {c["id"] for c in index.chunks}
    fresh = [c for c in new_chunks if c["id"] not in have]
    return Index(index.chunks + fresh, k1=index.k1, b=index.b, prf=index.prf), len(fresh)
