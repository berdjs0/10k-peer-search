"""Okapi BM25 over chunks, implemented by hand on a sparse matrix.

score(q, d) = sum_{t in q} idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))          (Lucene variant, always > 0)
k1 = 1.2, b = 0.75; query terms are de-duplicated (binary query tf).
Tokenisation: lowercase alphanumeric tokens starting with a letter, English stop-words removed.
The per-posting weights are precomputed, so a query is a sum of a few sparse columns.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp

TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b"


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75, min_df: int = 2):
        self.k1, self.b, self.min_df = k1, b, min_df
        self.W = None
        self.vec = None

    def fit(self, texts: list[str]) -> BM25Index:
        from sklearn.feature_extraction.text import CountVectorizer

        self.vec = CountVectorizer(lowercase=True, token_pattern=TOKEN_PATTERN, stop_words="english",
                                   min_df=self.min_df, dtype=np.float32)
        tf = self.vec.fit_transform(texts).tocsr()
        self.vec.stop_words_ = None
        n = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = float(dl.mean())
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(tf.indptr))
        norm = (self.k1 * (1 - self.b + self.b * dl / avgdl)).astype(np.float32)
        tf.data = self.idf[tf.indices] * tf.data * (self.k1 + 1) / (tf.data + norm[rows])
        del rows
        self.W = tf.tocsc()
        self.stats = {"n_docs": int(n), "vocab": int(tf.shape[1]), "avgdl": avgdl, "nnz": int(tf.nnz)}
        return self

    def term_ids(self, query: str) -> list[int]:
        voc = self.vec.vocabulary_
        return sorted({voc[t] for t in self.vec.build_analyzer()(query) if t in voc})

    def score(self, query: str) -> np.ndarray:
        ids = self.term_ids(query)
        if not ids:
            return np.zeros(self.W.shape[0], dtype=np.float32)
        return np.asarray(self.W[:, ids].sum(axis=1)).ravel()

    def save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        sp.save_npz(d / "bm25_W.npz", self.W)
        joblib.dump({"vec": self.vec, "k1": self.k1, "b": self.b, "min_df": self.min_df,
                     "idf": self.idf, "stats": self.stats}, d / "bm25_meta.joblib")

    @classmethod
    def load(cls, d: Path) -> BM25Index:
        m = joblib.load(d / "bm25_meta.joblib")
        obj = cls(m["k1"], m["b"], m["min_df"])
        obj.vec, obj.idf, obj.stats = m["vec"], m["idf"], m["stats"]
        obj.W = sp.load_npz(d / "bm25_W.npz").tocsc()
        return obj

    @staticmethod
    def exists(d: Path) -> bool:
        return (d / "bm25_W.npz").exists() and (d / "bm25_meta.joblib").exists()
