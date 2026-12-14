"""PeerSearchEngine: chunk index + firm aggregation, used both by evaluation and by the API."""

from __future__ import annotations

import numpy as np
import pandas as pd

from peersearch.data.chunking import chunk_text
from peersearch.embed.encoders import l2norm
from peersearch.search.aggregate import aggregate, centroid_rank


def firm_bounds(chunk_firm: np.ndarray, n_firms: int):
    order = np.argsort(chunk_firm, kind="stable")
    bounds = np.searchsorted(chunk_firm[order], np.arange(n_firms + 1))
    return order, bounds


def firm_query_rows(order, bounds, chunk_year, fidx: int, m: int, year: int | None = None) -> np.ndarray:
    """Query = up to m evenly spaced chunks of the firm's filing in `year` (default: latest)."""
    rows = order[bounds[fidx] : bounds[fidx + 1]]
    yrs = chunk_year[rows]
    y = year if year is not None and (yrs == year).any() else yrs.max()
    rows = np.sort(rows[yrs == y])
    if len(rows) > m:
        rows = rows[np.linspace(0, len(rows) - 1, m).round().astype(int)]
    return rows


class PeerSearchEngine:
    def __init__(
        self,
        emb: np.ndarray,
        chunk_firm: np.ndarray,
        chunk_year: np.ndarray,
        firms: pd.DataFrame,
        index=None,
        encoder=None,
        texts=None,
        kc: int = 100,
        max_query_chunks: int = 16,
        alpha: float = 0.5,
        chunk_words: int = 160,
        chunk_overlap: int = 32,
    ):
        self.emb, self.chunk_firm, self.chunk_year = emb, chunk_firm, chunk_year
        self.firms = firms.reset_index(drop=True)
        self.index, self.encoder, self.texts = index, encoder, texts
        self.kc, self.m, self.alpha = kc, max_query_chunks, alpha
        self.chunk_words, self.chunk_overlap = chunk_words, chunk_overlap
        F = len(self.firms)
        self.order, self.bounds = firm_bounds(chunk_firm, F)
        self.firm_n_chunks = np.diff(self.bounds)
        self.cik2fidx = {int(c): i for i, c in enumerate(self.firms["cik"].values)}
        self.centroids = np.zeros((F, emb.shape[1]), dtype=np.float32)
        for f in range(F):
            rows = self.order[self.bounds[f] : self.bounds[f + 1]]
            if len(rows):
                self.centroids[f] = emb[rows].mean(0)
        self.centroids = l2norm(self.centroids)

    # ---------- query construction ----------
    def query_rows(self, fidx: int, year: int | None = None) -> np.ndarray:
        return firm_query_rows(self.order, self.bounds, self.chunk_year, fidx, self.m, year)

    def _backfill(self, ids, sc, Q, exclude, k):
        """If chunk hits cover < k firms (niche query), complete the list by centroid similarity."""
        if len(ids) >= k:
            return ids, sc
        cid, csc = centroid_rank(l2norm(Q.mean(0, keepdims=True))[0], self.centroids, exclude, k + len(ids))
        keep = ~np.isin(cid, ids)
        floor = (sc.min() if len(sc) else 0.0) - 1.0  # backfilled firms always rank below matched ones
        ids = np.concatenate([ids, cid[keep]])[:k]
        sc = np.concatenate([sc, (floor + csc[keep] / 10).astype(np.float32)])[:k]
        return ids, sc

    # ---------- batch ranking (evaluation) ----------
    def rank_firms(self, fidxs, methods, k: int, index=None, query_vectors: dict | None = None,
                   years: dict | None = None, precomputed=None):
        index = index or self.index
        qs = []
        for f in fidxs:
            if query_vectors is not None:
                qs.append(query_vectors[f])
            else:
                qs.append(self.emb[self.query_rows(f, (years or {}).get(f))])
        lens = np.array([len(q) for q in qs])
        offs = np.concatenate([[0], np.cumsum(lens)])
        Q = np.ascontiguousarray(np.vstack(qs), dtype=np.float32)
        need_index = any(m != "centroid" for m in methods)
        if precomputed is not None:
            D, I = precomputed
        elif need_index:
            D, I = index.search(Q, self.kc)
        out = {m: [] for m in methods}
        for j, f in enumerate(fidxs):
            sl = slice(offs[j], offs[j + 1])
            for m in methods:
                if m == "centroid":
                    qv = l2norm(Q[sl].mean(0, keepdims=True))[0]
                    out[m].append(centroid_rank(qv, self.centroids, f, k))
                else:
                    ids, sc = aggregate(D[sl], I[sl], self.chunk_firm, m, f, k, self.firm_n_chunks, self.alpha)
                    out[m].append(self._backfill(ids, sc, Q[sl], f, k))
        return out, Q

    # ---------- online API ----------
    def _firm_rows(self, ids, scores, D=None, I=None, exclude=None):
        res = []
        for f, s in zip(ids, scores):
            row = self.firms.iloc[int(f)]
            item = {
                "cik": int(row["cik"]),
                "name": row.get("name"),
                "sic": None if pd.isna(row.get("sic")) else int(row["sic"]),
                "sic_description": row.get("sic_description"),
                "tickers": row.get("tickers") or "",
                "score": round(float(s), 4),
            }
            if D is not None and self.texts is not None:
                mask = self.chunk_firm[np.maximum(I, 0)] == f
                mask &= I >= 0
                if mask.any():
                    r, c = np.unravel_index(np.argmax(np.where(mask, D, -np.inf)), D.shape)
                    item["evidence"] = {"chunk_id": int(I[r, c]), "similarity": round(float(D[r, c]), 4),
                                        "text": self.texts[int(I[r, c])][:600]}
            res.append(item)
        return res

    def search_firm(self, cik: int, k: int = 10, method: str = "chamfer"):
        f = self.cik2fidx.get(int(cik))
        if f is None:
            raise KeyError(cik)
        Q = self.emb[self.query_rows(f)]
        if method == "centroid":
            ids, sc = centroid_rank(l2norm(Q.mean(0, keepdims=True))[0], self.centroids, f, k)
            return self._firm_rows(ids, sc)
        D, I = self.index.search(np.ascontiguousarray(Q), self.kc)
        ids, sc = aggregate(D, I, self.chunk_firm, method, f, k, self.firm_n_chunks, self.alpha)
        ids, sc = self._backfill(ids, sc, Q, f, k)
        return self._firm_rows(ids, sc, D, I)

    def search_text(self, text: str, k: int = 10, method: str = "chamfer"):
        if self.encoder is None:
            raise RuntimeError("no encoder loaded for free-text queries")
        parts = chunk_text(" ".join(text.split()), self.chunk_words, self.chunk_overlap, 1, self.m) or [text]
        Q = self.encoder.encode(parts, show_progress=False)
        if method == "centroid":
            ids, sc = centroid_rank(l2norm(Q.mean(0, keepdims=True))[0], self.centroids, None, k)
            return self._firm_rows(ids, sc)
        D, I = self.index.search(np.ascontiguousarray(Q, dtype=np.float32), self.kc)
        ids, sc = aggregate(D, I, self.chunk_firm, method, None, k, self.firm_n_chunks, self.alpha)
        ids, sc = self._backfill(ids, sc, Q, None, k)
        return self._firm_rows(ids, sc, D, I)
