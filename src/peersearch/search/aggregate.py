"""From chunk-level neighbours to a ranked list of firms.

Given a query represented by m chunk vectors and, for each, the top-kc nearest chunks
(similarities D, ids I, shape m x kc), every candidate firm f gets a score:

  chamfer (default)  s(f) = 1/m * sum_i max_{c in f} sim(q_i, c)
                     -- a one-sided Chamfer / "MaxSim" similarity between the two sets of
                     chunks (late interaction, ColBERT-style). If f has no chunk in row i's
                     top-kc, we impute row i's k-th similarity, an upper bound of the true
                     value, so firms matched by more query chunks always win.
  vote               s(f) = sum_{hits of f} sim / n_chunks(f)^alpha
                     -- similarity-weighted voting with a size penalty (big filings would
                     otherwise collect votes just by having more chunks).
  centroid           (not here) one mean vector per firm, cosine between centroids.
"""

from __future__ import annotations

import numpy as np


def aggregate(
    D: np.ndarray,
    I: np.ndarray,
    chunk_firm: np.ndarray,
    method: str,
    exclude_firm: int | None,
    k: int,
    firm_n_chunks: np.ndarray | None = None,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    valid = I >= 0
    F = np.where(valid, chunk_firm[np.where(valid, I, 0)], -1)
    if exclude_firm is not None:
        valid &= F != exclude_firm
    rows, cols = np.nonzero(valid)
    if len(rows) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    firms = F[rows, cols]
    sims = D[rows, cols].astype(np.float64)
    uniq, inv = np.unique(firms, return_inverse=True)

    if method == "vote":
        score = np.bincount(inv, weights=sims, minlength=len(uniq))
        if firm_n_chunks is not None and alpha:
            score = score / np.power(np.maximum(firm_n_chunks[uniq], 1), alpha)
    elif method == "chamfer":
        m = D.shape[0]
        last = np.where(valid.any(1), np.min(np.where(valid, D, np.inf), axis=1), 0.0)
        M = np.repeat(last[:, None], len(uniq), axis=1).astype(np.float64)
        np.maximum.at(M, (rows, inv), sims)
        score = M.sum(0) / m
    else:
        raise ValueError(f"unknown aggregation '{method}'")

    top = np.argsort(-score, kind="stable")[:k]
    return uniq[top].astype(np.int64), score[top].astype(np.float32)


def centroid_rank(qvec: np.ndarray, centroids: np.ndarray, exclude_firm: int | None, k: int):
    s = centroids @ qvec
    if exclude_firm is not None:
        s[exclude_firm] = -np.inf
    top = np.argpartition(-s, min(k, len(s) - 1))[:k]
    top = top[np.argsort(-s[top], kind="stable")]
    return top.astype(np.int64), s[top].astype(np.float32)
