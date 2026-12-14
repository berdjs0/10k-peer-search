"""Search-quality metrics with SIC-based graded relevance.

gain(query, candidate) = 3 if same 4-digit SIC (industry)
                         2 if same 3-digit SIC (industry group)
                         1 if same 2-digit SIC (major group)
                         0 otherwise
nDCG@k uses exponential gains (2^g - 1) and the *corpus-wide* ideal ranking, so a system is
only perfect if it puts every same-industry firm on top.
"""

from __future__ import annotations

import numpy as np


def gains(q_sic: int, cand_sic: np.ndarray) -> np.ndarray:
    c = np.asarray(cand_sic)
    g = np.zeros(len(c), dtype=np.int64)
    g[(c // 100) == (q_sic // 100)] = 1
    g[(c // 10) == (q_sic // 10)] = 2
    g[c == q_sic] = 3
    g[c < 0] = 0
    return g


class SICRelevance:
    def __init__(self, firm_sic: np.ndarray):
        self.sic = np.where(np.isnan(firm_sic.astype(float)), -1, firm_sic).astype(np.int64)
        s = self.sic[self.sic >= 0]
        self.c4 = dict(zip(*np.unique(s, return_counts=True)))
        self.c3 = dict(zip(*np.unique(s // 10, return_counts=True)))
        self.c2 = dict(zip(*np.unique(s // 100, return_counts=True)))
        self.disc = 1.0 / np.log2(np.arange(2, 1002))

    def ideal_dcg(self, q_sic: int, k: int) -> float:
        n4 = self.c4.get(q_sic, 1) - 1
        n3 = self.c3.get(q_sic // 10, 1) - 1 - n4
        n2 = self.c2.get(q_sic // 100, 1) - 1 - n4 - n3
        g = np.array([3] * min(n4, k) + [2] * min(n3, k) + [1] * min(n2, k))[:k]
        return float(((2.0**g - 1) * self.disc[: len(g)]).sum()) if len(g) else 0.0

    def query_metrics(self, q_fidx: int, ranked: np.ndarray, k: int = 10) -> dict:
        q = int(self.sic[q_fidx])
        g = gains(q, self.sic[ranked[:k]]) if len(ranked) else np.zeros(0, dtype=np.int64)
        dcg = float(((2.0**g - 1) * self.disc[: len(g)]).sum())
        idcg = self.ideal_dcg(q, k)
        hit3 = np.nonzero(g >= 2)[0]
        return {
            f"ndcg@{k}": dcg / idcg if idcg > 0 else 0.0,
            f"p@{k}_sic4": float((g == 3).sum() / k),
            f"p@{k}_sic3": float((g >= 2).sum() / k),
            f"p@{k}_sic2": float((g >= 1).sum() / k),
            "mrr_sic3": float(1.0 / (hit3[0] + 1)) if len(hit3) else 0.0,
            f"hit@{k}_sic4": float((g == 3).any()),
        }

    def evaluate(self, q_fidxs, rankings, k: int = 10) -> dict:
        rows = [self.query_metrics(int(q), np.asarray(r), k) for q, r in zip(q_fidxs, rankings)]
        return {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}

    def random_baseline(self, q_fidxs, n_firms: int, k: int = 10, seed: int = 0) -> dict:
        rng = np.random.default_rng(seed)
        ranks = []
        for q in q_fidxs:
            r = rng.choice(n_firms, k + 1, replace=False)
            ranks.append(r[r != q][:k])
        return self.evaluate(q_fidxs, ranks, k)


def recall_vs_exact(I_ann: np.ndarray, I_exact: np.ndarray, k: int) -> float:
    a, e = I_ann[:, :k], I_exact[:, :k]
    return float(np.mean([len(np.intersect1d(x, y, assume_unique=False)) / k for x, y in zip(a, e)]))


def list_overlap(r1, r2, k: int) -> float:
    return float(np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(r1, r2)]))
