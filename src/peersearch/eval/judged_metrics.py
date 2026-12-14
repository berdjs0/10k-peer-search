"""Metrics over the human-judged set, by hand.

nDCG@k : graded labels 0..2, gain 2^l - 1, discount 1/log2(rank+1), ideal = all judged labels of
         the query sorted desc.
AP@k   : binary rel = label >= 1;  AP@k = (1 / min(R, k)) * sum_{i<=k} P@i * rel_i, R = #relevant judged.
RR@k   : 1 / rank of the first relevant firm within top-k, else 0.
P@k    : share of relevant firms in the top-k.
Unjudged firms count as label 0.
"""

from __future__ import annotations

import numpy as np


def _dcg(labels, k):
    g = (2.0 ** np.asarray(labels[:k], float)) - 1
    return float((g / np.log2(np.arange(2, len(g) + 2))).sum())


def ndcg_at_k(ranked_labels, all_labels, k=10) -> float:
    ideal = _dcg(sorted(all_labels, reverse=True), k)
    return _dcg(ranked_labels, k) / ideal if ideal > 0 else 0.0


def ap_at_k(ranked_labels, all_labels, k=10) -> float:
    rel = (np.asarray(ranked_labels[:k]) >= 1).astype(float)
    n_rel = int((np.asarray(all_labels) >= 1).sum())
    if n_rel == 0:
        return 0.0
    prec = np.cumsum(rel) / np.arange(1, len(rel) + 1)
    return float((prec * rel).sum() / min(n_rel, k))


def rr_at_k(ranked_labels, k=10) -> float:
    for i, lab in enumerate(ranked_labels[:k]):
        if lab >= 1:
            return 1.0 / (i + 1)
    return 0.0


def p_at_k(ranked_labels, k=10) -> float:
    return float((np.asarray(ranked_labels[:k]) >= 1).sum() / k)


def query_metrics(ranked_labels, all_labels, judged_mask, k=10) -> dict:
    return {f"ndcg@{k}": ndcg_at_k(ranked_labels, all_labels, k), f"map@{k}": ap_at_k(ranked_labels, all_labels, k),
            f"mrr@{k}": rr_at_k(ranked_labels, k), f"p@{k}": p_at_k(ranked_labels, k),
            f"judged@{k}": float(np.mean(judged_mask[:k])) if len(judged_mask) else 0.0}
