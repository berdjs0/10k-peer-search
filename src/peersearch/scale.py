"""Scaling experiment + SIC-level significance tests.

  peersearch scale         the same indexes on growing random subsets of the corpus
                           (default 50k / 150k / 300k / 600k chunks): build time, memory, latency,
                           recall@10 vs exact on that subset; projections to 10M / 100M chunks in the report
  peersearch significance  paired tests between saved SIC-evaluation runs (1000 query firms)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from peersearch.config import Paths, find
from peersearch.eval.metrics import SICRelevance, recall_vs_exact
from peersearch.eval.stats import compare
from peersearch.tracking import Tracker

log = logging.getLogger(__name__)

DEFAULT_SCALE = {"sizes": [50_000, 150_000, 300_000, 600_000], "encoders": ["minilm", "minilm_pca128"],
                 "indexes": ["flat", "hnsw32", "ivf", "ivf_pq", "hnsw32_sq8"], "n_queries": 1000}

DEFAULT_PAIRS = [
    ("minilm_pca128__flat__centroid", "minilm__flat__centroid"),
    ("minilm_pca64__flat__centroid", "minilm__flat__centroid"),
    ("minilm__flat__centroid", "lsa256__flat__centroid"),
    ("bge_small__flat__centroid", "minilm__flat__centroid"),
    ("minilm__flat__vote", "minilm__flat__centroid"),
    ("minilm__flat__chamfer", "minilm__flat__centroid"),
]


def scale_stage(cfg: dict):
    import faiss

    from peersearch.eval.benchmark import single_query_latency
    from peersearch.index.faiss_index import build_index, index_size_mb
    from peersearch.pipeline import _ctx, _load_emb, _query_rows

    P, chunk_firm, chunk_year, firms, ev = _ctx(cfg)
    S = {**DEFAULT_SCALE, **cfg.get("scale", {})}
    tr = Tracker(cfg, P.results)
    rng = np.random.default_rng(cfg["seed"])
    rows = np.concatenate(_query_rows(cfg, chunk_firm, chunk_year, firms, ev))
    qrows = np.sort(rng.choice(rows, min(len(rows), int(S["n_queries"])), replace=False))
    for enc in S["encoders"]:
        if not P.emb_file(enc).exists():
            log.warning("skip %s: no embeddings", enc)
            continue
        X = _load_emb(P, enc)
        Q = np.ascontiguousarray(X[qrows])
        for n in sorted({min(int(s), len(X)) for s in S["sizes"]}):
            sub = np.sort(rng.choice(len(X), n, replace=False)) if n < len(X) else np.arange(len(X))
            Xs = np.ascontiguousarray(X[sub])
            flat = faiss.IndexFlatIP(Xs.shape[1])
            flat.add(Xs)
            _, I_ex = flat.search(Q, 10)
            del flat
            for name in S["indexes"]:
                spec = find(cfg["indexes"], name)
                index, b = build_index(spec, Xs, cfg["seed"], int(cfg.get("ann", {}).get("train_size", 200_000)))
                _, I = index.search(Q, 10)
                met = {"recall@10": recall_vs_exact(I, I_ex, 10), "index_size_mb": index_size_mb(index),
                       "bytes_per_vector": index_size_mb(index) * 2**20 / n, "build_s": b["build_s"],
                       **single_query_latency(index, Q, 10, 300)}
                tr.log("scale", f"{enc}__{name}__n{n}", {"encoder": enc, "index": name, "factory": b["factory"],
                                                         "n_vectors": n, "dim": Xs.shape[1]}, met)
                del index
        del X


def significance_stage(cfg: dict):
    P = Paths(cfg)
    firms = pd.read_parquet(P.firms)
    rel = SICRelevance(firms["sic"].values)
    cik2f = dict(zip(firms["cik"], firms["fidx"]))
    tr = Tracker(cfg, P.results)
    k = int(cfg["eval"]["k"])
    cache: dict[str, pd.DataFrame] = {}

    def per_query(run):
        if run not in cache:
            rk = pd.read_parquet(P.rankings / f"{run}.parquet").sort_values(["query_cik", "rank"])
            recs = []
            for qc, g in rk.groupby("query_cik"):
                m = rel.query_metrics(cik2f[int(qc)], g["peer_fidx"].values, k)
                recs.append({"query_cik": int(qc), **m})
            cache[run] = pd.DataFrame(recs).set_index("query_cik")
        return cache[run]

    for a, b in [tuple(p) for p in cfg.get("significance", {}).get("pairs", DEFAULT_PAIRS)]:
        if not ((P.rankings / f"{a}.parquet").exists() and (P.rankings / f"{b}.parquet").exists()):
            log.warning("skip %s vs %s: rankings missing", a, b)
            continue
        A, B = per_query(a), per_query(b)
        common = A.index.intersection(B.index)
        for metric in (f"ndcg@{k}", f"hit@{k}_sic4", "mrr_sic3"):
            res = compare(A.loc[common, metric].values, B.loc[common, metric].values, seed=cfg["seed"])
            tr.log("sic_tests", f"{metric}: {a} vs {b}", {"a": a, "b": b, "metric": metric}, res)
