"""Human-judged evaluation on free-text queries.

  peersearch judged-run   run all systems on judged/queries.txt, write data/judged/runs.parquet
                          and the blind pool judged/pool.csv (top-10 of every system, merged)
  peersearch judge        interactive labelling 0/1/2 -> judged/qrels.csv (resumable)
  peersearch judged-eval  nDCG@10 / MAP@10 / MRR@10 / P@10 per system + paired significance tests

Systems (query -> ranked firms; chunk scores are turned into firm scores by max over the firm's chunks):
  bm25            BM25 over chunks (by hand, search/bm25.py)                       -- baseline
  dense_chunks    exact cosine over chunk vectors of `judged.dense_encoder`        -- neural
  dense_centroid  cosine to firm centroid vectors                                  -- ablation
  hybrid_rrf      reciprocal rank fusion of bm25 + dense_chunks, k = 60            -- hybrid
  hybrid_convex   0.5 * minmax(bm25) + 0.5 * minmax(dense), over the union of top-100 -- fusion ablation
  final           hybrid_rrf with the dense part served by the production ANN index
                  (HNSW32 + SQ8, the cheapest index without quality loss in iteration 2)
"""

from __future__ import annotations

import logging
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd

from peersearch.config import Paths, find
from peersearch.embed.encoders import build_encoder
from peersearch.eval.judged_metrics import query_metrics
from peersearch.eval.stats import compare
from peersearch.tracking import Tracker

log = logging.getLogger(__name__)

SYSTEMS = ["bm25", "dense_chunks", "dense_centroid", "hybrid_rrf", "hybrid_convex", "final"]
DEFAULT_TESTS = [("final", "bm25"), ("dense_chunks", "bm25"), ("hybrid_rrf", "dense_chunks"),
                 ("hybrid_rrf", "hybrid_convex"), ("dense_centroid", "dense_chunks"), ("final", "hybrid_rrf")]


def _jcfg(cfg: dict) -> dict:
    j = {"queries": "judged/queries.txt", "pool": "judged/pool.csv", "qrels": "judged/qrels.csv",
         "dense_encoder": "minilm_pca128", "final_factory": "HNSW32,SQ8", "final_efSearch": 128,
         "top": 100, "pool_depth": 10, "rrf_k": 60, "k": 10}
    j.update(cfg.get("judged", {}))
    return j


def read_queries(path) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith("#")]


def _firm_max(chunk_scores: np.ndarray, chunk_firm: np.ndarray, n_firms: int, rows=None) -> np.ndarray:
    out = np.full(n_firms, -np.inf, dtype=np.float64)
    if rows is None:
        np.maximum.at(out, chunk_firm, chunk_scores)
    else:
        np.maximum.at(out, chunk_firm[rows], chunk_scores)
    return out


def _top(scores: np.ndarray, n: int) -> np.ndarray:
    ok = np.isfinite(scores)
    idx = np.nonzero(ok)[0]
    if len(idx) == 0:
        return idx
    sel = idx[np.argsort(-scores[idx], kind="stable")[:n]]
    return sel


def rrf(lists: list[np.ndarray], k: int = 60, n: int = 100) -> np.ndarray:
    score: dict[int, float] = {}
    for lst in lists:
        for r, f in enumerate(lst):
            score[int(f)] = score.get(int(f), 0.0) + 1.0 / (k + r + 1)
    return np.array(sorted(score, key=lambda f: -score[f])[:n], dtype=np.int64)


def convex(score_maps: list[np.ndarray], lists: list[np.ndarray], w=None, n: int = 100) -> np.ndarray:
    cand = np.unique(np.concatenate(lists)) if lists else np.empty(0, int)
    if len(cand) == 0:
        return cand
    w = w or [1.0 / len(score_maps)] * len(score_maps)
    tot = np.zeros(len(cand))
    for wi, s, lst in zip(w, score_maps, lists):
        v = s[cand].astype(float)
        lo = s[lst].min() if len(lst) else 0.0  # firms outside this system's top list get its floor
        v = np.where(np.isfinite(v), np.maximum(v, lo), lo)
        hi = v.max()
        tot += wi * ((v - lo) / (hi - lo) if hi > lo else np.zeros_like(v))
    return cand[np.argsort(-tot, kind="stable")[:n]]


# ======================================================================= run systems + pool
def judged_run(cfg: dict):
    from peersearch.index.faiss_index import build_index
    from peersearch.pipeline import _load_emb
    from peersearch.search.bm25 import BM25Index
    from peersearch.search.engine import PeerSearchEngine

    P, J = Paths(cfg), _jcfg(cfg)
    queries = read_queries(J["queries"])
    log.info("%d judged queries", len(queries))
    ch = pd.read_parquet(P.chunks, columns=["fidx", "year", "chunk_no", "text"])
    texts = ch["text"].tolist()
    chunk_firm = ch["fidx"].values.astype(np.int64)
    firms = pd.read_parquet(P.firms)
    F = len(firms)

    bdir = P.indexes / "bm25"
    if BM25Index.exists(bdir):
        bm25 = BM25Index.load(bdir)
    else:
        t = time.perf_counter()
        bm25 = BM25Index().fit(texts)
        bm25.save(bdir)
        log.info("BM25 built in %.0fs: %s", time.perf_counter() - t, bm25.stats)

    enc_name = J["dense_encoder"]
    enc = build_encoder(find(cfg["encoders"], enc_name), P.models, cfg["encoders"], load=True)
    X = _load_emb(P, enc_name)
    eng = PeerSearchEngine(X, chunk_firm, ch["year"].values, firms)
    ann, _ = build_index({"factory": J["final_factory"], "params": {"efConstruction": 80, "efSearch": J["final_efSearch"]}},
                         X, cfg["seed"])
    Qv = enc.encode(queries, show_progress=False)

    top, rows = int(J["top"]), []
    best_chunk: dict[tuple[int, int], int] = {}
    for qi, (q, qv) in enumerate(zip(queries, Qv)):
        sb = bm25.score(q)
        nz = np.nonzero(sb > 0)[0]
        fb = _firm_max(sb[nz], chunk_firm, F, nz)
        sd = X @ qv
        fd = _firm_max(sd, chunk_firm, F)
        fc = eng.centroids @ qv
        D, I = ann.search(qv[None, :].astype(np.float32), 1000)
        ok = I[0] >= 0
        fa = _firm_max(D[0][ok].astype(np.float64), chunk_firm, F, I[0][ok])
        lb, ld, lc, la = _top(fb, top), _top(fd, top), _top(fc, top), _top(fa, top)
        res = {"bm25": (lb, fb), "dense_chunks": (ld, fd), "dense_centroid": (lc, fc),
               "hybrid_rrf": (rrf([lb, ld], J["rrf_k"], top), None),
               "hybrid_convex": (convex([fb, fd], [lb, ld], n=top), None),
               "final": (rrf([lb, la], J["rrf_k"], top), None)}
        for sysname, (lst, sc) in res.items():
            for r, f in enumerate(lst):
                rows.append((qi + 1, q, sysname, r + 1, int(f), float(sc[f]) if sc is not None else np.nan))
        # best-matching chunk per pooled firm (by the dense query vector) for the judge
        pooled = {int(f) for lst, _ in res.values() for f in lst[: J["pool_depth"]]}
        for f in pooled:
            fr = eng.order[eng.bounds[f] : eng.bounds[f + 1]]
            best_chunk[(qi + 1, f)] = int(fr[np.argmax(X[fr] @ qv)])
    runs = pd.DataFrame(rows, columns=["qid", "query", "system", "rank", "fidx", "score"])
    runs["cik"] = firms["cik"].values[runs["fidx"].values]
    out = P.root / "judged"
    out.mkdir(exist_ok=True)
    runs.to_parquet(out / "runs.parquet")

    # firm overview = first chunk of its latest filing (system-independent context for the judge)
    latest = ch.assign(cid=np.arange(len(ch))).sort_values(["fidx", "year", "chunk_no"], ascending=[True, False, True])
    first = latest.drop_duplicates("fidx").set_index("fidx")["cid"]
    pool = runs[runs["rank"] <= J["pool_depth"]].drop_duplicates(["qid", "fidx"])[["qid", "query", "fidx", "cik"]]
    pool = pool.merge(firms[["fidx", "name", "sic", "sic_description", "tickers"]], on="fidx", how="left")
    pool["overview"] = [texts[first[f]][:700] for f in pool["fidx"]]
    pool["best_passage"] = [texts[best_chunk[(q, f)]][:700] for q, f in zip(pool["qid"], pool["fidx"])]
    Path(J["pool"]).parent.mkdir(parents=True, exist_ok=True)
    pool.drop(columns=["fidx"]).to_csv(J["pool"], index=False)
    per_q = pool.groupby("qid").size()
    log.info("pool: %d firm judgements (%.1f per query) -> %s", len(pool), per_q.mean(), J["pool"])


# ======================================================================= interactive judging
def _load_qrels(path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["qid", "query", "cik", "name", "label", "ts"])
    q = pd.read_csv(p)
    return q.drop_duplicates(["qid", "cik"], keep="last")


def judge(cfg: dict, input_fn=input, out=print):
    J = _jcfg(cfg)
    pool = pd.read_csv(J["pool"])
    rng = np.random.default_rng(cfg["seed"])
    items = pd.concat([g.iloc[rng.permutation(len(g))] for _, g in pool.groupby("qid", sort=True)], ignore_index=True)
    qpath = Path(J["qrels"])
    done = {(int(r.qid), int(r.cik)) for r in _load_qrels(qpath).itertuples()}
    todo = [i for i, r in enumerate(items.itertuples()) if (int(r.qid), int(r.cik)) not in done]
    out(f"\n{len(items)} judgements in pool, {len(items) - len(todo)} done, {len(todo)} left. "
        "Keys: 0 / 1 / 2, b = back, s = skip, q = quit.  Rule: judged/judging_rule.md\n")
    if not qpath.exists():
        qpath.parent.mkdir(parents=True, exist_ok=True)
        qpath.write_text("qid,query,cik,name,label,ts\n")
    hist: list[int] = []
    pos = 0
    wrap = textwrap.TextWrapper(width=100, initial_indent="    ", subsequent_indent="    ")
    while pos < len(todo):
        i = todo[pos]
        r = items.iloc[i]
        n_q = int((items["qid"] == r.qid).sum())
        k_q = int((items.loc[: i, "qid"] == r.qid).sum())
        n_queries = items["qid"].nunique()
        out("\n" + "=" * 100)
        out(f"QUERY {r.qid}/{n_queries}: {r.query}")
        out(f"   firm {k_q}/{n_q} of this query  |  {pos + 1}/{len(todo)} left in this session")
        tick = r.tickers if isinstance(r.tickers, str) else ""
        out(f"FIRM: {r['name']}  {('(' + tick + ')') if tick else ''}\n      SIC {r.sic}: {r.sic_description}")
        out("  overview (start of its Item 1):")
        out(wrap.fill(str(r.overview)[:450]))
        if str(r.best_passage)[:200] != str(r.overview)[:200]:
            out("  passage that best matches the query:")
            out(wrap.fill(str(r.best_passage)[:450]))
        a = input_fn("label 0/1/2 (b back, s skip, q quit) > ").strip().lower()
        if a == "q":
            break
        if a == "s":
            pos += 1
            continue
        if a == "b":
            if hist:
                pos = hist.pop()
            continue
        if a not in ("0", "1", "2"):
            out("  -> type 0, 1 or 2")
            continue
        row = pd.DataFrame([[int(r.qid), r.query, int(r.cik), r["name"], int(a), time.strftime("%H:%M:%S")]],
                           columns=["qid", "query", "cik", "name", "label", "ts"])
        row.to_csv(qpath, mode="a", header=False, index=False)
        hist.append(pos)
        pos += 1
    total = len(_load_qrels(qpath))
    out(f"\nsaved to {qpath}: {total}/{len(items)} judged")


# ======================================================================= evaluation
def judged_eval(cfg: dict):
    P, J = Paths(cfg), _jcfg(cfg)
    k = int(J["k"])
    runs = pd.read_parquet(P.root / "judged" / "runs.parquet")
    qrels = _load_qrels(J["qrels"])
    if qrels.empty:
        raise SystemExit("no labels yet: run `peersearch judge` first")
    lab = {(int(r.qid), int(r.cik)): int(r.label) for r in qrels.itertuples()}
    by_q = qrels.groupby("qid")["label"].apply(list).to_dict()
    tr = Tracker(cfg, P.results)
    per_query = []
    for (sysname, qid), g in runs.sort_values("rank").groupby(["system", "qid"]):
        ciks = g["cik"].values[:k]
        ranked = [lab.get((int(qid), int(c)), 0) for c in ciks]
        judged = np.array([(int(qid), int(c)) in lab for c in ciks], float)
        m = query_metrics(ranked, by_q.get(int(qid), []), judged, k)
        per_query.append({"system": sysname, "qid": int(qid), "query": g["query"].iloc[0], **m})
    pq = pd.DataFrame(per_query)
    pq = pq[pq["qid"].isin(by_q.keys())]
    pq.to_csv(P.results / "judged_per_query.csv", index=False)
    mets = [c for c in pq.columns if "@" in c]
    for sysname, g in pq.groupby("system"):
        tr.log("judged", f"judged__{sysname}", {"system": sysname, "dense_encoder": J["dense_encoder"],
                                              "n_queries": g["qid"].nunique()}, {m: float(g[m].mean()) for m in mets})
    wide = pq.pivot(index="qid", columns="system", values=f"ndcg@{k}")
    for a, b in [tuple(t) for t in J.get("tests", DEFAULT_TESTS)]:
        if a in wide and b in wide:
            res = compare(wide[a].values, wide[b].values, seed=cfg["seed"])
            tr.log("judged_tests", f"ndcg@{k}: {a} vs {b}", {"a": a, "b": b, "metric": f"ndcg@{k}"}, res)
    log.info("judged queries: %d, judgements: %d", len(by_q), len(qrels))
