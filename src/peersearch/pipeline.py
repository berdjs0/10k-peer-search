"""Pipeline stages. Each stage reads/writes artifacts under `paths.data_dir`, so stages can be
re-run independently (see Makefile / `peersearch --help`)."""

from __future__ import annotations

import json
import logging
import time

import faiss
import numpy as np
import pandas as pd

from peersearch.config import Paths, find, select
from peersearch.data.chunking import chunk_filings, n_chunks
from peersearch.data.sec_meta import sic_division
from peersearch.data.slicing import representativeness_report, stratified_slice
from peersearch.embed.analysis import analyze_vectors, plot_cumvar
from peersearch.embed.encoders import build_encoder
from peersearch.eval.benchmark import batch_qps, hardware_info, peak_rss_mb, single_query_latency
from peersearch.eval.metrics import SICRelevance, list_overlap, recall_vs_exact
from peersearch.index.faiss_index import (
    build_index,
    index_size_mb,
    save_index,
    set_params,
    sweep_points,
)
from peersearch.search.engine import PeerSearchEngine, firm_bounds, firm_query_rows
from peersearch.tracking import Tracker

log = logging.getLogger(__name__)


# ======================================================================= prepare
def prepare(cfg: dict):
    P, d, ch = Paths(cfg), cfg["data"], cfg["chunking"]
    src = d.get("source", "edgar_corpus")
    if src == "synthetic":
        from peersearch.data.synthetic import make_synthetic

        filings, meta = make_synthetic(**d.get("synthetic", {}), seed=cfg["seed"])
    else:
        from peersearch.data.edgar import load_edgar_item1, load_local
        from peersearch.data.sec_meta import fetch_firm_meta

        filings = (load_edgar_item1(d["years"], d.get("text_column", "section_1")) if src == "edgar_corpus"
                   else load_local(d["local_path"]))
        log.info("loaded %d raw filings", len(filings))
        meta = fetch_firm_meta(sorted(filings["cik"].unique()), d["sec_user_agent"], P.sec_cache,
                               rate=float(d.get("sec_rate", 8)))
    from peersearch.data.edgar import dedupe_filings

    filings = dedupe_filings(filings, int(d.get("min_item1_words", 200)))
    filings = filings.merge(meta[["cik", "sic"]], on="cik", how="left")
    n0 = len(filings)
    filings = filings.dropna(subset=["sic"])
    filings = filings[~filings["sic"].astype(int).isin(d.get("exclude_sic", []))]
    log.info("filings with SIC (after exclusions): %d of %d", len(filings), n0)
    filings["sic"] = filings["sic"].astype(int)
    filings["sic2"] = filings["sic"] // 100
    filings["sic_division"] = filings["sic"].map(sic_division)
    filings["n_chunks"] = [n_chunks(n, ch["words_per_chunk"], ch["overlap"], ch["min_words"], ch.get("max_chunks_per_filing"))
                           for n in filings["n_words"].values]
    filings.drop(columns=["text"]).to_parquet(P.filings_all)

    strata = cfg["slice"]["strata"]
    sl = stratified_slice(filings, int(cfg["slice"]["target_chunks"]), strata, cfg["seed"])
    rep = representativeness_report(filings, sl, strata)
    target = int(cfg["slice"]["target_chunks"])
    if rep["slice"]["chunks"] < target:
        log.warning("only %d chunks (< target %d): add years in data.years", rep["slice"]["chunks"], target)
    P.slice_report.write_text(json.dumps(rep, indent=2))
    log.info("slice: %s", rep["slice"])

    chunks = chunk_filings(sl, ch["words_per_chunk"], ch["overlap"], ch["min_words"], ch.get("max_chunks_per_filing"))
    firms = meta[meta["cik"].isin(chunks["cik"].unique())].sort_values("cik").reset_index(drop=True)
    firms["fidx"] = np.arange(len(firms))
    chunks["fidx"] = chunks["cik"].map(dict(zip(firms["cik"], firms["fidx"]))).astype("int64")
    chunks.to_parquet(P.chunks, row_group_size=50_000)
    firms.to_parquet(P.firms)

    # evaluation queries: firms filing in the latest year whose 4-digit industry has >= 2 firms
    e = cfg["eval"]
    latest = int(chunks["year"].max())
    sic4_counts = firms["sic"].value_counts()
    cand = firms[firms["cik"].isin(chunks.loc[chunks["year"] == latest, "cik"].unique())
                 & firms["sic"].map(sic4_counts).ge(int(e.get("min_industry_size", 2)))]
    q = cand.sample(min(int(e["n_queries"]), len(cand)), random_state=cfg["seed"])
    q.assign(year=latest)[["cik", "fidx", "year"]].sort_values("fidx").to_parquet(P.eval_firms)
    log.info("chunks=%d firms=%d eval_queries=%d", len(chunks), len(firms), len(q))


# ======================================================================= helpers
def _ctx(cfg):
    P = Paths(cfg)
    meta = pd.read_parquet(P.chunks, columns=["chunk_id", "fidx", "year"])
    firms = pd.read_parquet(P.firms)
    ev = pd.read_parquet(P.eval_firms)
    return P, meta["fidx"].values.astype(np.int64), meta["year"].values.astype(np.int64), firms, ev


def _load_emb(P, name) -> np.ndarray:
    return np.load(P.emb_file(name), mmap_mode="r").astype(np.float32)


def _encoder_meta(P, name) -> dict:
    p = P.emb_meta(name)
    return json.loads(p.read_text()) if p.exists() else {}


def _query_rows(cfg, chunk_firm, chunk_year, firms, ev):
    order, bounds = firm_bounds(chunk_firm, len(firms))
    m = int(cfg["search"]["max_query_chunks"])
    return [firm_query_rows(order, bounds, chunk_year, int(f), m, int(y)) for f, y in zip(ev["fidx"], ev["year"])]


def _texts(P) -> list[str]:
    return pd.read_parquet(P.chunks, columns=["text"])["text"].tolist()


def _single_text_latency(enc, texts, n=20) -> float:
    enc.encode(texts[:1], show_progress=False)
    ts = []
    for i in range(n):
        t = time.perf_counter()
        enc.encode(texts[i % len(texts) : i % len(texts) + 1], show_progress=False)
        ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts))


# ======================================================================= embed
def embed(cfg: dict, iteration=None, only=None):
    P, chunk_firm, chunk_year, firms, ev = _ctx(cfg)
    specs = cfg["encoders"]
    texts = None
    for spec in select(specs, iteration, only):
        name = spec["name"]
        enc = build_encoder(spec, P.models, specs)
        t0 = time.perf_counter()
        if spec["type"] == "pca":
            base = _load_emb(P, spec["base"])
            rng = np.random.default_rng(cfg["seed"])
            sample = base[rng.choice(len(base), min(len(base), int(spec.get("fit_sample", 100_000))), replace=False)]
            enc.fit_vectors(sample)
            enc.save()
            out = np.lib.format.open_memmap(P.emb_file(name), mode="w+", dtype=np.float16, shape=(len(base), enc.dim))
            for i in range(0, len(base), 100_000):
                out[i : i + 100_000] = enc.transform(base[i : i + 100_000]).astype(np.float16)
            out.flush()
            bm = _encoder_meta(P, spec["base"])
            meta = {**{k: bm.get(k) for k in ("chunks_per_s", "single_query_ms", "device")},
                    "explained_variance": enc.explained, "dim": enc.dim, "n": len(base),
                    "size_mb": (bm.get("size_mb") or 0) + enc.components.nbytes / 2**20,
                    "n_params": (bm.get("n_params") or 0) + int(enc.components.size),
                    "fit_s": time.perf_counter() - t0}
        else:
            texts = texts if texts is not None else _texts(P)
            if spec["type"] == "tfidf_svd":
                rng = np.random.default_rng(cfg["seed"])
                fit_idx = rng.choice(len(texts), min(len(texts), int(spec.get("fit_sample", 200_000))), replace=False)
                enc.fit([texts[i] for i in fit_idx], seed=cfg["seed"])
                enc.save()
            t1 = time.perf_counter()
            if spec.get("query_only"):
                rows = _query_rows(cfg, chunk_firm, chunk_year, firms, ev)
                Q = enc.encode([texts[r] for rr in rows for r in rr])
                offs = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
                np.savez(P.query_emb_file(name).with_suffix(".npz"), Q=Q, offs=offs, fidx=ev["fidx"].values)
                n_enc = len(Q)
            else:
                out = None
                block = int(cfg.get("embed_block", 50_000))
                for i in range(0, len(texts), block):
                    x = enc.encode(texts[i : i + block])
                    if out is None:
                        out = np.lib.format.open_memmap(P.emb_file(name), mode="w+", dtype=np.float16,
                                                        shape=(len(texts), x.shape[1]))
                    out[i : i + len(x)] = x.astype(np.float16)
                    log.info("%s: %d/%d", name, min(i + block, len(texts)), len(texts))
                out.flush()
                n_enc = len(texts)
            enc_s = time.perf_counter() - t1
            meta = {"dim": enc.dim, "n": n_enc, "encode_s": enc_s, "chunks_per_s": n_enc / enc_s,
                    "fit_s": t1 - t0, "size_mb": enc.size_mb, "n_params": enc.n_params,
                    "device": getattr(enc, "device", "cpu"),
                    "single_query_ms": _single_text_latency(enc, texts)}
        meta["hardware"] = hardware_info()
        P.emb_meta(name).write_text(json.dumps(meta, indent=2))
        log.info("embedded %s: %s", name, {k: v for k, v in meta.items() if k != "hardware"})


# ======================================================================= analyze
def analyze(cfg: dict, only=None):
    P = Paths(cfg)
    res = {}
    for spec in select(cfg["encoders"], None, only):
        if spec.get("query_only") or not P.emb_file(spec["name"]).exists():
            continue
        x = np.load(P.emb_file(spec["name"]), mmap_mode="r")
        rng = np.random.default_rng(cfg["seed"])
        idx = np.sort(rng.choice(len(x), min(len(x), int(cfg.get("analysis_sample", 50_000))), replace=False))
        a = analyze_vectors(np.asarray(x[idx], dtype=np.float32), cfg["seed"])
        (P.results / f"analysis_{spec['name']}.json").write_text(json.dumps(a))
        res[spec["name"]] = a
        log.info("analysis %s: anisotropy=%.3f dims95=%d PR=%.1f", spec["name"], a["anisotropy_mean_cos"],
                 a["dims_for_95pct_var"], a["participation_ratio"])
    if res:
        plot_cumvar(res, P.results / "pca_cumvar.png")


# ======================================================================= evaluate encoders
def _save_rankings(P, run, ev, ranks):
    rows = [(int(q), r + 1, int(f), float(s)) for q, (ids, sc) in zip(ev["cik"], ranks) for r, (f, s) in enumerate(zip(ids, sc))]
    df = pd.DataFrame(rows, columns=["query_cik", "rank", "peer_fidx", "score"])
    df.to_parquet(P.rankings / f"{run}.parquet")


def evaluate_encoders(cfg: dict, iteration=None, only=None):
    P, chunk_firm, chunk_year, firms, ev = _ctx(cfg)
    tr = Tracker(cfg, P.results)
    e, s = cfg["eval"], cfg["search"]
    k, methods = int(e["k"]), list(e["aggregators"])
    rel = SICRelevance(firms["sic"].values)
    q = ev["fidx"].values
    years = dict(zip(ev["fidx"], ev["year"]))
    tr.log("encoders", "random", {"encoder": "random", "aggregator": "-"},
           rel.random_baseline(q, len(firms), k, cfg["seed"]), {"iteration": 0})
    for spec in select(cfg["encoders"], iteration, only):
        name = spec["name"]
        corpus = spec.get("corpus_from", name) if spec.get("query_only") else name
        X = _load_emb(P, corpus)
        qv = None
        if spec.get("query_only"):
            z = np.load(P.query_emb_file(name).with_suffix(".npz"))
            qv = {int(f): z["Q"][z["offs"][j] : z["offs"][j + 1]] for j, f in enumerate(z["fidx"])}
        index = faiss.IndexFlatIP(X.shape[1])
        index.add(X)
        eng = PeerSearchEngine(X, chunk_firm, chunk_year, firms, index, kc=int(s["kc"]),
                               max_query_chunks=int(s["max_query_chunks"]), alpha=float(s["alpha"]))
        t = time.perf_counter()
        ranks, _ = eng.rank_firms(q, methods, max(k, 50), query_vectors=qv, years=years)
        dt = time.perf_counter() - t
        emeta = _encoder_meta(P, name)
        for m in methods:
            met = rel.evaluate(q, [r[0] for r in ranks[m]], k)
            met.update({"dim": X.shape[1], "eval_s_all_queries": dt,
                        **{kk: emeta.get(kk) for kk in ("chunks_per_s", "single_query_ms", "size_mb", "n_params")
                           if emeta.get(kk) is not None}})
            run = f"{name}__flat__{m}"
            tr.log("encoders", run, {"encoder": name, "aggregator": m, "index": "flat", "kc": s["kc"],
                                     "max_query_chunks": s["max_query_chunks"], "alpha": s["alpha"],
                                     "model": spec.get("model", spec["type"])},
                   met, {"iteration": spec.get("iteration", 1), "device": emeta.get("device", "")})
            _save_rankings(P, run, ev, ranks[m])
        del index, eng, X


# ======================================================================= evaluate indexes
def evaluate_indexes(cfg: dict, iteration=None, only=None, force: bool = False):
    P, chunk_firm, chunk_year, firms, ev = _ctx(cfg)
    tr = Tracker(cfg, P.results)
    a, e, s = cfg["ann"], cfg["eval"], cfg["search"]
    k, kc, agg = int(e["k"]), int(s["kc"]), a.get("aggregator", "chamfer")
    rel = SICRelevance(firms["sic"].values)
    q = ev["fidx"].values
    years = dict(zip(ev["fidx"], ev["year"]))
    hw = hardware_info()
    done = set()
    prev = P.results / "indexes.jsonl"
    if prev.exists() and not force:
        d = pd.read_json(prev, lines=True)
        done = set(zip(d["param.encoder"], d["param.index"]))
    sv = cfg.get("serve", {})
    for enc_name in a["encoders"]:
        if not P.emb_file(enc_name).exists():
            log.warning("skip %s: no embeddings yet (run `embed` for it first)", enc_name)
            continue
        todo = [sp for sp in select(cfg["indexes"], iteration, only)
                if (enc_name, sp["name"]) not in done
                or (enc_name == sv.get("encoder") and sp["name"] == sv.get("index")
                    and not P.index_file(enc_name, sp["name"]).exists())]
        if not todo:
            log.info("all indexes for %s already evaluated (use --force to redo)", enc_name)
            continue
        X = _load_emb(P, enc_name)
        flat = faiss.IndexFlatIP(X.shape[1])
        flat.add(X)
        eng = PeerSearchEngine(X, chunk_firm, chunk_year, firms, flat, kc=kc,
                               max_query_chunks=int(s["max_query_chunks"]), alpha=float(s["alpha"]))
        rows = _query_rows(cfg, chunk_firm, chunk_year, firms, ev)
        Q = np.ascontiguousarray(X[np.concatenate(rows)])
        D_ex, I_ex = flat.search(Q, kc)
        exact, _ = eng.rank_firms(q, [agg], k, years=years, precomputed=(D_ex, I_ex))
        exact_ids = [r[0] for r in exact[agg]]
        del flat
        for spec in todo:
            index, b = build_index(spec, X, cfg["seed"], int(a.get("train_size", 200_000)))
            size = index_size_mb(index)
            pts = sweep_points(spec)
            for j, p in enumerate(pts):
                set_params(index, p)
                D, I, bq = batch_qps(index, Q, kc)
                lat = single_query_latency(index, Q, kc, int(a.get("latency_queries", 300)))
                met = {"recall@10": recall_vs_exact(I, I_ex, 10), f"recall@{kc}": recall_vs_exact(I, I_ex, kc),
                       "index_size_mb": size, "bytes_per_vector": size * 2**20 / len(X),
                       "build_s": b["build_s"], "train_s": b["train_s"], "add_s": b["add_s"], **bq, **lat,
                       "peak_rss_mb": peak_rss_mb()}
                if j == 0:
                    rk, _ = eng.rank_firms(q, [agg], k, years=years, precomputed=(D, I))
                    ids = [r[0] for r in rk[agg]]
                    met.update(rel.evaluate(q, ids, k))
                    met["peer_overlap@10_vs_exact"] = list_overlap(ids, exact_ids, 10)
                ptxt = ",".join(f"{kk}={vv}" for kk, vv in p.items()) or "default"
                tr.log("indexes", f"{enc_name}__{spec['name']}__{ptxt}",
                       {"encoder": enc_name, "index": spec["name"], "factory": b["factory"], "search_params": ptxt,
                        "is_default": j == 0, "aggregator": agg, "n_vectors": len(X), "dim": X.shape[1]},
                       met, {"iteration": spec.get("iteration", 1), "cpu": hw.get("processor"),
                             "cpu_count": hw.get("cpu_count")})
            if enc_name == sv.get("encoder") and spec["name"] == sv.get("index"):
                set_params(index, pts[0])
                save_index(index, P.index_file(enc_name, spec["name"]))
                log.info("saved serving index %s", P.index_file(enc_name, spec["name"]))
            del index
        del X, eng


# ======================================================================= comovement
def comovement_stage(cfg: dict):
    from peersearch.eval.comovement import comovement, download_weekly_returns, first_ticker

    P, _, _, firms, ev = _ctx(cfg)
    c = cfg["comovement"]
    run = f"{c['encoder']}__flat__{c['aggregator']}"
    rk = pd.read_parquet(P.rankings / f"{run}.parquet")
    k = int(c.get("k", 10))
    cik2f = dict(zip(firms["cik"], firms["fidx"]))
    by_q = rk.sort_values(["query_cik", "rank"]).groupby("query_cik")["peer_fidx"].apply(list)
    q = [cik2f[c_] for c_ in by_q.index]
    # queries + their peers + same-SIC3 firms (baseline b) + a random pool (baseline c)
    sic3 = firms["sic"].fillna(-10).astype(int) // 10
    q_sic3 = set(sic3.iloc[q])
    rng = np.random.default_rng(cfg["seed"])
    need = (set(q) | {p for lst in by_q for p in lst[: 3 * k]} | set(np.nonzero(sic3.isin(q_sic3).values)[0])
            | set(rng.choice(len(firms), min(len(firms), int(c.get("random_pool", 800))), replace=False)))
    tick = firms["tickers"].map(first_ticker)
    tickers = sorted({tick.iloc[i] for i in need if isinstance(tick.iloc[i], str) and tick.iloc[i]})
    log.info("downloading weekly prices for %d tickers", len(tickers))
    rets = download_weekly_returns(tickers, c["start"], c["end"])
    met = comovement(q, by_q.values, firms, rets, k=k, seed=cfg["seed"])
    Tracker(cfg, P.results).log("comovement", run, {"encoder": c["encoder"], "aggregator": c["aggregator"],
                                                    "start": c["start"], "end": c["end"]}, met)


# ======================================================================= engine for serving
def load_engine(cfg: dict, with_encoder: bool = True, with_texts: bool = True) -> PeerSearchEngine:
    from peersearch.index.faiss_index import load_index

    P = Paths(cfg)
    sv, s = cfg["serve"], cfg["search"]
    meta = pd.read_parquet(P.chunks, columns=["fidx", "year"])
    firms = pd.read_parquet(P.firms)
    X = _load_emb(P, sv["encoder"])
    path = P.index_file(sv["encoder"], sv["index"])
    if path.exists():
        index = load_index(path)
        set_params(index, (find(cfg["indexes"], sv["index"]).get("params") or {}))
    else:
        log.warning("%s not found, serving with exact Flat index", path)
        index = faiss.IndexFlatIP(X.shape[1])
        index.add(X)
    enc = None
    if with_encoder:
        try:
            enc = build_encoder(find(cfg["encoders"], sv.get("query_encoder", sv["encoder"])), P.models,
                                cfg["encoders"], load=True)
        except Exception as e:  # noqa: BLE001
            log.warning("text queries disabled, encoder failed to load: %s", e)
    texts = _texts(P) if with_texts else None
    ch = cfg["chunking"]
    return PeerSearchEngine(X, meta["fidx"].values, meta["year"].values, firms, index, enc, texts,
                            kc=int(s["kc"]), max_query_chunks=int(s["max_query_chunks"]), alpha=float(s["alpha"]),
                            chunk_words=ch["words_per_chunk"], chunk_overlap=ch["overlap"])
