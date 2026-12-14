"""FAISS index factory, training, parameter setting, persistence.

Factory strings may contain placeholders:
  {nlist}  -> number of IVF lists, ~4*sqrt(N) rounded to a power of two (capped by training size)
  {pq_m}   -> number of PQ sub-quantizers, d/8 (8 dims per 8-bit code -> 4x..16x compression)
All indexes use inner product on L2-normalised vectors (= cosine similarity).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import faiss
import numpy as np


def auto_nlist(n: int, n_train: int) -> int:
    nl = 2 ** round(math.log2(max(16, 4 * math.sqrt(n))))
    while nl > 16 and n_train < 39 * nl:
        nl //= 2
    return int(nl)


def resolve_factory(factory: str, d: int, n: int, n_train: int, nlist: int | None = None) -> str:
    pq_m = max(1, d // 8)
    while d % pq_m:
        pq_m -= 1
    return factory.format(nlist=nlist or auto_nlist(n, n_train), pq_m=pq_m, d=d)


def _inner(index):
    idx = faiss.downcast_index(index)
    if isinstance(idx, faiss.IndexPreTransform):
        idx = faiss.downcast_index(idx.index)
    return idx


def set_params(index, params: dict | None):
    if not params:
        return
    ps = faiss.ParameterSpace()
    for k, v in params.items():
        if k == "efConstruction":
            continue
        ps.set_index_parameter(index, k, v)


def build_index(spec: dict, x: np.ndarray, seed: int = 42, train_size: int = 200_000):
    n, d = x.shape
    n_train = min(n, int(spec.get("train_size", train_size)))
    factory = resolve_factory(spec["factory"], d, n, n_train, spec.get("nlist"))
    index = faiss.index_factory(d, factory, faiss.METRIC_INNER_PRODUCT)
    params = dict(spec.get("params") or {})
    if "efConstruction" in params:
        inner = _inner(index)
        if hasattr(inner, "hnsw"):
            inner.hnsw.efConstruction = int(params["efConstruction"])
    t0 = time.perf_counter()
    if not index.is_trained:
        rng = np.random.default_rng(seed)
        sample = x[rng.choice(n, n_train, replace=False)] if n_train < n else x
        index.train(np.ascontiguousarray(sample))
    t1 = time.perf_counter()
    for i in range(0, n, 100_000):
        index.add(np.ascontiguousarray(x[i : i + 100_000]))
    t2 = time.perf_counter()
    set_params(index, params)
    return index, {"factory": factory, "train_s": t1 - t0, "add_s": t2 - t1, "build_s": t2 - t0}


def index_size_mb(index) -> float:
    return faiss.serialize_index(index).nbytes / 2**20


def save_index(index, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: Path):
    return faiss.read_index(str(path))


def sweep_points(spec: dict) -> list[dict]:
    """Default params + one point per value of each swept search-time parameter."""
    base = {k: v for k, v in (spec.get("params") or {}).items() if k != "efConstruction"}
    pts = [base]
    for k, vals in (spec.get("sweep") or {}).items():
        for v in vals:
            p = dict(base, **{k: v})
            if p not in pts:
                pts.append(p)
    return pts
