import numpy as np

from peersearch.data.chunking import chunk_text, n_chunks
from peersearch.data.sec_meta import sic_division
from peersearch.eval.metrics import SICRelevance, gains, recall_vs_exact
from peersearch.index.faiss_index import build_index, resolve_factory
from peersearch.search.aggregate import aggregate


def test_chunk_count_matches_estimate():
    for n in [10, 39, 40, 41, 159, 160, 161, 500, 1234]:
        text = " ".join(f"w{i}" for i in range(n))
        assert len(chunk_text(text, 160, 32, 40, None)) == n_chunks(n, 160, 32, 40, None)
    assert n_chunks(20_000, 160, 32, 40, 120) == 120


def test_chunks_overlap():
    text = " ".join(str(i) for i in range(300))
    c = chunk_text(text, 160, 32, 40, None)
    assert c[0].split()[-32:] == c[1].split()[:32]


def test_sic_division():
    assert sic_division(7372) == "I" and sic_division(2834) == "D" and sic_division(6022) == "H"


def test_gains():
    assert list(gains(7372, np.array([7372, 7371, 7311, 2834, -1]))) == [3, 2, 1, 0, 0]


def test_ndcg_perfect_and_random():
    sic = np.array([7372, 7372, 7372, 7371, 2834, 2834])
    rel = SICRelevance(sic)
    perfect = rel.query_metrics(0, np.array([1, 2, 3, 4, 5]), k=4)
    assert abs(perfect["ndcg@4"] - 1.0) < 1e-9
    worst = rel.query_metrics(0, np.array([4, 5, 3, 1]), k=2)
    assert worst["ndcg@2"] == 0.0


def test_aggregate_chamfer_prefers_consistent_firm():
    # 2 query chunks; firm 1 matched by both, firm 2 matched once with higher sim
    chunk_firm = np.array([0, 1, 1, 2, 3])
    I = np.array([[1, 3, 4], [2, 4, 3]])
    D = np.array([[0.80, 0.90, 0.10], [0.80, 0.20, 0.10]], dtype=np.float32)
    ids, _ = aggregate(D, I, chunk_firm, "chamfer", exclude_firm=0, k=3)
    assert ids[0] == 1
    ids, _ = aggregate(D, I, chunk_firm, "vote", exclude_firm=1, k=3)
    assert 1 not in ids


def test_faiss_factory_and_recall():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4000, 32)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    assert resolve_factory("IVF{nlist},PQ{pq_m}", 32, 4000, 4000) == "IVF64,PQ4"  # capped: 39 training points per list
    flat, _ = build_index({"factory": "Flat"}, x)
    hnsw, _ = build_index({"factory": "HNSW16", "params": {"efSearch": 128}}, x)
    _, ie = flat.search(x[:50], 10)
    _, ia = hnsw.search(x[:50], 10)
    assert recall_vs_exact(ia, ie, 10) > 0.9
