"""BM25, judged metrics, significance tests, and the judged/scale stages on the synthetic corpus."""

import numpy as np
import pandas as pd

from peersearch.eval.judged_metrics import ap_at_k, ndcg_at_k, rr_at_k
from peersearch.eval.stats import compare, paired_permutation
from peersearch.judged import convex, rrf
from peersearch.search.bm25 import BM25Index


def test_bm25_ranks_matching_doc_first():
    docs = ["grocery delivery couriers app", "oil drilling offshore rigs", "grocery stores retail", "beer brewery craft"]
    bm = BM25Index(min_df=1).fit(docs)
    s = bm.score("online grocery delivery")
    assert s.argmax() == 0 and s[1] == 0
    assert bm.score("zzz unknown").sum() == 0


def test_judged_metrics():
    assert ndcg_at_k([2, 1, 0], [2, 1, 0], 3) == 1.0
    assert ndcg_at_k([0, 0, 0], [2], 3) == 0.0
    assert abs(ap_at_k([1, 0, 1], [1, 1], 3) - (1 + 2 / 3) / 2) < 1e-9
    assert rr_at_k([0, 0, 2], 3) == 1 / 3


def test_significance():
    a = np.array([0.5, 0.6, 0.7, 0.8] * 10)
    assert paired_permutation(a, a) == 1.0
    assert paired_permutation(a + 0.2, a) < 0.01
    r = compare(a + 0.1, a)
    assert r["ci95_lo"] > 0 and r["wins"] == 40


def test_fusion():
    assert list(rrf([np.array([1, 2, 3]), np.array([3, 2, 1])], 60, 3))[:1] in ([2], [1], [3])
    s1, s2 = np.array([0.0, 3, 2, 1]), np.array([0.0, 0.1, 0.9, 0.5])
    top = convex([s1, s2], [np.array([1, 2, 3]), np.array([2, 3, 1])], n=3)
    assert top[0] == 2


def test_judged_and_scale_stages(tmp_path):
    from peersearch import judged, pipeline, scale
    from peersearch.config import Paths, load_config

    c = load_config("configs/smoke.yaml", {"paths": {"data_dir": str(tmp_path)},
                                           "data": {"synthetic": {"n_firms": 150}},
                                           "slice": {"target_chunks": 3000}, "eval": {"n_queries": 40}})
    c["judged"].update({"queries": str(tmp_path / "q.txt"), "pool": str(tmp_path / "pool.csv"),
                        "qrels": str(tmp_path / "qrels.csv")})
    c["scale"]["sizes"] = [1000, 3000]
    pipeline.prepare(c)
    pipeline.embed(c)
    pipeline.evaluate_encoders(c)
    P = Paths(c)
    ch = pd.read_parquet(P.chunks)
    qs = [" ".join(t.split()[:12]) for t in ch["text"].iloc[[0, 500, 1000]]]
    (tmp_path / "q.txt").write_text("# test\n" + "\n".join(qs) + "\n")
    judged.judged_run(c)
    pool = pd.read_csv(tmp_path / "pool.csv")
    assert {"overview", "best_passage", "sic_description"} <= set(pool.columns)
    answers = iter(["2", "x", "1", "b", "0"] + ["1", "0"] * 400)
    judged.judge(c, input_fn=lambda _: next(answers), out=lambda *_: None)
    q = pd.read_csv(tmp_path / "qrels.csv").drop_duplicates(["qid", "cik"], keep="last")
    assert len(q) == len(pool)
    judged.judged_eval(c)
    res = pd.read_json(P.results / "judged.jsonl", lines=True)
    assert set(res["param.system"]) == set(judged.SYSTEMS)
    assert (P.results / "judged_tests.jsonl").exists()
    scale.scale_stage(c)
    sc = pd.read_json(P.results / "scale.jsonl", lines=True)
    assert sorted(sc["param.n_vectors"].unique()) == [1000, 3000]
    scale.significance_stage(c)
    assert (P.results / "sic_tests.jsonl").exists()
    from peersearch.report import build_report

    txt = build_report(c, str(tmp_path / "R.md")).read_text()
    assert "Human-judged" in txt and "Scaling" in txt and "Projected index memory" in txt
