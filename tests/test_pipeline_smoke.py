"""End-to-end on the synthetic corpus: prepare -> embed -> eval -> report -> API."""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from peersearch import pipeline as pl
from peersearch.config import Paths, load_config


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    c = load_config("configs/smoke.yaml", {"paths": {"data_dir": str(d)},
                                           "data": {"synthetic": {"n_firms": 200}},
                                           "slice": {"target_chunks": 4000}, "eval": {"n_queries": 60}})
    c["indexes"] = [i for i in c["indexes"] if i["name"] in ("flat", "hnsw32", "ivf")]
    pl.prepare(c)
    pl.embed(c)
    pl.analyze(c)
    pl.evaluate_encoders(c)
    pl.evaluate_indexes(c)
    return c


def test_slice_and_report(cfg, tmp_path):
    P = Paths(cfg)
    rep = json.loads(P.slice_report.read_text())
    assert 3500 <= rep["slice"]["chunks"] <= 4600
    assert rep["tv_distance_sic_division"] < 0.05
    from peersearch.report import build_report

    out = build_report(cfg, str(tmp_path / "RESULTS.md"))
    assert "Encoders" in out.read_text()


def test_beats_random(cfg):
    df = pd.read_json(Paths(cfg).results / "encoders.jsonl", lines=True)
    rnd = df[df["run"] == "random"]["ndcg@10"].iloc[0]
    best = df[df["run"] != "random"]["ndcg@10"].max()
    assert best > rnd + 0.3


def test_ann_recall(cfg):
    df = pd.read_json(Paths(cfg).results / "indexes.jsonl", lines=True)
    assert df[df["param.index"] == "flat"]["recall@10"].min() > 0.999
    assert df[df["param.index"] == "hnsw32"]["recall@10"].max() > 0.9


def test_api(cfg):
    from peersearch.api.app import create_app

    eng = pl.load_engine(cfg)
    with TestClient(create_app(engine=eng)) as client:
        h = client.get("/health").json()
        assert h["status"] == "ok" and h["text_queries"]
        cik = int(eng.firms["cik"].iloc[0])
        r = client.get(f"/firms/{cik}/peers", params={"k": 5}).json()
        assert len(r["peers"]) == 5 and all(p["cik"] != cik for p in r["peers"])
        assert "evidence" in r["peers"][0]
        txt = " ".join(eng.texts[0].split()[:60])
        r = client.post("/search", json={"text": txt, "k": 3}).json()
        assert len(r["firms"]) == 3
        assert client.get("/firms/999999999/peers").status_code == 404
        assert client.get("/firms/lookup", params={"name": "Synthetic"}).json()
