"""FastAPI service.

GET  /health
GET  /firms/lookup?name=apple          -> CIKs by company-name substring
GET  /firms/{cik}/peers?k=10&method=chamfer
POST /search {"text": "...", "k": 10}  -> firms whose business matches a free-text description
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from peersearch.config import load_config

METHODS = ("chamfer", "vote", "centroid")


class TextQuery(BaseModel):
    text: str = Field(..., min_length=3, max_length=20_000)
    k: int = Field(10, ge=1, le=100)
    method: str = "chamfer"


def create_app(cfg: dict | None = None, engine=None) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if engine is not None:
            state["engine"] = engine
        else:
            from peersearch.pipeline import load_engine

            c = cfg or load_config(os.environ.get("PEERSEARCH_CONFIG", "configs/default.yaml"))
            state["engine"] = load_engine(c)
        yield

    app = FastAPI(title="10-K Peer Search", version="0.1.0", lifespan=lifespan)

    def eng():
        return state["engine"]

    def check(method):
        if method not in METHODS:
            raise HTTPException(422, f"method must be one of {METHODS}")

    @app.get("/health")
    def health():
        e = eng()
        return {"status": "ok", "chunks": int(e.emb.shape[0]), "firms": len(e.firms), "dim": int(e.emb.shape[1]),
                "text_queries": e.encoder is not None}

    @app.get("/firms/lookup")
    def lookup(name: str = Query(..., min_length=2), limit: int = 10):
        f = eng().firms
        m = f[f["name"].fillna("").str.contains(name, case=False, regex=False)].head(limit)
        return [{"cik": int(r.cik), "name": r.name, "sic": None if r.sic != r.sic else int(r.sic),
                 "tickers": r.tickers} for r in m.itertuples()]

    @app.get("/firms/{cik}/peers")
    def peers(cik: int, k: int = Query(10, ge=1, le=100), method: str = "chamfer"):
        check(method)
        t = time.perf_counter()
        try:
            res = eng().search_firm(cik, k, method)
        except KeyError:
            raise HTTPException(404, f"CIK {cik} not in index") from None
        return {"query_cik": cik, "method": method, "latency_ms": round((time.perf_counter() - t) * 1e3, 2),
                "peers": res}

    @app.post("/search")
    def search(q: TextQuery):
        check(q.method)
        if eng().encoder is None:
            raise HTTPException(503, "encoder not loaded; text search unavailable")
        t = time.perf_counter()
        res = eng().search_text(q.text, q.k, q.method)
        return {"method": q.method, "latency_ms": round((time.perf_counter() - t) * 1e3, 2), "firms": res}

    return app


app = create_app()
