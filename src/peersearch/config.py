from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict[str, Any]:
    """Load YAML config. Supports `extends: other.yaml` (relative to this file)."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = deep_update(load_config(path.parent / parent), cfg)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


class Paths:
    """All artifact locations derived from `paths.data_dir`."""

    def __init__(self, cfg: dict):
        self.root = Path(cfg["paths"]["data_dir"])
        self.raw = self.root / "raw"
        self.interim = self.root / "interim"
        self.emb = self.root / "embeddings"
        self.models = self.root / "models"
        self.indexes = self.root / "indexes"
        self.results = self.root / "results"
        self.rankings = self.results / "rankings"
        for p in [self.raw, self.interim, self.emb, self.models, self.indexes, self.results, self.rankings]:
            p.mkdir(parents=True, exist_ok=True)
        self.filings_all = self.interim / "filings_all.parquet"
        self.filings = self.interim / "filings.parquet"
        self.chunks = self.interim / "chunks.parquet"
        self.firms = self.interim / "firms.parquet"
        self.eval_firms = self.interim / "eval_firms.parquet"
        self.sec_cache = self.raw / "sec_submissions.jsonl"
        self.slice_report = self.results / "slice_report.json"

    def emb_file(self, name: str) -> Path:
        return self.emb / f"{name}.npy"

    def emb_meta(self, name: str) -> Path:
        return self.emb / f"{name}.json"

    def query_emb_file(self, name: str) -> Path:
        return self.emb / f"{name}.queries.npy"

    def index_file(self, encoder: str, index: str) -> Path:
        return self.indexes / f"{encoder}__{index}.faiss"


def select(specs: list[dict], iteration: int | None = None, only: list[str] | None = None) -> list[dict]:
    out = []
    for s in specs:
        if only and s["name"] not in only:
            continue
        if iteration is not None and int(s.get("iteration", 1)) != iteration:
            continue
        out.append(s)
    return out


def find(specs: list[dict], name: str) -> dict:
    for s in specs:
        if s["name"] == name:
            return s
    raise KeyError(f"spec '{name}' not found")
