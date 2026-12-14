"""Encoders: text -> L2-normalised float32 vectors (cosine similarity == inner product).

Types (config `encoders[].type`):
  tfidf_svd             classic LSA baseline (TF-IDF + truncated SVD), fitted on our corpus
  sentence_transformer  any SBERT-compatible HF model; options: quantize: int8, prefix, max_seq_length
  pca                   linear dimensionality reduction on top of another encoder's vectors
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import joblib
import numpy as np

log = logging.getLogger(__name__)


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def best_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class TfidfSVDEncoder:
    kind = "tfidf_svd"

    def __init__(self, spec: dict, model_dir: Path):
        self.spec, self.dir = spec, model_dir
        self.vec = self.svd = None
        self.dim = int(spec.get("dim", 256))

    def fit(self, texts: list[str], seed: int = 42):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(
            sublinear_tf=True,
            min_df=int(self.spec.get("min_df", 5)),
            max_df=float(self.spec.get("max_df", 0.5)),
            max_features=int(self.spec.get("max_features", 200_000)),
            stop_words="english",
            ngram_range=tuple(self.spec.get("ngram_range", (1, 2))),
            dtype=np.float32,
        )
        m = self.vec.fit_transform(texts)
        self.dim = min(self.dim, m.shape[1] - 1)
        self.svd = TruncatedSVD(self.dim, algorithm="randomized", n_iter=5, random_state=seed).fit(m)
        self.vec.stop_words_ = None  # large and useless at inference
        return self

    def encode(self, texts: list[str], batch_size: int = 8192, show_progress: bool = False) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            out.append(self.svd.transform(self.vec.transform(texts[i : i + batch_size])))
        return l2norm(np.vstack(out))

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vec": self.vec, "svd": self.svd}, self.dir / "tfidf_svd.joblib")

    def load(self):
        d = joblib.load(self.dir / "tfidf_svd.joblib")
        self.vec, self.svd = d["vec"], d["svd"]
        self.dim = self.svd.components_.shape[0]
        return self

    @property
    def size_mb(self) -> float:
        p = self.dir / "tfidf_svd.joblib"
        return p.stat().st_size / 2**20 if p.exists() else float("nan")

    @property
    def n_params(self) -> int:
        return int(self.svd.components_.size + len(self.vec.idf_))


class STEncoder:
    kind = "sentence_transformer"

    def __init__(self, spec: dict, model_dir: Path):
        import torch
        from sentence_transformers import SentenceTransformer

        self.spec, self.dir = spec, model_dir
        quant = spec.get("quantize")
        device = spec.get("device") or best_device()
        if quant:
            device = "cpu"  # dynamic int8 quantisation is CPU-only
        self.device = device
        self.model = SentenceTransformer(spec["model"], device=device)
        if spec.get("max_seq_length"):
            self.model.max_seq_length = int(spec["max_seq_length"])
        if quant == "int8":
            engines = torch.backends.quantized.supported_engines
            for eng in ("x86", "fbgemm", "qnnpack"):  # qnnpack on Apple Silicon / ARM
                if eng in engines:
                    torch.backends.quantized.engine = eng
                    break
            qd = getattr(torch.ao.quantization, "quantize_dynamic", None) or torch.quantization.quantize_dynamic
            self.model = qd(self.model, {torch.nn.Linear}, dtype=torch.qint8)
        self.prefix = spec.get("prefix", "")
        self.batch_size = int(spec.get("batch_size", 128))
        self.dim = self.model.get_sentence_embedding_dimension()

    def fit(self, texts, seed=42):
        return self

    def encode(self, texts: list[str], batch_size: int | None = None, show_progress: bool = True) -> np.ndarray:
        if self.prefix:
            texts = [self.prefix + t for t in texts]
        x = self.model.encode(
            list(texts),
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.asarray(x, dtype=np.float32)

    def save(self):
        pass

    def load(self):
        return self

    @property
    def size_mb(self) -> float:
        import torch

        buf = io.BytesIO()
        torch.save(self.model.state_dict(), buf)
        return buf.tell() / 2**20

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))


class PCAEncoder:
    """Shrinks another encoder's vectors: x -> normalize((x - mu) W^T [/ sqrt(lambda)])."""

    kind = "pca"

    def __init__(self, spec: dict, model_dir: Path, base=None):
        self.spec, self.dir, self.base = spec, model_dir, base
        self.dim = int(spec["dim"])
        self.whiten = bool(spec.get("whiten", False))
        self.mean = self.components = self.scale = None

    def fit_vectors(self, x: np.ndarray):
        self.mean = x.mean(0, keepdims=True).astype(np.float32)
        _, s, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        self.components = vt[: self.dim].astype(np.float32)
        lam = (s[: self.dim] ** 2) / (len(x) - 1)
        self.scale = (1.0 / np.sqrt(lam + 1e-8)).astype(np.float32) if self.whiten else None
        self.explained = float((s[: self.dim] ** 2).sum() / (s**2).sum())
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) @ self.components.T
        if self.scale is not None:
            z = z * self.scale
        return l2norm(z)

    def encode(self, texts, batch_size=None, show_progress=False):
        return self.transform(self.base.encode(texts, show_progress=show_progress))

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        np.savez(self.dir / "pca.npz", mean=self.mean, components=self.components,
                 scale=self.scale if self.scale is not None else np.array([]))

    def load(self):
        d = np.load(self.dir / "pca.npz")
        self.mean, self.components = d["mean"], d["components"]
        self.scale = d["scale"] if d["scale"].size else None
        return self

    @property
    def size_mb(self) -> float:
        return (self.base.size_mb if self.base else 0.0) + self.components.nbytes / 2**20

    @property
    def n_params(self) -> int:
        return (self.base.n_params if self.base else 0) + int(self.components.size)


def build_encoder(spec: dict, models_dir: Path, all_specs: list[dict] | None = None, load: bool = False):
    t = spec["type"]
    d = models_dir / spec["name"]
    if t == "tfidf_svd":
        enc = TfidfSVDEncoder(spec, d)
    elif t == "sentence_transformer":
        enc = STEncoder(spec, d)
    elif t == "pca":
        from peersearch.config import find

        base = build_encoder(find(all_specs, spec["base"]), models_dir, all_specs, load=True) if load else None
        enc = PCAEncoder(spec, d, base)
    else:
        raise ValueError(f"unknown encoder type {t}")
    return enc.load() if load else enc
