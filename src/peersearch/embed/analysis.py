"""Analytics of generated vectors, used to justify shrinking (PCA dims, PQ code size)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def analyze_vectors(x: np.ndarray, seed: int = 0, n_pairs: int = 200_000) -> dict:
    rng = np.random.default_rng(seed)
    n, d = x.shape
    i, j = rng.integers(0, n, n_pairs), rng.integers(0, n, n_pairs)
    cos = np.einsum("ij,ij->i", x[i], x[j])
    xc = x - x.mean(0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    lam = s**2
    cum = np.cumsum(lam) / lam.sum()

    def dims_for(p):
        return int(np.searchsorted(cum, p) + 1)

    return {
        "n": int(n),
        "dim": int(d),
        "anisotropy_mean_cos": float(cos.mean()),
        "random_cos_std": float(cos.std()),
        "mean_vector_norm": float(np.linalg.norm(x.mean(0))),
        "participation_ratio": float(lam.sum() ** 2 / (lam**2).sum()),
        "dims_for_80pct_var": dims_for(0.80),
        "dims_for_90pct_var": dims_for(0.90),
        "dims_for_95pct_var": dims_for(0.95),
        "dims_for_99pct_var": dims_for(0.99),
        "top1_component_share": float(lam[0] / lam.sum()),
        "cum_explained": [float(c) for c in cum],
        "dim_std_min_max": [float(x.std(0).min()), float(x.std(0).max())],
    }


def plot_cumvar(analyses: dict[str, dict], out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, a in analyses.items():
        ax.plot(np.arange(1, len(a["cum_explained"]) + 1), a["cum_explained"], label=f"{name} (d={a['dim']})")
    for p in (0.9, 0.95):
        ax.axhline(p, ls=":", c="grey", lw=0.8)
    ax.set_xlabel("number of principal components")
    ax.set_ylabel("cumulative explained variance")
    ax.set_xscale("log")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
