"""Paired significance tests on per-query metrics (implemented by hand, except Wilcoxon)."""

from __future__ import annotations

import numpy as np
from scipy import stats


def paired_permutation(a, b, n_perm: int = 10_000, seed: int = 0) -> float:
    """Two-sided paired randomisation (sign-flip) test of mean(a - b) = 0."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(axis=1)
    return float((np.sum(np.abs(null) >= abs(d.mean()) - 1e-12) + 1) / (n_perm + 1))


def bootstrap_ci(a, b, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def wilcoxon_p(a, b) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="zsplit").pvalue)


def compare(a, b, seed: int = 0) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    lo, hi = bootstrap_ci(a, b, seed=seed)
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float((a - b).mean()),
            "ci95_lo": lo, "ci95_hi": hi, "p_permutation": paired_permutation(a, b, seed=seed),
            "p_wilcoxon": wilcoxon_p(a, b), "n_queries": int(len(a)),
            "wins": int((a > b).sum()), "losses": int((a < b).sum()), "ties": int((a == b).sum())}
