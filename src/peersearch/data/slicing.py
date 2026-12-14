"""Stratified slice of the corpus to a target number of chunks + representativeness report.

We sample whole filings (never cut a filing), stratified by (year, SIC division), with
proportional allocation of *chunks*. Then we show the slice preserves the original variance:
stratum shares (total-variation distance), SIC-2 coverage, and KS statistics on the length
distributions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def stratified_slice(filings: pd.DataFrame, target_chunks: int, strata: list[str], seed: int) -> pd.DataFrame:
    total = int(filings["n_chunks"].sum())
    if total <= target_chunks:
        return filings.copy()
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in filings.groupby(strata, sort=True):
        quota = target_chunks * g["n_chunks"].sum() / total
        g = g.iloc[rng.permutation(len(g))]
        cum = g["n_chunks"].cumsum().values
        n_take = int(np.searchsorted(cum, quota) + 1)
        keep.append(g.iloc[: min(n_take, len(g))])
    return pd.concat(keep).sort_values(["year", "cik"]).reset_index(drop=True)


def _shares(df: pd.DataFrame, col: str, weight: str = "n_chunks") -> pd.Series:
    s = df.groupby(col)[weight].sum()
    return s / s.sum()


def representativeness_report(full: pd.DataFrame, sl: pd.DataFrame, strata: list[str]) -> dict:
    rep: dict = {
        "full": {"filings": len(full), "firms": int(full["cik"].nunique()), "chunks": int(full["n_chunks"].sum())},
        "slice": {"filings": len(sl), "firms": int(sl["cik"].nunique()), "chunks": int(sl["n_chunks"].sum())},
    }
    for col in strata + ["sic2"]:
        a, b = _shares(full, col), _shares(sl, col)
        idx = a.index.union(b.index)
        a, b = a.reindex(idx, fill_value=0), b.reindex(idx, fill_value=0)
        rep[f"tv_distance_{col}"] = float(0.5 * np.abs(a - b).sum())
        if col != "sic2":
            rep[f"shares_{col}"] = {str(k): [round(float(a[k]), 4), round(float(b[k]), 4)] for k in idx}
    rep["sic2_coverage"] = [int(sl["sic2"].nunique()), int(full["sic2"].nunique())]
    rep["sic4_coverage"] = [int(sl["sic"].nunique()), int(full["sic"].nunique())]
    for col in ["n_words", "n_chunks"]:
        ks = stats.ks_2samp(full[col].values, sl[col].values)
        rep[f"ks_{col}"] = {"stat": float(ks.statistic), "pvalue": float(ks.pvalue)}
        rep[f"mean_{col}"] = [float(full[col].mean()), float(sl[col].mean())]
    return rep
