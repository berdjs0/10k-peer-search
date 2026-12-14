"""Synthetic 10-K-like corpus with a known SIC hierarchy. Used for tests, CI and smoke runs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic(n_firms: int = 400, years=(2019, 2020), seed: int = 0, words=(250, 1500)):
    rng = np.random.default_rng(seed)
    majors = [28, 35, 36, 49, 60, 73]  # 2-digit groups from different divisions
    sics = [m * 100 + a * 10 + b for m in majors for a in (1, 3, 7) for b in (0, 2)]

    def vocab(prefix, n):
        return [f"{prefix}{i}" for i in range(n)]

    generic = vocab("gen", 300)
    v2 = {m: vocab(f"m{m}x", 60) for m in majors}
    v3 = {s // 10: vocab(f"g{s // 10}x", 40) for s in sics}
    v4 = {s: vocab(f"s{s}x", 30) for s in sics}

    filings, firms = [], []
    for i in range(n_firms):
        cik = 100000 + i
        sic = int(rng.choice(sics))
        own = vocab(f"f{cik}x", 15)
        firms.append(
            {
                "cik": cik,
                "name": f"Synthetic Corp {i}",
                "sic": sic,
                "sic_description": f"Industry {sic}",
                "tickers": f"SYN{i}",
                "exchanges": "NYSE",
            }
        )
        for y in years:
            n = int(rng.integers(*words))
            pools = [generic, v2[sic // 100], v3[sic // 10], v4[sic], own]
            probs = np.array([0.62, 0.14, 0.09, 0.06, 0.09])
            which = rng.choice(len(pools), size=n, p=probs)
            toks = [pools[w][rng.integers(len(pools[w]))] for w in which]
            filings.append({"filename": f"{cik}_{y}.txt", "cik": cik, "year": y, "text": " ".join(toks), "n_words": n})
    return pd.DataFrame(filings), pd.DataFrame(firms)
