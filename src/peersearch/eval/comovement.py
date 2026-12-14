"""External validation: do text-based peers co-move in the stock market?

For each query firm with a ticker we compute weekly-return correlations with
  (a) its top-k text peers, (b) k random firms from the same SIC-3 group, (c) k random firms.
If text peers capture real economic similarity, (a) should beat (c) and approach or beat (b).
Prices: yfinance, weekly adjusted close over the year(s) after the filings.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def first_ticker(t) -> str | None:
    if not isinstance(t, str) or not t:
        return None
    return t.split(",")[0].strip().replace(".", "-") or None


def download_weekly_returns(tickers: list[str], start: str, end: str, batch: int = 200) -> pd.DataFrame:
    import yfinance as yf

    frames = []
    for i in range(0, len(tickers), batch):
        part = tickers[i : i + batch]
        px = yf.download(part, start=start, end=end, interval="1wk", auto_adjust=True, progress=False,
                         threads=True)["Close"]
        if isinstance(px, pd.Series):
            px = px.to_frame(part[0])
        frames.append(px)
        log.info("prices: %d/%d tickers", min(i + batch, len(tickers)), len(tickers))
    px = pd.concat(frames, axis=1)
    return px.pct_change(fill_method=None).iloc[1:]


def comovement(q_fidxs, rankings, firms: pd.DataFrame, rets: pd.DataFrame, k: int = 10,
               min_weeks: int = 40, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    tick = firms["tickers"].map(first_ticker).values
    sic3 = (firms["sic"].fillna(-10).astype(int) // 10).values
    have = np.array([isinstance(t, str) and t in rets.columns for t in tick])
    pool = np.nonzero(have)[0]

    def corr(a, b):
        x, y = rets[tick[a]], rets[tick[b]]
        m = x.notna() & y.notna()
        return float(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() >= min_weeks else np.nan

    res = {"text_peers": [], "same_sic3_random": [], "random": []}
    for q, r in zip(q_fidxs, rankings):
        if not have[q]:
            continue
        peers = [p for p in r if have[p]][:k]
        same = np.setdiff1d(pool[sic3[pool] == sic3[q]], [q])
        rnd = np.setdiff1d(pool, [q])
        res["text_peers"].append(np.nanmean([corr(q, p) for p in peers]) if peers else np.nan)
        if len(same):
            res["same_sic3_random"].append(np.nanmean([corr(q, p) for p in rng.choice(same, min(k, len(same)), replace=False)]))
        res["random"].append(np.nanmean([corr(q, p) for p in rng.choice(rnd, k, replace=False)]))
    out = {f"corr_{k_}": float(np.nanmean(v)) for k_, v in res.items()}
    out["n_queries_with_prices"] = len(res["text_peers"])
    return out
