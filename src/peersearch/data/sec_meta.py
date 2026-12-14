"""Firm metadata (name, SIC code, tickers) from the SEC submissions API.

https://data.sec.gov/submissions/CIK##########.json — free, requires a descriptive
User-Agent ("Name email"), fair-use limit 10 requests/second. Results are cached in a
jsonl file, so the stage is resumable.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)
URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

DIVISIONS = [  # SEC SIC divisions: (lo, hi, code, name) on 2-digit major group
    (1, 9, "A", "Agriculture, Forestry, Fishing"),
    (10, 14, "B", "Mining"),
    (15, 17, "C", "Construction"),
    (20, 39, "D", "Manufacturing"),
    (40, 49, "E", "Transportation, Communications, Utilities"),
    (50, 51, "F", "Wholesale Trade"),
    (52, 59, "G", "Retail Trade"),
    (60, 67, "H", "Finance, Insurance, Real Estate"),
    (70, 89, "I", "Services"),
    (91, 99, "J", "Public Administration"),
]


def sic_division(sic) -> str:
    if sic is None or pd.isna(sic):
        return "?"
    major = int(sic) // 100
    for lo, hi, code, _ in DIVISIONS:
        if lo <= major <= hi:
            return code
    return "?"


class _RateLimiter:
    def __init__(self, rate: float):
        self.interval = 1.0 / rate
        self.lock = threading.Lock()
        self.next_t = time.monotonic()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_t)
            self.next_t = t + self.interval
        time.sleep(max(0.0, t - now))


def _parse(cik: int, js: dict | None) -> dict:
    if js is None:
        return {"cik": cik, "name": None, "sic": None, "sic_description": None, "tickers": "", "exchanges": ""}
    sic = js.get("sic")
    return {
        "cik": cik,
        "name": js.get("name"),
        "sic": int(sic) if sic not in (None, "") else None,
        "sic_description": js.get("sicDescription"),
        "tickers": ",".join(js.get("tickers") or []),
        "exchanges": ",".join([e for e in (js.get("exchanges") or []) if e]),
    }


def fetch_firm_meta(ciks, user_agent: str, cache_path: Path, rate: float = 8.0, workers: int = 4) -> pd.DataFrame:
    import requests

    if "@" not in user_agent:
        raise ValueError("SEC requires User-Agent like 'Name your@email.com' (data.sec_user_agent in config)")
    cache: dict[int, dict] = {}
    if cache_path.exists():
        with open(cache_path) as f:
            for line in f:
                r = json.loads(line)
                cache[int(r["cik"])] = r
    todo = [int(c) for c in ciks if int(c) not in cache]
    log.info("SEC meta: %d cached, %d to fetch (~%.0f min)", len(cache), len(todo), len(todo) / rate / 60)
    limiter = _RateLimiter(rate)
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
    wlock = threading.Lock()

    def job(cik: int):
        for attempt in range(4):
            limiter.wait()
            try:
                r = session.get(URL.format(cik=cik), timeout=20)
                if r.status_code == 404:
                    return _parse(cik, None)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                r.raise_for_status()
                return _parse(cik, r.json())
            except Exception as e:  # noqa: BLE001
                log.debug("cik %s attempt %s: %s", cik, attempt, e)
                time.sleep(2 ** attempt)
        return None

    done = 0
    with open(cache_path, "a") as out, ThreadPoolExecutor(workers) as ex:
        for rec in ex.map(job, todo):
            if rec is None:
                continue
            with wlock:
                out.write(json.dumps(rec) + "\n")
                cache[rec["cik"]] = rec
            done += 1
            if done % 500 == 0:
                log.info("SEC meta: %d/%d", done, len(todo))
    want = {int(c) for c in ciks}
    return pd.DataFrame([r for c, r in cache.items() if c in want])
