"""Loading Item 1 ("Business") sections of 10-K filings.

Primary source: EDGAR-CORPUS on HuggingFace (`eloukas/edgar-corpus`), one config per year,
columns: filename, cik, year, section_1, section_1A, ... We read only the columns we need
from the auto-converted parquet branch, so other (huge) sections are never loaded.
Fallbacks: the dataset loading script (`datasets<3`), or a local parquet/jsonl with columns
cik, year, text.
"""

from __future__ import annotations

import glob
import logging
import re

import pandas as pd
import pyarrow.parquet as pq

log = logging.getLogger(__name__)

HF_REPO = "eloukas/edgar-corpus"
_WS = re.compile(r"\s+")
_HEADER = re.compile(r"^\s*item\s*1\s*[.:\-—]?\s*(business)?\s*[.:\-—]?\s*", re.IGNORECASE)
_TOC = re.compile(r"table of contents", re.IGNORECASE)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = _TOC.sub(" ", text)
    t = _WS.sub(" ", t).strip()
    t = _HEADER.sub("", t)
    return t


def _load_year_parquet(year: int, text_col: str) -> pd.DataFrame:
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    pattern = f"datasets/{HF_REPO}@refs%2Fconvert%2Fparquet/year_{year}/**/*.parquet"
    files = sorted(fs.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no parquet files for year {year} at {pattern}")
    cols = ["filename", "cik", "year", text_col]
    parts = []
    for f in files:
        with fs.open(f, "rb") as fh:
            parts.append(pq.read_table(fh, columns=cols).to_pandas())
    log.info("year %s: %d files from parquet branch", year, len(files))
    return pd.concat(parts, ignore_index=True)


def _load_year_script(year: int, text_col: str) -> pd.DataFrame:
    from datasets import load_dataset

    ds = load_dataset(HF_REPO, f"year_{year}", split="train", trust_remote_code=True)
    ds = ds.select_columns(["filename", "cik", "year", text_col])
    return ds.to_pandas()


def load_edgar_item1(years: list[int], text_col: str = "section_1") -> pd.DataFrame:
    frames = []
    for y in years:
        try:
            df = _load_year_parquet(y, text_col)
        except Exception as e:  # noqa: BLE001
            log.warning("parquet branch failed for %s (%s); falling back to datasets script", y, e)
            df = _load_year_script(y, text_col)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).rename(columns={text_col: "text"})
    return _normalize(df)


def load_local(path_glob: str) -> pd.DataFrame:
    files = sorted(glob.glob(path_glob))
    if not files:
        raise FileNotFoundError(path_glob)
    parts = [pd.read_parquet(f) if f.endswith(".parquet") else pd.read_json(f, lines=True) for f in files]
    df = pd.concat(parts, ignore_index=True)
    if "filename" not in df:
        df["filename"] = df["cik"].astype(str) + "_" + df["year"].astype(str)
    return _normalize(df)


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["cik"] = pd.to_numeric(df["cik"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["cik", "year"])
    df["cik"] = df["cik"].astype("int64")
    df["year"] = df["year"].astype("int64")
    df["text"] = df["text"].map(clean_text)
    df["n_words"] = df["text"].str.count(" ") + 1
    df.loc[df["text"].str.len() == 0, "n_words"] = 0
    return df[["filename", "cik", "year", "text", "n_words"]]


def dedupe_filings(df: pd.DataFrame, min_words: int) -> pd.DataFrame:
    """One filing per (cik, year): keep the longest Item 1 (amendments/duplicates are dropped)."""
    df = df[df["n_words"] >= min_words]
    df = df.sort_values("n_words", ascending=False).drop_duplicates(["cik", "year"])
    return df.sort_values(["year", "cik"]).reset_index(drop=True)
