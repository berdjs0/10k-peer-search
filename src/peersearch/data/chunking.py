"""Split Item 1 texts into overlapping word windows (the objects of our vector database)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def n_chunks(n_words: int, size: int, overlap: int, min_words: int, max_chunks: int | None) -> int:
    if n_words < min_words:
        return 0
    step = size - overlap
    n = (n_words - min_words) // step + 1
    return min(n, max_chunks) if max_chunks else n


def chunk_text(text: str, size: int, overlap: int, min_words: int, max_chunks: int | None) -> list[str]:
    words = text.split(" ")
    k = n_chunks(len(words), size, overlap, min_words, max_chunks)
    step = size - overlap
    return [" ".join(words[i * step : i * step + size]) for i in range(k)]


def chunk_filings(filings: pd.DataFrame, size: int, overlap: int, min_words: int, max_chunks: int | None) -> pd.DataFrame:
    ciks, years, nos, texts = [], [], [], []
    for cik, year, text in zip(filings["cik"].values, filings["year"].values, filings["text"].values):
        parts = chunk_text(text, size, overlap, min_words, max_chunks)
        ciks.extend([cik] * len(parts))
        years.extend([year] * len(parts))
        nos.extend(range(len(parts)))
        texts.extend(parts)
    df = pd.DataFrame(
        {
            "cik": np.asarray(ciks, dtype="int64"),
            "year": np.asarray(years, dtype="int64"),
            "chunk_no": np.asarray(nos, dtype="int32"),
            "text": texts,
        }
    )
    df.insert(0, "chunk_id", np.arange(len(df), dtype="int64"))
    df["n_words"] = df["text"].str.count(" ") + 1
    return df
