"""Latency / throughput / hardware measurements."""

from __future__ import annotations

import os
import platform
import resource
import sys
import time

import faiss
import numpy as np


def hardware_info() -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "faiss": faiss.__version__,
    }
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        try:
            info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
        except (ValueError, OSError, AttributeError):
            pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["accelerator"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
    except ImportError:
        info["accelerator"] = "cpu (no torch)"
    return info


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10  # bytes on macOS, KiB on Linux


def single_query_latency(index, Q: np.ndarray, k: int, n: int = 300) -> dict:
    """Online scenario: one query at a time, one thread."""
    prev = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        Q = np.ascontiguousarray(Q[:n])
        index.search(Q[:5], k)  # warm-up
        ts = []
        for i in range(len(Q)):
            t = time.perf_counter()
            index.search(Q[i : i + 1], k)
            ts.append((time.perf_counter() - t) * 1e3)
    finally:
        faiss.omp_set_num_threads(prev)
    ts = np.array(ts)
    return {"latency_p50_ms": float(np.percentile(ts, 50)), "latency_p95_ms": float(np.percentile(ts, 95))}


def batch_qps(index, Q: np.ndarray, k: int):
    """Offline scenario: all queries in one batch, all threads."""
    t = time.perf_counter()
    D, I = index.search(np.ascontiguousarray(Q), k)
    dt = time.perf_counter() - t
    return D, I, {"batch_qps": float(len(Q) / dt), "batch_search_s": float(dt)}
