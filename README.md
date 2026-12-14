# 10-K Peer Search

**Find a company's real competitors by what it actually does.** A vector search engine over
the *Item 1 — Business* sections of US annual reports (10-K, SEC EDGAR). Given a company
(or a free-text description like *"cloud software for restaurant ordering and delivery"*),
it returns the firms with the most similar business, with the passage that matched as
evidence.

Course project, *Deep Learning for Search*, HSE, Fall 2026.

```
GET /firms/{cik}/peers?k=10        POST /search {"text": "..."}
  -> [{cik, name, sic, tickers, score, evidence: {text, similarity}}, ...]
```

---

## Why this is needed (value proposition)

Industry codes (SIC/NAICS/GICS) are coarse, static and self-reported. One SIC code, 7372
"Prepackaged software", lumps together Microsoft, a video-game studio and a payroll SaaS
company. Text-based peer groups are known to explain stock co-movement, M&A and
competition better than SIC codes (Hoberg & Phillips, *Text-Based Network Industries*,
JPE 2016). This project is a fast, open, explainable version of that idea.

**Who might need this**

| user | job to be done |
|---|---|
| equity / credit analysts | build a comparables (comps) set for valuation in seconds, not hours |
| M&A, VC, corp-dev | screen acquisition targets and competitors described in plain English |
| quants / risk | peer groups for factor neutralisation, pairs trading, peer-based VaR / stress tests |
| B2B sales & market research | "show me every public company doing X" |

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline (batch)"]
    A[EDGAR-CORPUS<br/>10-K Item 1, 2018-2020] --> B[clean + dedupe<br/>1 filing per firm-year]
    S[SEC submissions API<br/>SIC, name, tickers] --> B
    B --> C[stratified slice<br/>year x SIC division]
    C --> D[chunker<br/>160 words, overlap 32<br/>≈600k chunks]
    D --> E[encoder<br/>LSA / MiniLM / BGE / PCA]
    E --> F[(embeddings<br/>float16 .npy)]
    F --> G[FAISS index<br/>Flat / HNSW / IVF / PQ]
    F --> H[firm centroids]
  end
  subgraph Online["Online (FastAPI)"]
    Q[query: CIK or text] --> QE[query chunks<br/>stored vectors or int8 encoder]
    QE --> K[kNN per chunk<br/>top-100]
    G --> K
    K --> AG[firm aggregation<br/>Chamfer / vote]
    H -.centroid baseline.-> AG
    AG --> R[top-k firms<br/>+ evidence passage]
  end
  subgraph Eval["Evaluation & tracking"]
    M1[SIC graded relevance<br/>nDCG@10, P@10, MRR]
    M2[ANN: recall vs exact,<br/>latency, memory]
    M3[stock-return<br/>co-movement]
    ML[(MLflow + jsonl)]
  end
  AG --> M1 & M3
  K --> M2
  M1 & M2 & M3 --> ML
```

**Core idea (own algorithm).** A 10-K business section is long (typically thousands of
words) and covers several business lines. One vector per firm blurs them. We index
**chunks**, query with the firm's chunks, and aggregate the neighbours back to firms with a
**one-sided Chamfer (MaxSim) similarity**:

$$
s(q, f) = \frac{1}{m}\sum_{i=1}^{m} \max_{c \in f} \cos(q_i, c)
$$

computed only over the retrieved top-$k_c$ hits (a missing firm in row $i$ gets that row's
$k_c$-th similarity, an upper bound). We compare it with similarity-weighted **voting** with
a size penalty $\sum \text{sim} / n_f^{\alpha}$ and with the **centroid** baseline (one mean
vector per firm).

## Key technologies and why

| component | choice | why |
|---|---|---|
| data | [EDGAR-CORPUS](https://huggingface.co/datasets/eloukas/edgar-corpus) + SEC submissions API | Item 1 already extracted from every 10-K; SIC codes free from SEC |
| lexical baseline | TF-IDF + truncated SVD (LSA, 256d) | strong, classic baseline for long domain documents; fitted on our corpus |
| neural encoders | `all-MiniLM-L6-v2` (384d, 22M params), `BAAI/bge-small-en-v1.5` (384d, 33M) | small, fast on a laptop (Apple MPS), good on semantic textual similarity |
| shrinking | PCA (384→128/64) from vector analytics; dynamic int8 quantisation of the query encoder | analytics show high anisotropy and low effective dimension → cheaper vectors |
| vector index | FAISS: Flat, HNSW, IVF-Flat, SQ8, IVF-PQ, OPQ+IVF-PQ, HNSW+SQ8 | the reference ANN library; every family behind one factory string, easy to sweep |
| tracking | MLflow + append-only jsonl | every run is a row; `RESULTS.md` is regenerated from logs |
| serving | FastAPI + Docker | typed API, OpenAPI docs at `/docs` |
| CI | GitHub Actions: ruff + pytest + full synthetic pipeline | the whole pipeline runs in CI on a synthetic corpus without downloads |

## Experimental pipeline and evaluation

**Dataset.** 10-K filings 2018–2020 → filings with an Item 1 of at least 200 words and a
known SIC code (blank-check shells, SIC 6770, excluded: they are boilerplate with no real
business) → **stratified slice by (year × SIC division) to ≥ 500k chunks**. The slice keeps
whole filings, and `slice_report.json` proves it preserves the original variance: total
variation distance of stratum shares, SIC-2/SIC-4 coverage, and KS tests on length
distributions.

**Validation set (query + relevance).** 1,000 firms from the latest year whose 4-digit
industry has at least 2 firms in the corpus. Graded relevance of a candidate firm: 3 for the
same SIC-4, 2 for the same SIC-3, 1 for the same SIC-2, 0 otherwise. The query firm itself is
excluded, including its filings from other years. **No labels are used for training**, so
SIC is a fair, if noisy, proxy. Its noise (one code per conglomerate, outdated codes) is
exactly what text search should improve on, so we add an **independent market check**:
weekly stock-return correlation of found peers in 2021–2022 (after the filings) vs. random
same-SIC-3 firms vs. random firms.

**Metrics.**
- search quality: nDCG@10 (exponential gains, corpus-wide ideal), P@10 at SIC-3/SIC-4, MRR, Hit@10, plus a random baseline
- ANN quality: recall@10 / recall@100 vs exact search on the same query chunks, peer-list overlap with exact
- performance: single-query latency p50/p95 (1 thread, online), batch QPS (offline), build time
- hardware: index size, bytes/vector, peak RSS, encoder throughput (chunks/s), encoder size

**Iterations.**

| | encoders | indexes |
|---|---|---|
| **1** | LSA-256 vs MiniLM; × {Chamfer, vote, centroid} | Flat (ground truth), HNSW32 (efSearch sweep), IVF-Flat (nprobe sweep) |
| **2** | BGE-small; MiniLM→PCA-128/64 (from vector analytics); int8 MiniLM as query encoder | SQ8, IVF-PQ, OPQ+IVF-PQ, HNSW+SQ8; all on full and PCA-reduced vectors |
| bonus | MiniLM fine-tuned contrastively on same-filing chunk pairs (`scripts/finetune.py`) | |

Results: **[docs/RESULTS.md](docs/RESULTS.md)** (generated by `make report`). Design
rationale: **[docs/design_doc.md](docs/design_doc.md)**.

## Which approach is more efficient and why

> Filled in from `docs/RESULTS.md` after the full run. The hypotheses we test:
> 1. Neural encoders beat LSA on nDCG@10, and chunk-level Chamfer beats the centroid,
>    because multi-segment firms get matched by their main line of business, not an average of all lines.
> 2. PCA-128 keeps most of the quality at 1/3 of the memory. Analytics show sentence-embedding
>    spaces are strongly anisotropic, so few directions carry most of the variance.
> 3. At about 600k vectors, HNSW gives the best recall/latency trade-off when RAM is not a concern,
>    while IVF-PQ is the memory-efficient option at a small recall cost. Final peer lists are
>    more robust to ANN errors than chunk recall, because aggregation over 16 query chunks averages
>    out the misses (see `peer_overlap@10_vs_exact`).

## Hardware requirements

| stage | measured on | requirement |
|---|---|---|
| development / full pipeline | MacBook Air M5, 16 GB (Apple MPS) | 16 GB RAM, ~15 GB disk for raw data and artifacts |
| embedding 600k chunks | see `chunks_per_s` in RESULTS | GPU/MPS recommended; CPU works but is several times slower |
| serving (HNSW, 384d fp32) | see `index_size_mb`, `latency_p50_ms` | ~1–2 GB RAM, 1 CPU core, no GPU; <10 ms per kNN query |
| serving (IVF-PQ, 384d) | | ~50–100 MB RAM |

Exact numbers are in `docs/RESULTS.md` §4 and §6 (generated by the pipeline).

## Quickstart

```bash
git clone https://github.com/<you>/10k-peer-search && cd 10k-peer-search
python -m venv .venv && source .venv/bin/activate
make install-dev                      # pip install -e ".[st,data,dev]"
make smoke                            # synthetic end-to-end run, ~1 min, no downloads
```

Full run (set your contact in `configs/default.yaml → data.sec_user_agent`, the SEC requires it):

```bash
make prepare        # EDGAR-CORPUS + SEC metadata + slice + chunking  (~30-40 min, mostly SEC API)
make iter1          # LSA, MiniLM; Flat/HNSW/IVF
make iter2          # BGE, PCA, int8; SQ8/IVF-PQ/OPQ
make report         # -> docs/RESULTS.md
make comovement     # optional market validation (yfinance)
make serve          # http://localhost:8000/docs
make mlflow-ui      # http://localhost:5000
```

Docker: `make docker && docker run -p 8000:8000 -v $(pwd)/data:/app/data peersearch`.

## Repository layout

```
configs/            default.yaml (full run), smoke.yaml (synthetic)
src/peersearch/
  data/             edgar.py, sec_meta.py, chunking.py, slicing.py, synthetic.py
  embed/            encoders.py (LSA, SBERT, PCA, int8), analysis.py (anisotropy, spectrum)
  index/            faiss_index.py (factory, training, sweeps)
  search/           aggregate.py (Chamfer / vote / centroid), engine.py
  eval/             metrics.py (SIC nDCG), benchmark.py, comovement.py
  pipeline.py       stages;  report.py  RESULTS.md;  cli.py;  api/app.py
scripts/finetune.py contrastive domain adaptation (optional)
docs/               design_doc.md, RESULTS.md
tests/              unit tests + end-to-end synthetic pipeline + API
```

## Limitations

- SIC is a noisy proxy for "real" peers. That is why we report the market co-movement check too.
- EDGAR-CORPUS ends in 2020. Newer filings need an EDGAR crawler (`data.source: local` accepts any parquet with `cik, year, text`).
- Tickers come from the current SEC file, so delisted firms drop out of the co-movement check (survivorship bias, noted in the results).
