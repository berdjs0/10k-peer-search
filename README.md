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

**Human-judged set (graded 0–2).** In addition to the automatic SIC labels, there are
[20 free-text queries](judged/queries.txt) such as *"online grocery delivery platform with couriers"*.
For each query the top-10 firms of every system are pooled and judged blind with the labels
0 / 1 / 2 by a [written rule](judged/judging_rule.md); the labels are in [judged/qrels.csv](judged/qrels.csv).
On this set we compare BM25 (baseline, implemented by hand), dense retrieval, the dense centroid,
two fusions (RRF and convex combination) and the final system on the production ANN index,
with nDCG@10, MAP@10, MRR@10 and P@10 computed by hand, plus paired significance tests
(sign-flip permutation test, Wilcoxon, bootstrap CI).

**Metrics.**
- search quality: nDCG@10 (exponential gains, corpus-wide ideal), P@10 at SIC-3/SIC-4, MRR, Hit@10, plus a random baseline
- ANN quality: recall@10 / recall@100 vs exact search on the same query chunks, peer-list overlap with exact
- performance: single-query latency p50/p95 (1 thread, online), batch QPS (offline), build time
- hardware: index size, bytes/vector, peak RSS, encoder throughput (chunks/s), encoder size

**Iterations.**

| | encoders | indexes |
|---|---|---|
| **1** | LSA-256 vs MiniLM; × {Chamfer, vote, centroid} | Flat (ground truth), HNSW32 (efSearch sweep), IVF-Flat (nprobe sweep) |
| **2** | BGE-small; MiniLM→PCA-128/64 (from vector analytics); int8 MiniLM query encoder (tried, see hardware) | SQ8, IVF-PQ, OPQ+IVF-PQ, HNSW+SQ8; all on full and PCA-reduced vectors |
| bonus | MiniLM fine-tuned contrastively on same-filing chunk pairs (`scripts/finetune.py`) | |

Results: **[docs/RESULTS.md](docs/RESULTS.md)** (generated by `make report`). Design
rationale: **[docs/design_doc.md](docs/design_doc.md)**.

## Key results

Full run: **600,674 chunks** from 12,149 10-K filings (6,079 firms, 2018–2020), 1,000 query
firms, MacBook Air M5 16 GB. All numbers are in [docs/RESULTS.md](docs/RESULTS.md).

**Search quality** (exact search; random baseline nDCG@10 = 0.031):

| encoder | dim | best aggregation | nDCG@10 | P@10 (SIC-3) | Hit@10 (SIC-4) | encode, chunks/s (MPS) |
|---|---|---|---|---|---|---|
| LSA (TF-IDF+SVD) | 256 | centroid | 0.435 | 0.468 | 0.687 | 16,286 |
| MiniLM-L6 | 384 | centroid | 0.443 | 0.466 | 0.704 | 248 |
| BGE-small | 384 | centroid | 0.440 | 0.461 | 0.689 | 163 |
| **MiniLM → PCA-128** | **128** | **centroid** | **0.448** | **0.474** | 0.717 | 248 |
| MiniLM → PCA-64 | 64 | centroid | 0.440 | 0.465 | 0.713 | 248 |
| MiniLM → PCA-128 | 128 | vote (chunks) | 0.435 | 0.452 | **0.740** | 248 |

**Chunk index** (MiniLM vectors; firm aggregation = Chamfer; latency = one kNN query, 1 thread):

| index | dim | recall@10 | latency p50 | index size | bytes/vector | firm nDCG@10 |
|---|---|---|---|---|---|---|
| Flat (exact) | 384 | 1.000 | 14.4 ms | 880 MB | 1536 | 0.433 |
| HNSW32 | 384 | 0.983 | 0.17 ms | 1036 MB | 1808 | 0.433 |
| HNSW32 + SQ8 | 384 | 0.976 | 0.14 ms | 376 MB | 656 | 0.434 |
| IVF4096-PQ48 | 384 | 0.697 | 0.29 ms | 38 MB | 67 | 0.430 |
| OPQ48-IVF4096-PQ48 | 384 | 0.752 | 0.25 ms | 39 MB | 68 | 0.432 |
| **HNSW32 + SQ8** | **128 (PCA)** | **0.970** | **0.09 ms** | **229 MB** | **400** | **0.433** |

## Which approach is more efficient and why

1. **Encoders are statistically tied on quality, so cost decides.** Across all encoders,
   nDCG@10 lies in 0.435–0.448. With 1,000 queries the standard error of a mean nDCG is about
   0.01, so these gaps are within noise (we do not claim BGE < MiniLM). What does differ is
   cost. MiniLM-L6 (22M params) matches BGE-small (33M) at 1.5× the encoding speed, and after
   PCA to 128 dims it keeps the same quality (0.448, the top value) with 3× smaller vectors.
   Vector analytics explain why shrinking is free. MiniLM needs only 221 of 384 dims for 95%
   of the variance (participation ratio 67). BGE is highly anisotropic: the mean cosine of a
   random pair is 0.574, so all vectors sit in a narrow cone and cosine contrast between
   industries is compressed. PCA centring removes the shared direction (anisotropy 0.171 → 0.000).
2. **LSA is a surprisingly strong baseline** (0.435) and 65× faster to encode. Industry
   vocabulary in 10-Ks ("biologics", "reinsurance", "drilling rigs") is very discriminative.
   Neural encoders win mainly on MRR (0.623 against 0.594): the first relevant peer comes earlier.
   LSA cannot handle free-text queries phrased in different words, and the neural models can.
3. **Aggregation is a trade-off, not a winner-takes-all.** The firm centroid gives the best
   ranking of the whole top-10 (nDCG, P@10). Chunk-level aggregation (vote/Chamfer) finds a
   same-industry peer more often (Hit@10 0.740 against 0.717) because it matches a firm's
   main business line even when the rest of its 10-K is about something else. So the centroid
   ranks the list, and chunks provide recall plus *evidence passages* and free-text queries.
4. **Firm-level quality is robust to ANN errors.** IVF-PQ loses 30% of chunk recall, yet firm
   nDCG drops only from 0.433 to 0.430: aggregating over 16 query chunks averages out the misses.
   That is why aggressive compression is safe here.
5. **The most efficient index is HNSW32 + SQ8 on PCA-128 vectors.** Compared with HNSW on raw
   384-d vectors it is 2× faster (0.09 against 0.17 ms) and 4.5× smaller (229 against 1036 MB),
   with no loss in firm quality (0.433 nDCG, 94% overlap with exact peer lists). IVF-PQ is the
   choice only under a hard memory budget: 38 MB, 23× smaller than Flat. OPQ adds +5.5 pp of
   recall over plain PQ at the same size. Flat SQ8 without a graph is *slower* than fp32 Flat
   on ARM (24 against 14 ms), so scalar quantisation pays off only together with a graph or IVF.
6. **Recommended production setup:** firm → firm queries rank by **exact centroid search over
   6,079 firm vectors** (PCA-128: 3 MB, microseconds, no ANN needed). Free-text queries and
   evidence passages use the **HNSW32+SQ8 PCA-128 chunk index**.

## Hardware requirements

| stage | measured | requirement |
|---|---|---|
| development, full pipeline | MacBook Air M5, 10 cores, 16 GB, Apple MPS | 16 GB RAM (peak ~6 GB), ~15 GB disk |
| encoding 600k chunks | MiniLM ~40 min, BGE-small ~61 min (MPS); LSA 37 s (CPU) | GPU/MPS for neural encoders; LSA CPU-only |
| text-query encoding | MiniLM 6.7 ms / query (MPS) | any CPU; no GPU needed online |
| serving, recommended | HNSW32+SQ8 on PCA-128: 229 MB, 0.09 ms per kNN, 1 thread | ~0.5 GB RAM, 1 vCPU |
| serving, memory-bound | OPQ+IVF-PQ: 39 MB, 0.25 ms | <100 MB RAM |

Dynamic int8 quantisation of the encoder (PyTorch `qnnpack`) crashes on Apple Silicon, so on
this hardware we shrank the *vectors* (PCA, SQ8, PQ) rather than the model. int8 query
encoding is left for an x86 server.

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
make judged-run     # BM25 / dense / hybrids on judged/queries.txt -> blind pool judged/pool.csv
make judge          # interactive 0/1/2 labelling -> judged/qrels.csv (resumable; run without tee)
make judged-eval    # nDCG/MAP/MRR on the judged set + significance tests
make significance   # paired tests between SIC-evaluation runs
make scale          # indexes on 50k / 150k / 300k / 600k chunks
make serve          # http://localhost:8000/docs
python scripts/backfill_mlflow.py   # load all logged runs into MLflow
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
