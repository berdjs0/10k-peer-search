# 10-K Peer Search

**Find a company's real competitors by what it actually does.** A vector search engine over
the *Item 1 — Business* sections of US annual reports (10-K, SEC EDGAR). Given a company
(or a free-text description like *"cloud software for restaurant ordering and delivery"*),
it returns the firms with the most similar business, with the passage that matched as
evidence.

Course project, *Deep Learning for Search*, HSE, Fall 2026.
Repository: **https://github.com/berdjs0/10k-peer-search**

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

Full run: **600,674 chunks** from 12,149 10-K filings (6,079 firms, 2018–2020), MacBook Air M5
16 GB. Every number below is regenerated from the logs into [docs/RESULTS.md](docs/RESULTS.md).
Seed 42 throughout.

### 1. Human-judged set: 20 free-text queries, 438 pooled judgments (0–2)

| row | system | nDCG@10 | MAP@10 | MRR@10 | P@10 |
|---|---|---|---|---|---|
| **baseline** | BM25 over chunks (by hand) | 0.604 | 0.537 | 0.779 | 0.600 |
| **neural** | MiniLM→PCA-128, dense over chunks | 0.599 | 0.564 | 0.829 | 0.600 |
| **hybrid** | RRF(BM25, dense), k = 60 | 0.733 | 0.708 | 0.929 | 0.700 |
| **final** | RRF(BM25, dense) on the production ANN index (HNSW32+SQ8) | **0.739** | **0.706** | **0.925** | **0.700** |
| ablation | dense, firm centroids | 0.720 | 0.652 | 0.925 | 0.660 |
| ablation | convex 0.5·BM25 + 0.5·dense (min-max) | 0.728 | 0.672 | 0.904 | 0.680 |

Paired tests on per-query nDCG@10 (sign-flip permutation test with 10k permutations, Wilcoxon,
bootstrap 95% CI):

| comparison | Δ nDCG@10 | 95% CI | p (perm.) | p (Wilcoxon) | wins / losses |
|---|---|---|---|---|---|
| **final vs BM25** | **+0.135** | [+0.065, +0.208] | **0.003** | **0.003** | 16 / 4 |
| hybrid RRF vs dense alone | +0.134 | [+0.025, +0.233] | 0.026 | 0.024 | 15 / 5 |
| dense alone vs BM25 | −0.005 | [−0.124, +0.127] | 0.94 | 0.45 | 6 / 14 |
| RRF vs convex combination | +0.005 | [−0.027, +0.038] | 0.79 | 0.97 | 8 / 9 |
| centroid vs chunks (dense) | +0.121 | [+0.012, +0.237] | 0.052 | 0.053 | 13 / 7 |
| final (ANN) vs hybrid (exact) | +0.007 | [−0.008, +0.026] | 0.69 | 0.95 | 3 / 3 |

### 2. Peer search at scale: 1,000 query firms, SIC graded relevance (random nDCG@10 = 0.031)

| encoder | dim | aggregation | nDCG@10 | P@10 (SIC-3) | MRR | Hit@10 (SIC-4) | encode, chunks/s |
|---|---|---|---|---|---|---|---|
| LSA (TF-IDF+SVD) | 256 | centroid | 0.435 | 0.468 | 0.594 | 0.687 | 16,286 (CPU) |
| MiniLM-L6 | 384 | centroid | 0.443 | 0.466 | 0.623 | 0.704 | 248 (MPS) |
| BGE-small | 384 | centroid | 0.440 | 0.461 | 0.618 | 0.689 | 163 (MPS) |
| MiniLM→PCA-128 | 128 | centroid | 0.448 | 0.474 | 0.622 | 0.717 | 248 |
| MiniLM→PCA-128 | 128 | vote (chunks) | 0.435 | 0.452 | 0.628 | **0.740** | 248 |
| **MiniLM fine-tuned** (self-supervised) | 384 | centroid | **0.455** | **0.479** | **0.640** | 0.698 | 260 |

Significant differences (paired tests, 1,000 queries): PCA-128 > MiniLM on nDCG (p = 0.013);
MiniLM > LSA on MRR (p = 0.001); chunk aggregation > centroid on Hit@10 (+3 pp, p ≈ 0.003). Not
significant: BGE vs MiniLM (p = 0.23), PCA-64 vs MiniLM (p = 0.14). **Fine-tuned MiniLM > MiniLM:
+0.012 nDCG@10 (p = 0.001), +0.017 MRR (p = 0.015)**; against PCA-128 the gain is borderline
(p = 0.03 Wilcoxon / 0.08 permutation).

### 3. Chunk index (MiniLM vectors; latency = one kNN query, 1 thread)

| index | dim | recall@10 | latency p50 | index size | bytes/vector | firm nDCG@10 |
|---|---|---|---|---|---|---|
| Flat (exact) | 384 | 1.000 | 14.4 ms | 880 MB | 1536 | 0.433 |
| HNSW32 | 384 | 0.983 | 0.17 ms | 1036 MB | 1808 | 0.433 |
| IVF4096-PQ48 | 384 | 0.697 | 0.29 ms | 38 MB | 67 | 0.430 |
| OPQ48-IVF4096-PQ48 | 384 | 0.752 | 0.25 ms | 39 MB | 68 | 0.432 |
| **HNSW32 + SQ8** | **128 (PCA)** | **0.970** | **0.09 ms** | **229 MB** | **400** | **0.433** |

## Which approach is more efficient and why

1. **Hybrid beats both of its parts.** On human judgments BM25 and dense retrieval are equal
   (0.604 against 0.599), but their RRF fusion is +0.13 nDCG better than either (p ≈ 0.003 against BM25).
   They fail on *different* queries: dense beats BM25 on 6 of the 20 queries and loses on 14, yet
   the means are equal. So each method rescues the other's misses, and fusion keeps the hits of both.
2. **RRF is chosen over a weighted sum by the data, not by taste.** The two are statistically equal
   (p = 0.79). RRF needs no score normalisation and no weight to tune, and it is robust to BM25's
   unbounded scale, so the simpler method wins.
3. **The cheapest index costs nothing in quality.** Serving from HNSW32+SQ8 on PCA-128 vectors
   (229 MB, 0.09 ms) gives the same quality as exact search, both on human labels (p = 0.69) and on
   SIC (0.433 against 0.433). Firm-level aggregation over many query chunks absorbs ANN misses: even
   IVF-PQ, which loses 30% of chunk recall, drops firm nDCG only from 0.433 to 0.430.
4. **Small model plus analytics beats a bigger model.** BGE-small (33M params, 1.5× slower) is no
   better than MiniLM (22M). Its embedding space is highly anisotropic (mean random cosine 0.574
   against 0.171), so industry contrast is compressed. PCA-128 of MiniLM is *significantly better* than raw
   MiniLM (p = 0.013) with 3× smaller vectors: centring removes the shared direction, and 95% of the
   variance lives in 221 of 384 dims anyway.
5. **Domain adaptation without labels gives the best encoder.** Contrastive fine-tuning on pairs of
   chunks from the same 10-K (20k pairs, minutes on the laptop, no SIC labels, evaluation firms
   excluded) lifts nDCG@10 to 0.455, significantly above MiniLM (p = 0.001), the best of all encoders.
6. **Aggregation is a trade-off.** Firm centroids give the best overall ranking (nDCG). Chunk-level
   voting finds an exact-industry competitor more often (Hit@10 +3 pp, significant) and is what
   produces evidence passages.

**Recommended production setup:** free-text query → RRF(BM25, dense) over the HNSW32+SQ8
PCA-128 chunk index, with evidence passages. Firm → peers → exact search over 6,079 firm centroids
(3 MB). Next step: add the centroid ranker as a third RRF input. It was the strongest single
dense ranker on human labels (0.720).

## Error analysis

Five failure modes seen while judging the pool. Per-query numbers are in
`data/results/judged_per_query.csv`, and the five hardest queries are in
[RESULTS §7](docs/RESULTS.md). The examples are firms that some system ranked in its top-10 and the
judge labelled 0.

| failure mode | query | wrong hits (label 0) | why | fix |
|---|---|---|---|---|
| **Mention, not business** | contract research organization running clinical trials | dozens of small biotechs (Aravive, Vaxart, Albireo…) | every drug developer's 10-K says "we rely on CROs to conduct our clinical trials" | down-weight risk-factor and "third-party" passages; query with the first chunks of Item 1 only |
| **Regulatory boilerplate** | ride-hailing and on-demand transportation | truckers Covenant, Heartland, Schneider | all discuss California's gig-worker law AB5 | detect and down-weight chunks that are near-duplicates across many industries (high "commonness") |
| **Lexical ambiguity** | bitcoin mining operations | Southern Copper, Arch Resources, Original Sixteen to One Mine | "mining" matches metal and coal miners | a cross-encoder reranker; or require all query terms ("bitcoin" + "mining") in the BM25 part |
| **Customer / supplier confusion** | restaurant food delivery marketplace app | Shake Shack, Chipotle, Denny's | restaurants describe the delivery apps they sell through | query-time typing of the role (platform vs merchant) or reranking with a cross-encoder |
| **Manufacturer vs retailer** | pet food and pet supplies retailer | Hormel, Pilgrim's Pride, Freshpet | the same products, the wrong side of the value chain | a cross-encoder reranker on (query, overview) pairs; SIC division as a soft feature |

The same patterns show up in the SIC evaluation. For Uber the chunk-level top-10 contains Lyft,
DoorDash and the rideshare-car lessor EVmo (code 7374, a peer that SIC would never give), but also
the AB5 truckers.

## Hardware requirements

| stage | measured | requirement |
|---|---|---|
| development, full pipeline | MacBook Air M5, 10 cores, 16 GB, Apple MPS | 16 GB RAM (peak ~6 GB), ~15 GB disk |
| encoding 600k chunks | MiniLM ~40 min, BGE-small ~61 min (MPS); LSA 37 s (CPU) | GPU/MPS for neural encoders |
| fine-tuning (20k pairs, batch 32) | minutes on MPS; 100k pairs / batch 64 hit swap on 16 GB | GPU, or ≥ 32 GB unified memory for larger runs |
| BM25 index | built in 26 s, 40M postings, 172k terms | CPU, ~0.5 GB RAM |
| text-query encoding | MiniLM 6.7 ms / query (MPS) | any CPU online |
| serving, recommended | HNSW32+SQ8 on PCA-128: 229 MB, 0.09 ms per kNN | ~0.5 GB RAM, 1 vCPU |
| serving, memory-bound | OPQ+IVF-PQ: 39 MB, 0.25 ms | < 100 MB RAM |

**Scaling (50k → 600k vectors, 12×):** Flat latency grows linearly (1.0 → 12.9 ms) and would reach
~200 ms at 10M. HNSW grows only ~2× (0.08 → 0.17 ms; PCA-128 + SQ8: 0.044 → 0.068 ms) with stable
recall (≈ 0.97–0.98). IVF-PQ recall stays at ≈ 0.68–0.70 at any size, which is the PQ compression
ceiling and not a scale effect. Projected memory of the recommended index: **3.7 GB at 10M chunks, 37 GB
at 100M**. Up to ~10M chunks fits one node. Beyond that: IVF-PQ (0.6 GB at 10M) with exact
re-ranking of the top candidates, or sharded HNSW.

Dynamic int8 quantisation of the encoder (PyTorch `qnnpack`) crashes on Apple Silicon, so on this
hardware we shrank the *vectors* (PCA, SQ8, PQ) rather than the model.

## Quickstart

```bash
git clone https://github.com/berdjs0/10k-peer-search.git && cd 10k-peer-search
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
python scripts/finetune.py --pairs 20000 --batch 32   # optional: self-supervised domain adaptation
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
