# ML System Design Doc: 10-K Peer Search

*Structure follows the ML system design doc template by V. Babushkin & A. Kravchenko
(Machine Learning System Design, Manning).*

## 1. Problem definition

### 1.1 Origin
Analysts, quants and corp-dev teams constantly need a firm's **peer group**: for valuation
comps, factor neutralisation, relative-value trades, competitor monitoring and M&A screening.
Today they use industry codes (SIC/NAICS/GICS), which are:
- **coarse**: SIC 7372 holds video games, ERP and cybersecurity together;
- **static**: a firm's code rarely changes after it pivots;
- **single-label**: a conglomerate gets one code for many businesses.

Firms describe what they do every year in 10-K *Item 1 — Business*. That text is the most
detailed public, standardised description of a business model.

### 1.2 Goal
Given a firm (CIK) or a free-text description of a business, return the top-k public firms
with the most similar business, with an explanation (the matched passage), in under 100 ms
on a CPU.

### 1.3 Non-goals
- Not a forecast of returns, and not investment advice.
- No private companies (only SEC filers).
- No real-time filing ingestion in v1. Batch rebuild is fine: 10-Ks come once a year.

### 1.4 What is "success"?
- Offline: beats the SIC-random baseline by a wide margin on SIC-graded nDCG@10, and its peers co-move in the market more than random firms and at least as much as random same-industry firms.
- Engineering: p95 latency below 100 ms end to end, index fits in 2 GB RAM, rebuild on a laptop.

## 2. Metrics and losses

| level | metric | why |
|---|---|---|
| primary offline | nDCG@10 with graded SIC relevance (3/2/1/0 for SIC-4/3/2/other) | rewards near-industry peers on top; tolerant to coarse labels |
| secondary offline | P@10 (SIC-3), P@10 (SIC-4), MRR (SIC-3), Hit@10 (SIC-4) | interpretable |
| external validity | mean weekly return correlation with top-10 peers, 2021-22 | label-free and out-of-sample; captures economic similarity SIC misses |
| ANN fidelity | recall@10 / recall@100 vs exact search; overlap@10 of final peer lists | separates index error from model error |
| system | latency p50/p95 (1 thread), batch QPS, index MB, bytes/vector, build time, encoder chunks/s | hardware requirements |
| online (future) | click-through on suggested peers, "add to comps" rate | real usefulness |

Training loss (optional fine-tuning): MultipleNegativesRankingLoss (InfoNCE with in-batch
negatives) on positive pairs = two chunks of the same filing. It is self-supervised and uses
**no SIC labels**, so the SIC-based evaluation stays clean.

## 3. Data

### 3.1 Sources
- **EDGAR-CORPUS** (Loukas et al., 2021), HuggingFace `eloukas/edgar-corpus`: all 10-K filings 1993–2020, split into items. We use `section_1` (Item 1), years 2018–2020.
- **SEC submissions API** (`data.sec.gov/submissions/CIK##########.json`): SIC code, name, tickers. Free; needs a contact User-Agent; limit 10 req/s; cached and resumable.
- **yfinance**: weekly adjusted closes, only for the co-movement check.

### 3.2 Cleaning
- Drop Item 1 shorter than 200 words. These are mostly "incorporated by reference" stubs and parsing failures.
- Keep one filing per (CIK, year), the longest; drop amendments and duplicates.
- Drop firms without a SIC code; exclude SIC 6770 (blank-check shells / SPACs). Their Item 1 is near-identical legal boilerplate, which would inflate metrics with trivial matches.

### 3.3 Objects and slicing
- **Object = chunk** of 160 words with an overlap of 32 (≈210 word-pieces, inside the 256-token window of MiniLM/BGE), at most 120 chunks per filing so conglomerates don't dominate.
- The assignment requires at least 500k objects. We take a **stratified sample of whole filings by (year × SIC division) with proportional allocation of chunks**, target 600k.
- Representativeness checks (`slice_report.json`): total-variation distance of year, division and SIC-2 shares (full vs slice); SIC-2/SIC-4 coverage; KS statistics for filing length and chunks per filing.

### 3.4 Leakage and splits
- Query firms are excluded from their own results, including their filings from other years. Otherwise last year's 10-K of the same firm would be a trivial "peer".
- Unsupervised encoders see no labels. Fine-tuning excludes evaluation firms.
- The co-movement window (2021–22) comes after the 2018–20 filings, so the check is out of time.

## 4. Validation scheme
- 1,000 query firms sampled from the latest year, restricted to industries (SIC-4) with at least 2 firms, so a relevant answer always exists.
- Fixed seed; one random-ranking baseline run is logged with every evaluation.
- ANN evaluation uses the same query chunks with exact Flat search as ground truth.
- Each configuration is one MLflow run plus one jsonl row; `RESULTS.md` is regenerated from the logs, so the comparative table is always reproducible.

## 4b. Human-judged set
- 20 free-text queries (`judged/queries.txt`), pooled top-10 of 6 systems, 438 judgments, labels 0/1/2 by a written rule (`judged/judging_rule.md`), blind to the system.
- Used **only for evaluation** (nDCG@10, MAP@10, MRR@10, P@10, paired tests), never for training, so the test set stays clean.

## 5. Baselines
1. **Random** firms (lower bound; it equals the base rate of same-industry firms).
2. **LSA**: TF-IDF (uni+bigrams, sublinear tf) + truncated SVD (256d), fitted on our corpus. Classic, strong for long domain text.
3. **Centroid**: one mean vector per firm (the simplest "document embedding").

## 6. Model / system

### 6.1 Encoders
| name | type | dim | notes |
|---|---|---|---|
| lsa256 | TF-IDF + SVD | 256 | corpus-fitted lexical baseline |
| minilm | all-MiniLM-L6-v2 | 384 | 6 layers, 22M params, fast |
| bge_small | bge-small-en-v1.5 | 384 | 12 layers, 33M params, stronger on retrieval benchmarks |
| minilm_pca128 / 64 | PCA on MiniLM | 128 / 64 | sized by the spectrum analysis |
| minilm_int8 | dynamic int8 | 384 | query-side only; **tried, crashes on Apple Silicon (`qnnpack`)**, so vectors were compressed instead (PCA/SQ8/PQ) |
| minilm_ft | contrastive fine-tune (20k same-filing pairs) | 384 | best encoder: nDCG@10 0.455 against 0.443 for MiniLM |

**Vector analytics → shrinking.** On a 50k sample we measure anisotropy (mean cosine of
random pairs), the PCA spectrum (dims for 90/95/99% of variance), participation ratio and
per-dimension spread. High anisotropy and low effective dimension justify (a) PCA reduction
with re-normalisation and (b) product quantisation of the index.

### 6.2 Index (FAISS, inner product on L2-normalised vectors = cosine)
| index | memory/vector (384d) | trade-off |
|---|---|---|
| Flat | 1536 B | exact; ground truth |
| HNSW32 | ~1536 + 256 B (graph) | best recall/latency, most RAM, slow build |
| IVF-Flat (nlist≈4√N) | ~1536 B | fast build, recall controlled by nprobe |
| SQ8 | 384 B | 4× compression, exhaustive scan |
| IVF-PQ (m=d/8) | ~48 B | 32× compression, recall loss |
| OPQ + IVF-PQ | ~48 B | rotation before PQ reduces quantisation error |
| HNSW + SQ8 | ~384 + 256 B | graph speed with 4× smaller vectors |

### 6.3 Firm aggregation (own algorithm)
For a query firm we take m = 16 evenly spaced chunks of its latest filing, retrieve top-100
chunks for each, and aggregate:
- **Chamfer / MaxSim** (default): $s(f)=\frac1m\sum_i \max_{c\in f}\cos(q_i,c)$, where a firm not seen in row i gets that row's 100th similarity (an upper bound). This rewards firms that match *many* aspects of the query's business.
- **Vote**: $\sum \text{sim}/n_f^{\alpha}$, with $\alpha = 0.5$ penalising long filings.
- **Centroid**: cosine between firm mean vectors.
- If the hits cover fewer than k firms (a niche business), the list is completed by centroid similarity.

Free-text queries go through the same path: the text is chunked, encoded and aggregated.

## 7. Error analysis plan
- Per-division nDCG: we expect finance (SIC 60–67) to be hardest, since bank 10-Ks are mostly regulatory boilerplate, and pharma/biotech to be easiest.
- Inspect the most confident "wrong" peers (score high, SIC-gain 0). These are often *SIC errors* (for example a software firm coded as a holding company). Count them as a qualitative win of text over codes.
- Check the boilerplate effect: generic risk/regulatory chunks matching across industries. Mitigation if needed: down-weight chunks that are close to the global centroid (high "commonness").

## 8. Deployment
- Batch: `make all` rebuilds data → embeddings → index, all artifacts versioned by config; the serving index is saved as `data/indexes/{encoder}__{index}.faiss`.
- Online: FastAPI (`/firms/{cik}/peers`, `/search`, `/firms/lookup`), Docker image with CPU-only torch, artifacts mounted as a volume. A firm query needs no model inference (stored chunk vectors); a text query runs the (int8) encoder on the CPU.
- Hardware: development on a MacBook Air M5 16 GB (MPS for encoding); serving on 1 vCPU / 2 GB RAM (HNSW) or less with IVF-PQ.

## 9. Monitoring (if productionised)
- Latency p95, error rate, empty-result rate.
- Drift: share of query chunks whose nearest-neighbour similarity falls below the 5th percentile seen offline (new kinds of businesses), checked after each annual rebuild.
- Quality: weekly co-movement of served peer lists; user feedback ("not a peer").

## 10. Risks and open questions
- SIC labels are noisy: both an evaluation risk and the motivation for the project. Mitigated by the co-movement check.
- EDGAR-CORPUS stops at 2020. For a live system, add an EDGAR crawler.
- Survivorship bias in the co-movement check (current tickers only).
- Boilerplate-heavy sectors (banks, REITs, insurers) may need section-specific filtering.
