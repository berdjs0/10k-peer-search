CONFIG ?= configs/default.yaml
IT ?=
ONLY ?=
ARGS = --config $(CONFIG) $(if $(IT),--iteration $(IT)) $(if $(ONLY),--only $(ONLY))
PS = python -m peersearch.cli

.PHONY: judged-run judge judged-eval scale significance install install-dev check-data prepare embed analyze eval-encoders eval-indexes comovement report all \
        iter1 iter2 serve mlflow-ui test lint smoke docker clean-smoke

install:            ## runtime + torch + data deps
	pip install -e ".[st,data]"

install-dev:
	pip install -e ".[st,data,dev]"

check-data:         ## quick check that HF + SEC are reachable
	python scripts/check_data.py $(CONFIG)

prepare:            ## download 10-K Item 1, SIC codes, slice to 600k chunks
	$(PS) prepare $(ARGS)
embed:              ## encode chunks with every encoder (or IT=1 / ONLY=minilm)
	$(PS) embed $(ARGS)
analyze:            ## vector analytics: anisotropy, PCA spectrum
	$(PS) analyze $(ARGS)
eval-encoders:      ## SIC-relevance quality for encoders x aggregators (exact search)
	$(PS) eval-encoders $(ARGS)
eval-indexes:       ## ANN indexes: recall vs exact, latency, memory, peer quality
	$(PS) eval-indexes $(ARGS)
comovement:         ## optional: stock-return co-movement of found peers
	$(PS) comovement $(ARGS)
report:             ## docs/RESULTS.md + plots
	$(PS) report $(ARGS)

judged-run:         ## BM25 + dense + hybrids on judged/queries.txt -> blind pool judged/pool.csv
	$(PS) judged-run $(ARGS)
judge:              ## label the pool 0/1/2 interactively -> judged/qrels.csv (resumable)
	$(PS) judge $(ARGS)
judged-eval:        ## nDCG/MAP/MRR on the judged set + paired significance tests
	$(PS) judged-eval $(ARGS)
scale:              ## indexes on 50k/150k/300k/600k chunks: build time, memory, latency, recall
	$(PS) scale $(ARGS)
significance:       ## paired tests between SIC-evaluation runs
	$(PS) significance $(ARGS)

iter1:              ## LSA vs MiniLM; Flat / HNSW / IVF
	$(MAKE) embed eval-encoders eval-indexes IT=1
iter2:              ## BGE, PCA-shrunk and int8 encoders; SQ8 / IVF-PQ / OPQ (+ iter-1 indexes on new encoders)
	$(MAKE) embed eval-encoders IT=2
	$(MAKE) analyze eval-indexes

all: prepare iter1 iter2 report

serve:
	$(PS) serve --config $(CONFIG)
mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

test:
	pytest -q
lint:
	ruff check src tests scripts
smoke:              ## synthetic end-to-end run in ~1 min, no downloads
	$(PS) all --config configs/smoke.yaml
clean-smoke:
	rm -rf data_smoke

docker:
	docker build -t peersearch .
