FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PEERSEARCH_CONFIG=configs/default.yaml
WORKDIR /app

# CPU-only torch keeps the image ~1.5 GB instead of ~6 GB
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[st]"
COPY configs ./configs

# artifacts (embeddings, index, chunks) are produced by the pipeline and mounted at runtime:
#   docker run -p 8000:8000 -v $(pwd)/data:/app/data peersearch
VOLUME ["/app/data"]
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "peersearch.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
