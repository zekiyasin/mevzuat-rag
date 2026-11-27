FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
WORKDIR /app
# UV_NO_CACHE: otherwise uv's download cache (~1.1 GB of wheels) stays in the layer
# next to the installed .venv.
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 HF_HOME=/app/.hf

# 1. Dependencies (cached layer: only rebuilt when the lockfile changes).
#    On Linux the lockfile resolves torch to the CPU-only build (see pyproject.toml).
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# 2. Embedding model baked into the image, so a cold start doesn't download 2 GB.
#    The repo's main branch ships the weights as pytorch_model.bin (no safetensors)
#    plus a 2.2 GB ONNX copy we don't use, so download exactly the files needed...
RUN uv run --no-sync python -c "from huggingface_hub import snapshot_download; \
snapshot_download('BAAI/bge-m3', allow_patterns=['*.json', 'pytorch_model.bin', \
'sentencepiece.bpe.model', '1_Pooling/*'], ignore_patterns=['onnx/*'])"
#    ...and load it once, offline. A missing file now fails the build instead of the
#    server at startup (an earlier pattern matched nothing and nothing complained).
RUN HF_HUB_OFFLINE=1 uv run --no-sync python -c "from sentence_transformers import \
SentenceTransformer as S; print('bge-m3 dim', S('BAAI/bge-m3', device='cpu').get_sentence_embedding_dimension())"

# 3. App code and the processed corpus (articles for answers, chunks for BM25).
COPY src ./src
COPY data/articles.jsonl data/chunks.jsonl ./data/
RUN uv sync --frozen --no-dev

ENV HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
EXPOSE 8000
# sh -c to expand $PORT (set by Railway); `exec` makes uvicorn PID 1 so it receives
# SIGTERM on redeploys and shuts down cleanly (plain shell form would swallow it).
CMD ["sh", "-c", "exec /app/.venv/bin/uvicorn mevzuat_rag.api:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
