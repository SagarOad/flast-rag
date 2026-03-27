# syntax=docker/dockerfile:1
FROM python:3.11-slim

# ── Environment ───────────────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HNSWLIB_NO_NATIVE=1

# ── System dependencies (needed to compile hnswlib) ───────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────
WORKDIR /app

# ── Install CPU-only PyTorch FIRST (before other deps) ───────────────────
# This forces pip to grab the small CPU wheel (~180MB) instead of the
# full CUDA version (~2GB). Must be done before sentence-transformers
# pulls torch as a dependency.
RUN pip install --no-cache-dir \
    torch==2.2.2 \
    --index-url https://download.pytorch.org/whl/cpu

# ── Install remaining dependencies ────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Pre-download the embedding model into the image ───────────────────────
# So the first request is instant — model is baked into the image layer.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# ── Copy application source ───────────────────────────────────────────────
COPY app.py config.py chunking.py vector_store.py rag.py ./

# ── Chroma data directory (mounted as a volume) ───────────────────────────
RUN mkdir -p /app/chroma_data

# ── Expose Flask port ─────────────────────────────────────────────────────
EXPOSE 5000

CMD ["python", "app.py"]
