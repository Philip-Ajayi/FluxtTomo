# Stage 1: Build static React + TypeScript + 3Dmol web interface
FROM node:20-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Full single-container scientific engine + bioinformatics tools + FastAPI + static UI
FROM python:3.11-slim-trixie AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    FLUXTOMO_HOST=0.0.0.0 \
    FLUXTOMO_PORT=8000 \
    FLUXTOMO_DATA_DIR=/data \
    FLUXTOMO_DB_URL=sqlite:////data/fluxtomo.db \
    FLUXTOMO_FRONTEND_DIST=/app/frontend/dist

RUN apt-get update && apt-get install -y --no-install-recommends \
    mafft \
    iqtree \
    mmseqs2 \
    hyphy-pt \
    curl \
    && ln -sf /usr/bin/iqtree /usr/local/bin/iqtree2 \
    && (command -v hyphy >/dev/null 2>&1 || ln -sf /usr/bin/hyphymp /usr/local/bin/hyphy) \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY config/ ./config/
COPY fluxtomo/ ./fluxtomo/
COPY Snakefile ./

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e . phylo-treetime \
    && mkdir -p /data /tmp/numba_cache

COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["uvicorn", "fluxtomo.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
