# Image de production de l'API du service IA (T-21). Contexte de build : ai-system/
#   docker build -f docker/Dockerfile -t aiact-api .
# Sans PyTorch ni sentence-transformers (embedding et reranking dans le cloud, recherche dans
# pgvector) ; aucun identifiant dans l'image (rôle IAM ou variables du gestionnaire de secrets).

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.10.11 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-default-groups --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-default-groups

FROM python:3.12-slim
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin aiact
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY --from=build /app/src ./src
COPY config ./config
COPY data/processed/units.jsonl data/processed/corpus_manifest.json ./data/processed/
COPY alembic.ini ./
COPY migrations ./migrations
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 AIACT_ROOT=/app AIACT_MODE=aws
USER aiact
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3).status != 200)"]
# Un seul worker par conteneur : la concurrence vient des threads (4 générations au plus).
CMD ["uvicorn", "aiact.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
