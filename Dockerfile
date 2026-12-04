# Image de l'API de tarification
# Construction : docker build -t tarification-api .
# Lancement    : docker run -p 8000:8000 tarification-api

FROM python:3.12-slim

# uv installe les dépendances exactes du fichier uv.lock
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    TARIFICATION_MODELS_DIR=/app/models \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 1. Dépendances seules (couche mise en cache tant que pyproject.toml et uv.lock ne changent pas)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2. Code et modèles
COPY README.md ./
COPY src ./src
COPY models ./models
RUN uv sync --frozen --no-dev

# Ne pas faire tourner l'application en administrateur
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# Port d'écoute : 8000 par défaut, ou celui imposé par l'hébergeur (Render fournit la variable PORT)
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"

# Forme « sh -c » pour que la variable PORT soit lue au démarrage ; exec garde uvicorn comme processus principal
CMD ["sh", "-c", "exec uvicorn tarification.api:app --host 0.0.0.0 --port ${PORT}"]
