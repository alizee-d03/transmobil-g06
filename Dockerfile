# Image unique pour l'API et le tableau de bord (T24). CPU seulement, pas de GPU.
FROM python:3.11-slim

# libgomp1 : bibliothèque OpenMP dont LightGBM a besoin sous Linux.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Dépendances d'abord (couche mise en cache), puis le code.
COPY pyproject.toml README.md ./
COPY src ./src
# [dev] : httpx (agent, /chat) et pandera (validation des données) ; [dashboard] : streamlit.
RUN pip install --no-cache-dir ".[dev,dashboard]"

COPY config ./config
COPY dashboard ./dashboard
COPY .streamlit ./.streamlit

EXPOSE 8000 8501
