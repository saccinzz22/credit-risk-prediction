FROM ghcr.io/astral-sh/uv:0.12.5 AS uv
FROM python:3.12-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev && useradd --create-home --uid 10001 researcher && mkdir -p artifacts data/raw data/processed reports && chown -R researcher artifacts data reports
COPY configs ./configs
COPY frontend ./frontend
COPY .streamlit ./.streamlit
COPY --chown=researcher:researcher reports ./reports
USER researcher
EXPOSE 8000 8501
HEALTHCHECK --interval=20s --start-period=40s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4)"
CMD ["uvicorn","credit_risk.api.main:app","--host","0.0.0.0","--port","8000"]
