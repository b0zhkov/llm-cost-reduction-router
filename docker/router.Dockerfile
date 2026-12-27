# syntax=docker/dockerfile:1.7
# Slim ONNX router-service image (ADR-005). PyTorch exists only in the bootstrap
# builder stage and is never copied into the runtime image.

FROM python:3.11-slim AS bootstrap

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    ROUTER_DATASET_PATH=/opt/llm-router/data/router_benchmark.jsonl

WORKDIR /build

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY data ./data

RUN python -m pip install --upgrade pip \
    && python -m pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install ".[train]" \
    && mkdir -p /opt/router-model /opt/llm-router/data \
    && cp -R data/. /opt/llm-router/data/ \
    && python -c "from pathlib import Path; from llm_router.router_service.bootstrap import bootstrap_tiny_bundle; bootstrap_tiny_bundle(Path('/opt/router-model'), epochs=12, seed=13)"


FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m pip install --upgrade pip \
    && python -m pip install --prefix=/install ".[serve]"


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/usr/local/bin:${PATH}" \
    ROUTER_HOST=0.0.0.0 \
    ROUTER_PORT=8001 \
    ROUTER_MODEL_DIR=/opt/router-model \
    ROUTER_AUTO_BOOTSTRAP=false

RUN groupadd --system --gid 10001 appuser \
    && useradd --system --uid 10001 --gid appuser --home-dir /home/appuser --create-home appuser \
    && mkdir -p /opt/router-model \
    && chown -R appuser:appuser /opt/router-model /home/appuser

COPY --from=builder /install /usr/local
COPY --from=bootstrap --chown=appuser:appuser /opt/router-model /opt/router-model

USER appuser
WORKDIR /home/appuser

EXPOSE 8001

HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/readyz', timeout=2)"

CMD ["uvicorn", "llm_router.router_service.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8001"]
