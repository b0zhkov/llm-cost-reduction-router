# syntax=docker/dockerfile:1.7
# Dedicated PyTorch training image (ADR-002). Never used on the request path.

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY data ./data

RUN python -m pip install --upgrade pip \
    && python -m pip install --prefix=/install torch --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --prefix=/install ".[train]"


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/usr/local/bin:${PATH}" \
    ROUTER_DATASET_PATH=/opt/llm-router/data/router_benchmark.jsonl \
    MLFLOW_DISABLE_AGENT_HINT=1

RUN groupadd --system --gid 10001 trainer \
    && useradd --system --uid 10001 --gid trainer --home-dir /home/trainer --create-home trainer \
    && mkdir -p /opt/llm-router/data /opt/llm-router/models /opt/llm-router/eval/reports \
    && chown -R trainer:trainer /opt/llm-router /home/trainer

COPY --from=builder /install /usr/local
COPY --chown=trainer:trainer data /opt/llm-router/data

USER trainer
WORKDIR /opt/llm-router

CMD ["llm-router-train", "--output-dir", "/opt/llm-router/models/tiny-router"]
