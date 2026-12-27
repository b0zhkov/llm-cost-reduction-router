# LLM Cost Reduction Router

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

An OpenAI-compatible gateway that routes Chat Completions across a cheap **local** tier and a stronger **frontier** tier. The goal is lower spend at a controlled quality point, not a silent quality drop and not an always-frontier bill.

Phase 0 ships the production-shaped foundation: typed FastAPI gateway, heuristic router behind a stable protocol, circuit breaker, cache, Prometheus metrics, multi-stage non-root Docker, and CI. Phase 1 trains a calibrated router in PyTorch (tiny CPU backbone for CI, DeBERTa/ModernBERT/XLM-R for GPU), fits temperature scaling, exports ONNX, and gates Pareto regressions. Phase 2 plugs that ONNX artifact into `RouterProtocol` on the request path.

## Problem

Two existing apps already speak OpenAI Chat Completions:

- [`ai_sanitizator-main`](https://github.com/b0zhkov/ai_sanitizator-main) — sanitizes and rewrites text. Local llama.cpp rewrites can run for minutes and send extra fields such as `chat_template_kwargs`, `n`, and `min_p`.
- [`user-rights-rag-system`](https://github.com/b0zhkov/user-rights-rag-system) — bilingual legal RAG. Point `LLM_API_BASE` at this gateway (`…/v1`) and keep the same Chat Completions client.

Always calling a frontier API is simple and expensive. Always calling a local model is cheap until a hard prompt fails. This service is the drop-in hop in front of both backends:

```text
Client (sanitizer, RAG, curl, OpenAI SDK)
        │  POST /v1/chat/completions
        ▼
┌───────────────────────────────────────────┐
│  Gateway                                  │
│  cache → router → tau + circuit breaker   │
│  local backend  ──fail──► frontier        │
│  Prometheus metrics + diagnostic headers  │
└───────────────────────────────────────────┘
        │                         │
        ▼                         ▼
 Local LLM (llama.cpp)     Frontier API
```

Unknown request fields pass through unchanged so llama.cpp sampling parameters survive the hop. `UPSTREAM_TIMEOUT_SECONDS` defaults to 120 and can be raised to 900 for long sanitizer rewrites.

## Architecture

```mermaid
flowchart LR
  client[OpenAI-compatible client]
  gw[FastAPI gateway]
  cache[(Redis or in-memory cache)]
  router[RouterProtocol]
  tau[Pareto threshold tau]
  cb[Local circuit breaker]
  local[Local OpenAI-compatible backend]
  frontier[Frontier OpenAI-compatible backend]
  prom[Prometheus /metrics]

  client -->|POST /v1/chat/completions| gw
  gw --> cache
  cache -->|miss| router
  router --> tau
  tau --> cb
  cb -->|LOCAL| local
  cb -->|FRONTIER or local failure| frontier
  local -->|error or timeout| frontier
  gw --> prom
```

Decision records:

- [ADR-001](docs/adr/ADR-001-calibrated-tiered-routing.md) — calibrated routing and the Cost-Quality Pareto threshold `tau`
- [ADR-002](docs/adr/ADR-002-onnx-serving-and-multistage-docker.md) — PyTorch training, ONNX serving, multi-stage non-root images
- [ADR-003](docs/adr/ADR-003-kubernetes-jobs-vs-deployments.md) — training Jobs vs inference Deployments, probes, and HPA
- [ADR-004](docs/adr/ADR-004-cost-sensitive-loss-and-temperature-scaling.md) — cost-sensitive loss, temperature scaling, and leakage-free splits

## Quickstart

Python 3.11+ is required. Default `BACKEND_MODE=mock` needs no API keys.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

pytest
uvicorn llm_router.gateway.app:app --host 0.0.0.0 --port 8000
```

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local-llama","messages":[{"role":"user","content":"Say hello in one sentence."}],"temperature":0}'
```

Compose stack (gateway + Redis + Prometheus):

```bash
docker compose up --build
```

- Gateway: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- Prometheus: [http://127.0.0.1:9090](http://127.0.0.1:9090)
- Metrics: [http://127.0.0.1:8000/metrics](http://127.0.0.1:8000/metrics)

Live checks:

```bash
ruff check .
ruff format --check .
mypy src
pytest --cov=llm_router
docker build -f docker/gateway.Dockerfile -t llm-cost-reduction-router:local .
```

Phase 1 training (CPU tiny backbone for CI; install PyTorch from the CPU wheel index):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,train]"
llm-router-train --mode tiny --output-dir models/tiny-router
llm-router-eval --artifacts models/tiny-router --report-dir eval/reports --gate
```

Production GPU training uses the `hf` extra and a supported backbone (`microsoft/deberta-v3-small`, `answerdotai/ModernBERT-base`, or `xlm-roberta-base`). The training image is `docker/training.Dockerfile` and stays separate from the gateway image (ADR-002).

## HTTP surface

| Method | Path | Role |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` | Route, call a backend, return OpenAI-compatible JSON |
| `GET` | `/v1/models` | Advertise the local and frontier model ids |
| `GET` | `/healthz` | Kubernetes liveness |
| `GET` | `/readyz` | Kubernetes readiness (`503` until initialized) |
| `GET` | `/metrics` | Prometheus scrape |

Successful completions include diagnostic headers: `X-Router-Tier`, `X-Router-Confidence`, `X-Router-Cache`, `X-Router-Fallback`, `X-Router-Estimated-Savings-USD`.

## Drop-in clients

Sanitizer / llama.cpp:

```bash
# point the app's OpenAI-compatible base URL at the gateway
OPENAI_BASE_URL=http://127.0.0.1:8000/v1
UPSTREAM_TIMEOUT_SECONDS=900
```

Rights RAG:

```bash
LLM_API_BASE=http://127.0.0.1:8000/v1
LLM_API_KEY=unused-in-mock-mode
LLM_MODEL=local-llama
```

## Roadmap

| Phase | Outcome |
| --- | --- |
| **0 — Foundation** | OpenAI-compatible gateway, heuristic router, circuit breaker, cache, metrics, Docker, CI |
| **1 — Learned router** | Train in PyTorch, cost-sensitive loss, temperature scaling, ONNX export, MLflow, CI Pareto gate |
| **2 — Serving hardening** | ONNX Runtime in the gateway image, model versioning, latency budgets, canary `tau` |
| **3 — Kubernetes** | Training Jobs, gateway Deployment, readiness probes, HPA, ServiceMonitor |
| **4 — Evaluation** | Golden prompts from sanitizer + RAG, Pareto sweep of `tau`, published cost/quality report |

## License

MIT. See [`LICENSE`](LICENSE).
