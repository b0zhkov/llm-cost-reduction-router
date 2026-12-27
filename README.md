# LLM Cost Reduction Router

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

An OpenAI-compatible gateway that routes Chat Completions across a cheap **local** tier and a stronger **frontier** tier. The goal is lower spend at a controlled quality point, not a silent quality drop and not an always-frontier bill.

Phase 0 ships the production-shaped foundation: typed FastAPI gateway, heuristic router behind a stable protocol, circuit breaker, cache, Prometheus metrics, multi-stage non-root Docker, and CI. Phase 1 trains a calibrated router in PyTorch (tiny CPU backbone for CI, DeBERTa/ModernBERT/XLM-R for GPU), fits temperature scaling, exports ONNX, and gates Pareto regressions. Phase 2 serves that ONNX artifact from a dedicated `router-service` microservice and adds shadow/canary rollouts on the gateway request path. **Phase 3** packages the stack as a Helm chart, provisions clusters with Terraform, and proves the release on a live `kind` cluster in CI.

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
│  cache → ONNX router-service (or heuristic│
│  fallback) → tau + circuit breaker        │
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
  canary[CanaryShadowRouter]
  v1[router-service v1]
  v2[router-service v2]
  heuristic[HeuristicRouter fallback]
  tau[Pareto threshold tau]
  cb[Local circuit breaker]
  local[Local OpenAI-compatible backend]
  frontier[Frontier OpenAI-compatible backend]
  prom[Prometheus /metrics]

  client -->|POST /v1/chat/completions| gw
  gw --> cache
  cache -->|miss| canary
  canary -->|score| v1
  canary -.->|shadow or canary weight| v2
  canary -->|timeout / open circuit| heuristic
  canary --> tau
  tau --> cb
  cb -->|LOCAL| local
  cb -->|FRONTIER or local failure| frontier
  local -->|error or timeout| frontier
  gw --> prom
  v1 --> prom
```

Decision records:

- [ADR-001](docs/adr/ADR-001-calibrated-tiered-routing.md) — calibrated routing and the Cost-Quality Pareto threshold `tau`
- [ADR-002](docs/adr/ADR-002-onnx-serving-and-multistage-docker.md) — PyTorch training, ONNX serving, multi-stage non-root images
- [ADR-003](docs/adr/ADR-003-kubernetes-jobs-vs-deployments.md) — training Jobs vs inference Deployments, probes, and HPA
- [ADR-004](docs/adr/ADR-004-cost-sensitive-loss-and-temperature-scaling.md) — cost-sensitive loss, temperature scaling, and leakage-free splits
- [ADR-005](docs/adr/ADR-005-onnx-router-microservice-and-canary-routing.md) — dedicated ONNX `router-service`, shadow/canary rollouts, heuristic fallback
- [ADR-006](docs/adr/ADR-006-kubernetes-helm-terraform-and-kind-ci.md) — Helm overlays, probes, HPA/PDB, NetworkPolicy, Terraform, and `kind` CI

## Quickstart

Python 3.11+ is required. Default `BACKEND_MODE=mock` needs no API keys. Leave `ROUTER_SERVICE_URL` empty to keep the Phase 0 heuristic in-process.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,serve]"
cp .env.example .env

pytest
uvicorn llm_router.gateway.app:app --host 0.0.0.0 --port 8000
```

Score with the ONNX microservice (bootstrap trains the tiny bundle if no artifact is mounted):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,train,serve]"
ROUTER_AUTO_BOOTSTRAP=true llm-router-scorer
# in another shell
ROUTER_SERVICE_URL=http://127.0.0.1:8001 uvicorn llm_router.gateway.app:app --port 8000
```

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8001/readyz
curl -s http://127.0.0.1:8000/v1/models
curl -sD - http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local-llama","messages":[{"role":"user","content":"Say hello in one sentence."}],"temperature":0}'
```

Compose stack (gateway + `router-service` + Redis + Prometheus). The router image bootstraps a tiny ONNX bundle at build time so `.onnx` weights stay out of git:

```bash
docker compose up --build
```

Optional profiles:

```bash
# shadow/canary a second scorer on :8002
ROUTER_CANARY_URL=http://router-service-v2:8001 ROUTER_CANARY_WEIGHT=0.1 ROUTER_SHADOW_ENABLED=true \
  docker compose --profile canary up --build

# local llama.cpp on an 8 GB GPU (place a GGUF under ./models/gguf)
BACKEND_MODE=http docker compose --profile local-gpu up --build
```

- Gateway: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- Router service: [http://127.0.0.1:8001](http://127.0.0.1:8001)
- Prometheus: [http://127.0.0.1:9090](http://127.0.0.1:9090)
- Metrics: [http://127.0.0.1:8000/metrics](http://127.0.0.1:8000/metrics) and [http://127.0.0.1:8001/metrics](http://127.0.0.1:8001/metrics)

Live checks:

```bash
ruff check .
ruff format --check .
mypy src
pytest --cov=llm_router
docker build -f docker/gateway.Dockerfile -t llm-cost-reduction-router:local .
docker build -f docker/router.Dockerfile -t llm-cost-reduction-router-scorer:local .
```

Phase 1 training (CPU tiny backbone for CI; install PyTorch from the CPU wheel index):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,train,serve]"
llm-router-train --mode tiny --output-dir models/tiny-router
llm-router-eval --artifacts models/tiny-router --report-dir eval/reports --gate
```

Production GPU training uses the `hf` extra and a supported backbone (`microsoft/deberta-v3-small`, `answerdotai/ModernBERT-base`, or `xlm-roberta-base`). The training image is `docker/training.Dockerfile` and stays separate from the gateway and router-service images (ADR-002, ADR-005). CI builds that image with `--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`. Local 8 GB VRAM training can override `--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124`.

## Kubernetes (Phase 3)

Helm chart, `kind` smoke test, and Terraform live next to the Compose stack. Practical commands are in [`docs/kubernetes-guide.md`](docs/kubernetes-guide.md).

```bash
# lint / render
helm lint charts/llm-cost-router
helm template llm-cost-router charts/llm-cost-router --values charts/llm-cost-router/values-kind.yaml

# one-command local cluster: build images, kind, Helm, live HTTP checks
./scripts/kind-smoke-test.sh
```

```bash
helm upgrade --install llm-cost-router charts/llm-cost-router \
  --namespace llm-router --create-namespace \
  --values charts/llm-cost-router/values-kind.yaml
kubectl -n llm-router port-forward svc/llm-cost-router-gateway 8000:8000
```

Terraform layout:

```text
infra/terraform/modules/helm-release/     # namespace + helm_release
infra/terraform/environments/local-kind/  # kind + values-kind.yaml
infra/terraform/environments/aws-eks/     # VPC, EKS, CPU/GPU node groups
```

CI runs `helm lint` / `helm template` / kubeconform, `terraform fmt` + `validate`, and a live `kind` smoke test in addition to the existing Python, Docker, training, and ONNX jobs.

## HTTP surface

| Method | Path | Role |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` | Route, call a backend, return OpenAI-compatible JSON |
| `GET` | `/v1/models` | Advertise the local and frontier model ids |
| `GET` | `/healthz` | Kubernetes liveness |
| `GET` | `/readyz` | Kubernetes readiness (`503` until initialized) |
| `GET` | `/metrics` | Prometheus scrape |
| `POST` | `router-service:8001/score` | Calibrated ONNX escalate score |

Successful completions include diagnostic headers: `X-Router-Tier`, `X-Router-Score`, `X-Router-Variant`, `X-Router-Confidence`, `X-Router-Cache`, `X-Router-Fallback`, `X-Router-Estimated-Savings-USD`.

`POST /score` returns `{p_escalate, tier, threshold, temperature, model_version, latency_ms, calibrated}`.

## Drop-in clients

See [`examples/README.md`](examples/README.md) for the sanitizer and rights-RAG scripts.

Sanitizer / llama.cpp:

```bash
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_TIMEOUT_SECONDS=900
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
| **2 — Serving hardening** | Dedicated ONNX `router-service`, canary/shadow routing, heuristic fallback, llama.cpp Compose profile |
| **3 — Kubernetes** | Helm chart, training Job, probes, HPA/PDB, NetworkPolicy, Terraform (`kind` + EKS), live `kind` CI smoke test |
| **4 — Evaluation** | Golden prompts from sanitizer + RAG, Pareto sweep of `tau`, published cost/quality report |

## License

MIT. See [`LICENSE`](LICENSE).
