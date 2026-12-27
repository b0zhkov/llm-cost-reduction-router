# LLM Cost Reduction Router

[![CI](https://github.com/b0zhkov/llm-cost-reduction-router/actions/workflows/ci.yml/badge.svg)](https://github.com/b0zhkov/llm-cost-reduction-router/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An OpenAI-compatible gateway that routes Chat Completions across a cheap **local** tier and a stronger **frontier** tier. The goal is lower spend at a controlled quality point, not a silent quality drop and not an always-frontier bill.

Phase 0 ships the production-shaped foundation: typed FastAPI gateway, heuristic router behind a stable protocol, circuit breaker, cache, Prometheus metrics, multi-stage non-root Docker, and CI. Phase 1 trains a calibrated router in PyTorch (tiny CPU backbone for CI, DeBERTa/ModernBERT/XLM-R for GPU), fits temperature scaling, exports ONNX, and gates Pareto regressions. Phase 2 serves that ONNX artifact from a dedicated `router-service` microservice and adds shadow/canary rollouts. Phase 3 packages the stack as a Helm chart, provisions clusters with Terraform, and proves the release on a live `kind` cluster in CI. Phase 4 adds Prometheus/Grafana alerting, k6/Locust load tests, and 8 GB VRAM QLoRA post-training for the local models. **Phase 5** syncs the trained Pareto `tau` into serving, adds OpenAI SSE streaming with TTFT metrics, and ships live-eval / QLoRA verified-run harnesses.

## Problem

Two existing apps already speak OpenAI Chat Completions:

- [`ai_sanitizator-main`](https://github.com/b0zhkov/ai_sanitizator-main) — sanitizes and rewrites text. Local llama.cpp rewrites can run for minutes and send extra fields such as `chat_template_kwargs`, `n`, and `min_p`.
- [`user-rights-rag-system`](https://github.com/b0zhkov/user-rights-rag-system) — bilingual legal RAG. Point `LLM_API_BASE` at this gateway (`…/v1`) and keep the same Chat Completions client.

Always calling a frontier API is simple and expensive. Always calling a local model is cheap until a hard prompt fails. This service is the drop-in hop in front of both backends.

Unknown request fields pass through unchanged so llama.cpp sampling parameters survive the hop. `UPSTREAM_TIMEOUT_SECONDS` defaults to 120 and can be raised to 900 for long sanitizer rewrites.

## Architecture

```mermaid
flowchart TB
  subgraph clients [Clients]
    sanitizer[ai_sanitizator-main]
    rag[user-rights-rag-system]
    sdk[OpenAI SDK / curl]
  end

  subgraph serving [Serving path]
    gw[FastAPI gateway]
    cache[(Redis or in-memory cache)]
    canary[CanaryShadowRouter]
    onnx[ONNX router-service]
    heuristic[Heuristic fallback]
    tau[Pareto threshold tau]
    cb[Local circuit breaker]
    local[Local LLM llama.cpp]
    frontier[Frontier LLM]
  end

  subgraph observe [Observability and platform]
    prom[Prometheus / Alertmanager]
    grafana[Grafana]
    k8s[Kubernetes Helm Terraform]
  end

  subgraph train [Training]
    torch[PyTorch router + MLflow]
    qlora[QLoRA 8 GB VRAM SFT then DPO]
  end

  sanitizer --> gw
  rag --> gw
  sdk --> gw
  gw --> cache
  cache -->|miss| canary
  canary -->|score| onnx
  canary -->|timeout / open circuit| heuristic
  canary --> tau
  tau --> cb
  cb -->|local| local
  cb -->|frontier or local failure| frontier
  local -->|error or timeout| frontier
  gw --> prom
  onnx --> prom
  prom --> grafana
  k8s --- gw
  k8s --- onnx
  torch -->|ONNX export| onnx
  qlora -->|local adapters / GGUF| local
```

## Decision records

| ADR | Decision |
| --- | --- |
| [ADR-001](docs/adr/ADR-001-calibrated-tiered-routing.md) | Calibrated routing and the Cost-Quality Pareto threshold `tau` |
| [ADR-002](docs/adr/ADR-002-onnx-serving-and-multistage-docker.md) | PyTorch training, ONNX serving, multi-stage non-root images |
| [ADR-003](docs/adr/ADR-003-kubernetes-jobs-vs-deployments.md) | Training Jobs vs inference Deployments, probes, and HPA |
| [ADR-004](docs/adr/ADR-004-cost-sensitive-loss-and-temperature-scaling.md) | Cost-sensitive loss, temperature scaling, and leakage-free splits |
| [ADR-005](docs/adr/ADR-005-onnx-router-microservice-and-canary-routing.md) | Dedicated ONNX `router-service`, shadow/canary rollouts, heuristic fallback |
| [ADR-006](docs/adr/ADR-006-kubernetes-helm-terraform-and-kind-ci.md) | Helm overlays, probes, HPA/PDB, NetworkPolicy, Terraform, and `kind` CI |
| [ADR-007](docs/adr/ADR-007-qlora-observability-load-testing.md) | 8 GB VRAM QLoRA, Prometheus/Grafana alerts, and k6/Locust load validation |
| [ADR-008](docs/adr/ADR-008-sse-streaming-and-ttft.md) | OpenAI-compatible SSE passthrough and TTFT observability |

## Offline benchmark (Phase 1/2 evaluation pipeline)

Numbers below are the committed held-out report in [`eval/reports/router_baseline.md`](eval/reports/router_baseline.md), produced by `llm-router-eval` on the bilingual routing benchmark (60 held-out examples). They are offline quality/cost measurements, not live production traffic.

Held-out AUROC **0.923**, temperature **1.2090**, ECE **0.0777**, Brier **0.1137**. The regression gate requires quality retention ≥ 95%.

| Policy | tau | local_rate | cost_savings_pct | quality_retention_pct | AUROC | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| learned_router | 0.55 | 0.467 | 19.90 | 95.33 | 0.923 | 0.828 |
| always_frontier | n/a | 0.000 | 0.00 | 100.00 | n/a | n/a |
| always_local | n/a | 1.000 | 86.09 | 76.66 | n/a | n/a |
| heuristic_router | 0.65 | 0.900 | 71.45 | 80.97 | 0.643 | 0.714 |

Pareto sweep of `tau` on the same split (learned router):

| tau | local_rate | cost_savings_pct | quality_retention_pct | F1 |
| --- | --- | --- | --- | --- |
| 0.15 | 0.633 | 34.02 | 90.74 | 0.824 |
| 0.25 | 0.567 | 24.95 | 93.57 | 0.875 |
| 0.40 | 0.500 | 21.77 | 94.54 | 0.833 |
| 0.55 | 0.467 | 19.90 | 95.33 | 0.828 |
| 0.65 | 0.450 | 17.91 | 96.12 | 0.842 |
| 0.80 | 0.300 | 8.55 | 98.10 | 0.708 |

The operating point `tau=0.55` is the lowest threshold that still clears 95% quality retention on this **held-out test** report. Full curve: [`eval/reports/router_baseline.json`](eval/reports/router_baseline.json).

`llm-router-train` writes the **validation-set** Pareto `optimal_tau` and `quality_retention_target` into `router_metadata.json`. Serving loads that value unless `ROUTER_THRESHOLD` is set explicitly. The test-set operating point stays in the evaluation report as `eval_optimal_tau` so the live threshold does not leak held-out labels.

## Quickstart

Python 3.11+ is required. Default `BACKEND_MODE=mock` needs no API keys. Leave `ROUTER_SERVICE_URL` empty to keep the Phase 0 heuristic in-process.

### Local Python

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

### Docker Compose

The router image bootstraps a tiny ONNX bundle at build time so `.onnx` weights stay out of git:

```bash
docker compose up --build
```

Optional profiles:

```bash
# Prometheus + Alertmanager + Grafana (dashboard on :3000)
docker compose --profile observability up --build

# shadow/canary a second scorer on :8002
ROUTER_CANARY_URL=http://router-service-v2:8001 ROUTER_CANARY_WEIGHT=0.1 ROUTER_SHADOW_ENABLED=true \
  docker compose --profile canary up --build

# local llama.cpp on an 8 GB GPU (place a GGUF under ./models/gguf)
BACKEND_MODE=http docker compose --profile local-gpu up --build
```

- Gateway: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- Router service: [http://127.0.0.1:8001](http://127.0.0.1:8001)
- Prometheus (`observability` profile): [http://127.0.0.1:9090](http://127.0.0.1:9090)
- Grafana (`observability` profile): [http://127.0.0.1:3000](http://127.0.0.1:3000)
- Metrics: [http://127.0.0.1:8000/metrics](http://127.0.0.1:8000/metrics) and [http://127.0.0.1:8001/metrics](http://127.0.0.1:8001/metrics)

Grafana anonymous access is Viewer; local admin is `admin` / `admin`. Change that before any shared deployment.

### Kubernetes (`kind` + Helm + Terraform)

Practical commands are in [`docs/kubernetes-guide.md`](docs/kubernetes-guide.md).

```bash
helm lint charts/llm-cost-router
helm template llm-cost-router charts/llm-cost-router --values charts/llm-cost-router/values-kind.yaml
./scripts/kind-smoke-test.sh
```

```bash
helm upgrade --install llm-cost-router charts/llm-cost-router \
  --namespace llm-router --create-namespace \
  --values charts/llm-cost-router/values-kind.yaml
kubectl -n llm-router port-forward svc/llm-cost-router-gateway 8000:8000
```

```text
infra/terraform/modules/helm-release/     # namespace + helm_release
infra/terraform/environments/local-kind/  # kind + values-kind.yaml
infra/terraform/environments/aws-eks/     # VPC, EKS, CPU/GPU node groups
```

### Load testing

```bash
docker compose up --build -d
./scripts/run-loadtest.sh
# or: locust -f loadtests/locustfile.py --host http://127.0.0.1:8000
```

Against `kind`, port-forward the gateway and watch HPA in another terminal:

```bash
BASE_URL=http://127.0.0.1:8000 TARGET=kind ./scripts/run-loadtest.sh
kubectl -n llm-router get hpa -w
```

`loadtests/k6_mixed_workload.js` posts mixed English and Bulgarian easy/hard prompts, including `stream: true` calls, checks `X-Router-Tier` and `X-Router-Variant`, and enforces p95 / error-rate thresholds.

### Live Grafana dashboard (Compose observability)

The screenshots below were captured from a real `docker compose --profile observability` stack after mixed buffered and `stream: true` traffic plus the k6 workload. They are live Prometheus scrapes, not mock panels.

![Live Grafana dashboard after mixed Compose load](docs/assets/grafana-dashboard-live.png)

![Live streaming TTFT p50/p95 panel](docs/assets/grafana-ttft-live.png)

k6 summary from that run (`docs/assets/k6-summary.txt`):

```text
checks.........................: 100.00% 7504 out of 7504
http_req_duration..............: avg=27.68ms  min=970.45µs med=3.2ms    max=224.43ms p(90)=77.83ms  p(95)=91.93ms
http_req_failed................: 0.00%   0 out of 1876
http_reqs......................: 1876    23.399955/s
llm_router_chat_latency_ms.....: avg=27.68ms  min=970.45µs med=3.2ms    max=224.43ms p(90)=77.83ms  p(95)=91.93ms
llm_router_escalation_share....: 83.95%  1575 out of 1876
llm_router_header_contract.....: 100.00% 1876 out of 1876
llm_router_local_tier_share....: 16.04%  301 out of 1876
```

Recapture locally with `./scripts/capture-observability-screenshots.sh`.

### QLoRA on 8 GB VRAM

```bash
pip install -e ".[dev]"
llm-router-qlora --config configs/qlora_8gb.yaml --dry-run
```

Live SFT → DPO needs a CUDA GPU and the optional extra (kept out of `[train]` and `[serve]`):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[qlora]"
llm-router-qlora --config configs/qlora_8gb.yaml --stage sft --dataset data/sft_sample.jsonl
llm-router-qlora --config configs/qlora_8gb.yaml --stage dpo --dataset data/dpo_sample.jsonl \
  --output-dir models/qlora-dpo
```

See [`docs/qlora-8gb-vram-guide.md`](docs/qlora-8gb-vram-guide.md) for NF4 double quantization, paged AdamW, OOM debugging, and the one-command verified GPU report (`./scripts/run-qlora-8gb-verified.sh`).

### Live empirical benchmark (EN + BG)

The 420-row CI benchmark stays synthetic so the Pareto gate is deterministic. For a live interview-defense slice:

```bash
llm-router-live-eval --dry-run
python scripts/run-live-benchmark.py --stream \
  --cheap-base-url "$CHEAP_BASE_URL" --strong-base-url "$STRONG_BASE_URL" \
  --judge-base-url "$JUDGE_BASE_URL" --router-url http://127.0.0.1:8001
```

The 80-prompt dataset is [`data/real_world_prompts_en_bg.jsonl`](data/real_world_prompts_en_bg.jsonl). [`docs/live-benchmark-report.md`](docs/live-benchmark-report.md) is a template until a real endpoint run fills it.

### Router training (Phase 1)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,train,serve]"
llm-router-train --mode tiny --output-dir models/tiny-router
llm-router-eval --artifacts models/tiny-router --report-dir eval/reports --gate
```

Production GPU training uses the `hf` extra and a supported backbone (`microsoft/deberta-v3-small`, `answerdotai/ModernBERT-base`, or `xlm-roberta-base`). The training image is `docker/training.Dockerfile` and stays separate from the gateway and router-service images (ADR-002, ADR-005).

Live checks:

```bash
ruff check .
ruff format --check .
mypy src
pytest --cov=llm_router
```

## HTTP surface

| Method | Path | Role |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` | Route, call a backend, return JSON or `text/event-stream` when `stream: true` |
| `GET` | `/v1/models` | Advertise the local and frontier model ids |
| `GET` | `/healthz` | Kubernetes liveness |
| `GET` | `/readyz` | Kubernetes readiness (`503` until initialized) |
| `GET` | `/metrics` | Prometheus scrape |
| `GET` | `router-service:8001/metadata` | Serving `optimal_tau`, temperature, and model version |
| `POST` | `router-service:8001/score` | Calibrated ONNX escalate score |

Successful completions include diagnostic headers: `X-Router-Tier`, `X-Router-Score`, `X-Router-Variant`, `X-Router-Confidence`, `X-Router-Cache`, `X-Router-Fallback`, `X-Router-Estimated-Savings-USD`.

`POST /score` returns `{p_escalate, tier, threshold, temperature, model_version, latency_ms, calibrated}`.

## Drop-in clients

See [`examples/README.md`](examples/README.md) for the sanitizer and rights-RAG scripts.

`ai_sanitizator-main`:

```bash
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_TIMEOUT_SECONDS=900
UPSTREAM_TIMEOUT_SECONDS=900
python examples/ai_sanitizator_integration.py
```

`user-rights-rag-system`:

```bash
LLM_API_BASE=http://127.0.0.1:8000/v1
LLM_API_KEY=unused-in-mock-mode
LLM_MODEL=local-llama
python examples/user_rights_rag_integration.py
```

## Roadmap

| Phase | Outcome |
| --- | --- |
| **0 — Foundation** | OpenAI-compatible gateway, heuristic router, circuit breaker, cache, metrics, Docker, CI |
| **1 — Learned router** | Train in PyTorch, cost-sensitive loss, temperature scaling, ONNX export, MLflow, CI Pareto gate |
| **2 — Serving hardening** | Dedicated ONNX `router-service`, canary/shadow routing, heuristic fallback, llama.cpp Compose profile |
| **3 — Kubernetes** | Helm chart, training Job, probes, HPA/PDB, NetworkPolicy, Terraform (`kind` + EKS), live `kind` CI smoke test |
| **4 — Observability and post-training** | Prometheus alerts, Grafana dashboard, k6/Locust load tests, 8 GB VRAM QLoRA SFT → DPO |
| **5 — Serving polish** | Metadata-driven `optimal_tau`, SSE streaming + TTFT, live EN+BG eval harness, verified QLoRA GPU reporter |

## License

MIT. See [`LICENSE`](LICENSE).
