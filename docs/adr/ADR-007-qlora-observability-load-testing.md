# ADR-007: QLoRA on 8 GB VRAM, Prometheus/Grafana alerting, and k6/Locust load validation

- Status: Accepted
- Date: 2026-12-27
- Deciders: Georgi Bozhkov

## Context

Phases 0–3 shipped an OpenAI-compatible gateway, a calibrated ONNX router, canary/shadow rollouts, and a Helm/Terraform/`kind` platform. Phase 4 has to make three remaining production questions answerable without a 24 GB training card or a vendor APM contract:

1. Can the **local** 3B–4B models used by `ai_sanitizator-main` and `user-rights-rag-system` (Gemma / Qwen / BgGPT class) be post-trained on a consumer **8 GB** GPU?
2. Can operators see cost, latency, fallback, and calibration drift from the metrics the gateway and `router-service` already export?
3. Can HPA and SLO claims be reproduced with a mixed English + Bulgarian workload instead of a one-off `curl` loop?

Three weaker defaults show up immediately:

- **Full fine-tuning or fp16 LoRA** of a 3B–4B causal LM. Weight memory alone consumes or exceeds an 8 GB card before optimizer state or activations are counted.
- **Ad-hoc log scraping or a hosted APM SaaS.** Logs do not give histogram quantiles, and a vendor agent couples the cost router to a paid backend the Helm chart does not own.
- **A single-threaded bash benchmark.** It cannot hold a target RPS, mix easy/hard bilingual prompts, or emit p95 latency and escalation share that HPA watches.

## Decision

Phase 4 post-trains local models with **QLoRA** (4-bit NF4 + double quantization + LoRA adapters + paged 8-bit AdamW + gradient checkpointing, SFT then DPO), observes the live stack with **Prometheus + Grafana + Alertmanager rules**, and validates latency, cost mix, and HPA with **k6 and Locust**.

### 1. Why QLoRA on 8 GB VRAM, not full fine-tuning or fp16 LoRA

The local tier is a 3B–4B instruct model served later as GGUF on the same class of GPU (`docker compose --profile local-gpu`). Training has to fit that card. Memory below uses **GiB** (`bytes / 1024³`) and a **3.8B-parameter** decoder (hidden ≈ 3072, 28 layers) as the planning model for Gemma/Qwen/BgGPT-class weights.

Bytes per parameter (weights only):

| Format | Bytes / param | 3.8B weights |
| --- | --- | --- |
| fp32 | 4 | 14.16 GiB |
| fp16 / bf16 | 2 | 7.08 GiB |
| int8 | 1 | 3.54 GiB |
| NF4 4-bit | 0.5 | 1.77 GiB |
| NF4 + scale overhead, no double quant | 0.5 + 4/64 = 0.5625 | 1.99 GiB |
| NF4 + double quant (8-bit scales) | ≈ 0.5 + 1/64 + 4/(64×256) ≈ 0.516 | 1.83 GiB |

**Full fine-tuning (fp16 weights + fp16 grads + fp32 AdamW moments)** for 3.8B parameters:

```text
weights      3.8e9 × 2 B  =  7.08 GiB
gradients    3.8e9 × 2 B  =  7.08 GiB
AdamW m, v   3.8e9 × 8 B  = 28.32 GiB
-----------------------------------------
optimizer+weights alone     42.48 GiB
```

Activations and CUDA context sit on top of that. An 8 GB card cannot start the run.

**fp16 LoRA** freezes the base and trains adapters, but the frozen base is still stored in fp16:

```text
frozen fp16 base                 7.08 GiB
LoRA adapters (r=16, ~19M)       0.04 GiB
8-bit AdamW on adapters          0.04 GiB
activations (seq=1024, ckpt)    ~0.8–1.5 GiB
CUDA / fragmentation / logits   ~1.0–1.5 GiB
-----------------------------------------
total                           ~9.0–10.1 GiB  → over 8 GB
```

The 7.08 GiB base already leaves less than 1 GiB of headroom. Sequence length 1024 with sanitizer-style rewrites OOMs before the first optimizer step on many 8 GB SKUs (usable memory is often ~7.4–7.8 GiB after the driver).

**QLoRA (this ADR)** stores the frozen base in 4-bit NF4 with double quantization, trains LoRA adapters, pages optimizer state, and checkpoints activations:

```text
NF4 + double-quant base          1.83 GiB
LoRA adapters fp16 (r=16)        0.04 GiB
paged AdamW 8-bit on adapters    0.04 GiB   (CPU-paged spikes do not pin VRAM)
activations, grad checkpointing  0.9 GiB    (batch=1, seq=1024)
logits + KV/CUDA overhead        1.3 GiB
-----------------------------------------
total                           ~4.1 GiB   → fits 8 GB with margin
```

`estimate_vram_gb()` in `src/llm_router/training/qlora.py` implements this breakdown (`weights_gb`, `lora_adapters_gb`, `optimizer_gb`, `activations_gb`, `kv_and_overhead_gb`, `total_gb`, `fits_budget`) so a dry-run can refuse a config that would OOM **before** any GPU package is imported.

Training is two stages, not one:

1. **SFT** on bilingual rewrite / RAG completions (`data/sft_sample.jsonl`) so the local model follows sanitizer and rights-RAG formats.
2. **DPO** on `chosen` vs `rejected` pairs (`data/dpo_sample.jsonl`) so preference alignment does not require a reward model or a second full-precision copy of the network.

`--dry-run` validates config, dataset schema, and the 8 GB budget with zero `transformers` / `peft` / `trl` / `bitsandbytes` dependency. Live training is opt-in via the `[qlora]` extra so `[train]` and `[serve]` stay slim (ADR-002, ADR-005).

### 2. Why Prometheus + Grafana + Alertmanager rules, not log scraping or vendor APM

The gateway and `router-service` already export Prometheus series (`llm_router_*`, `router_service_*`, `router_shadow_*`, `router_canary_*`). Phase 4 treats those names as the contract:

- **Prometheus** scrapes `gateway:8000/metrics` and `router-service:8001/metrics` on a fixed interval and evaluates PromQL alerts. Histogram buckets already exist for decision, upstream, request, and ONNX score latency, so p95/p99 are queries, not log parsers.
- **Alertmanager rules** (`deploy/prometheus/alerts.yml`) fire on escalation-rate spikes (frontier share / cost surge), gateway p95 SLO breach, ONNX p95 or error-rate spikes, circuit-breaker open / heuristic fallback spikes, and shadow disagreement (calibration drift).
- **Grafana** auto-provisions the Prometheus datasource and an importable dashboard for request rate by tier, estimated savings %, escalation rate, latency quantiles, cache hit rate, fallback rate, and shadow disagreement.

Rejected alternatives:

| Alternative | Why it loses |
| --- | --- |
| `grep` / Loki-only log scraping | No native histogram quantiles; escalation share and p95 become fragile regexes; alerts lag the request path. |
| Vendor SaaS APM | Paid agent, data leaves the cluster, Helm/Terraform would need a second control plane, and the metric names would be remapped away from `metrics.py`. |
| Custom `/debug` JSON polled by a cron | Reimplements scrape, retention, and alerting; HPA and on-call already speak Prometheus. |
| Grafana Cloud only, no local Prometheus | Breaks `docker compose --profile observability` and air-gapped `kind` demos. |

Compose keeps Prometheus and Grafana behind the optional `observability` profile so the default `docker compose up` path stays the Phase 2/3 serving stack. Kubernetes continues to scrape `/metrics`; the same PromQL works once a ServiceMonitor or static scrape is pointed at the chart Services.

### 3. Why k6 + Locust for latency, cost, and HPA validation

HPA on the gateway and `router-service` (ADR-006) is CPU/RPS driven. A realistic check needs concurrent clients, a mixed prompt distribution, and recorded SLOs.

- **k6** (`loadtests/k6_mixed_workload.js`) is the CI-friendly, threshold-gated runner: mixed EN+BG easy/hard Chat Completions, checks on `X-Router-Tier` and `X-Router-Variant`, custom `Rate` / `Trend` metrics for local share, escalation share, and p95 latency.
- **Locust** (`loadtests/locustfile.py`) is the Python counterpart for engineers who already live in this repo's toolchain and want a web UI or distributed workers without learning k6's JS API.
- **`scripts/run-loadtest.sh`** targets Compose (`:8000`) or a `kind`/Helm gateway and documents `kubectl -n llm-router get hpa -w` so replica changes are observed next to the load run.

A single `curl` or `hey` invocation cannot assert header contracts, cannot keep a bilingual mix, and cannot fail a job when p95 or error rate crosses the same SLO the Prometheus alerts encode.

## Alternatives considered

| Alternative | Why it was rejected |
| --- | --- |
| Full fp16/bf16 fine-tuning of the 3B–4B local model | ≥42 GiB optimizer+weight footprint for 3.8B; impossible on 8 GB. |
| fp16 LoRA without quantization | Frozen base ≈ 7.08 GiB; activations push the run over 8 GB. |
| 8-bit LLM.int8 LoRA as the default | Fits more often than fp16, but NF4 + double quant leaves more room for seq=1024 sanitizer samples and DPO's extra forward passes. |
| QLoRA SFT only, skip DPO | Leaves rewrite preference (human vs AI-sounding) to SFT likelihood, which is a weaker signal for `ai_sanitizator-main`. |
| Log-based cost dashboards | Cannot compute `histogram_quantile` or frontier share from counters already exported. |
| Hosted APM | Vendor lock-in; metric names would drift from `src/llm_router/**/metrics.py`. |
| Locust only | Fine for interactive runs; k6 thresholds are the repeatable SLO gate. |
| k6 only | Excludes Python-native load generation next to the FastAPI stack. |

## Consequences

- `llm-router-qlora --dry-run` is the supported way to prove an 8 GB config before installing `[qlora]`.
- Live QLoRA requires a CUDA GPU and the `[qlora]` extra; CI never downloads bitsandbytes or 4-bit weights.
- Prometheus alert and Grafana panel expressions may only use metric names defined in `src/llm_router/observability/metrics.py` and `src/llm_router/router_service/metrics.py` (plus histogram suffixes `_bucket` / `_sum` / `_count`).
- `docker compose --profile observability up` is the local scrape + dashboard path; default Compose stays unchanged for serving-only loops.
- Load tests are documentation and operator tools; they are not a substitute for the existing `kind` smoke test.
- ADR-001 `tau`, ADR-005 shadow disagreement, and ADR-006 HPA remain the control knobs; Phase 4 makes their effects measurable.
