# ADR-005: Decouple ONNX routing into a dedicated microservice with shadow and canary rollouts

- Status: Accepted
- Date: 2026-12-27
- Deciders: Georgi Bozhkov

## Context

ADR-002 chose ONNX Runtime over in-process PyTorch and sketched serving the encoder **inside the gateway process**. That was the right train/serve split for Phase 1, when the artifact did not yet sit on the request path. Phase 2 puts a calibrated ONNX router in front of every Chat Completions call from `ai_sanitizator-main` and `user-rights-rag-system`. Three production constraints now dominate:

1. **Independent scale.** Gateway replicas are I/O bound: cache lookups, upstream llama.cpp / frontier HTTP, and long sanitizer timeouts (up to 900s). Router inference is CPU bound and wants a `<10ms` budget. Coupling them forces every gateway replica to carry an ONNX session, a tokenizer, and a CPU reservation even when the bottleneck is waiting on a backend.
2. **Image and failure isolation.** Loading PyTorch weights in-process would pull training wheels into the request path. Even ONNX Runtime plus NumPy is extra surface on a process whose job is OpenAI-compatible proxying. A bad model file, a tokenizer mismatch, or an ONNX Runtime crash must not take down Chat Completions; the gateway still has the Phase 0 heuristic.
3. **Zero-downtime model rollouts.** A new `router.onnx` is not safe to promote on faith. Operators need measured v1-vs-v2 agreement, score deltas, and disagreement rates on live traffic **before** the new artifact owns the routing decision. In-process reload cannot split traffic or shadow a candidate without mixing two sessions, two calibrations, and two failure domains in one process.

Keeping ONNX inside the gateway would also make canary `tau` experiments and model-version rollbacks a gateway redeploy. That couples two release cadences that should move independently: gateway HTTP/compat changes versus router weights.

## Decision

Phase 2 serves the calibrated router as a dedicated **`router-service`** microservice and keeps the gateway as an OpenAI-compatible hop.

### 1. Dedicated ONNX `router-service`

`router-service` is a slim FastAPI process that:

- loads a Phase 1 export (`router.onnx` + `router_metadata.json` with `temperature`, `threshold` / `optimal_tau`, `model_version`, and tokenizer/vocab config);
- runs calibrated CPU `onnxruntime` inference on `POST /score`;
- exposes `/healthz`, `/readyz` (ready only after the ONNX session is loaded), and `/metrics`.

The runtime image installs **only** the ONNX inference stack (FastAPI, `onnxruntime`, NumPy). PyTorch stays in the training image and, optionally, in a **bootstrap builder stage** that materializes a tiny deterministic bundle so Compose and CI start without committing `.onnx` binaries. The final runtime stage never contains PyTorch.

The gateway talks to `router-service` over the internal Docker / cluster network through `HttpOnnxRouter`, which implements `RouterProtocol`. Scoring stays behind that protocol so Phase 0 tests and the heuristic fallback keep working.

### 2. Shadow and canary routing

`CanaryShadowRouter` sits in the gateway and supports two complementary rollout modes:

- **Canary** (`ROUTER_CANARY_URL`, `ROUTER_CANARY_WEIGHT` in `[0, 1]`): a deterministic hash of request id or prompt, or a configured split, sends a fraction of live decisions to v2. Prometheus records `router_canary_requests_total{variant}`.
- **Shadow** (`ROUTER_SHADOW_ENABLED=true`): the primary (v1) decision is returned immediately; an `asyncio` task scores the same prompt on v2 without adding latency to the client. Comparisons emit `router_shadow_comparisons_total{outcome}` (`agree`, `disagree`, `error`) and a `router_shadow_score_delta` histogram.

Promotion is an operator action after those series look healthy. Rollback is a weight change or a URL swap, not a gateway rebuild.

### 3. Graceful degradation

If `router-service` is down, slow (`ROUTER_TIMEOUT_MS`, default 150), unready, or the circuit breaker is open, the gateway falls back to `HeuristicRouter` and records `router_service_fallback_total{reason}`. Chat Completions continue. Availability of the OpenAI-compatible hop is not traded for a routing experiment (ADR-001).

Diagnostic response headers (`X-Router-Tier`, `X-Router-Score`, `X-Router-Variant`, `X-Router-Fallback`) stay additive. JSON bodies remain OpenAI-compatible, and llama.cpp `extra="allow"` passthrough (`chat_template_kwargs`, `min_p`, `n`) is unchanged.

## Alternatives considered

| Alternative | Why it was rejected |
| --- | --- |
| Load PyTorch weights in the gateway | Training stack on the request path, CUDA/CPU wheel matrix, large images, slow cold start. Contradicts ADR-002. |
| ONNX Runtime in-process in the gateway (ADR-002 Phase 1 sketch) | Couples CPU inference to I/O-bound gateway replicas, bloats the gateway image, and cannot shadow or canary a second model version without two sessions in one process. |
| Reload a new ONNX file in-process | No measured v1-vs-v2 agreement before promotion; a bad artifact becomes a gateway outage. |
| Always-on dual scoring (wait for both v1 and v2) | Adds candidate latency to every request. Shadow must be non-blocking. |
| Fail closed when `router-service` is unavailable | Breaks sanitizer and RAG clients. Heuristic fallback preserves the Phase 0 contract. |

## Consequences

- The gateway image stays free of PyTorch **and** of ONNX Runtime. Horizontal scaling of `/v1/chat/completions` and of `/score` are independent Deployments (ADR-003).
- Router artifacts are versioned deployables (`model_version` on every `/score` response and a Prometheus gauge). Gateway releases do not ship weights.
- Canary and shadow metrics are the promotion gate for v2, not a silent in-process swap.
- `ROUTER_AUTO_BOOTSTRAP=true` may train/export the tiny CI bundle into a local cache when no artifact is mounted; production mounts a Phase 1 export and leaves bootstrap off.
- `.onnx` binaries stay out of git. Compose and CI either mount/build an artifact or bootstrap one at image-build / process-start time.
- ADR-002 still holds for train-in-PyTorch / serve-with-ONNX and for multi-stage non-root images. This ADR supersedes only the "ONNX inside the gateway process" serving location.
