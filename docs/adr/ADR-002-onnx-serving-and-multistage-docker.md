# ADR-002: Train in PyTorch, serve the router with ONNX Runtime in multi-stage non-root images

- Status: Accepted
- Date: 2026-12-26
- Deciders: Georgi Bozhkov

## Context

The long-term router is a fine-tuned DeBERTa or ModernBERT encoder. Training needs the PyTorch ecosystem: tokenizers, mixed precision, experiment tracking, and GPU kernels. Inference on the request path needs the opposite properties: small images, fast cold start, CPU-friendly latency, and a narrow attack surface.

Shipping the training stack into the gateway container would pull CUDA wheels, compilers, and hundreds of megabytes of unused training code into every replica. That slows Kubernetes rollouts, enlarges the CVE surface, and couples gateway releases to training framework upgrades.

## Decision

Split the lifecycle:

1. **Train in PyTorch** (Phase 1 Jobs). Keep the full training stack in a dedicated image that never serves user traffic.
2. **Export to ONNX** after calibration. The serving artifact is a frozen graph plus tokenizer files, versioned independently of the gateway.
3. **Serve with ONNX Runtime** inside the gateway process (Phase 1+). ONNX Runtime loads the encoder, produces logits, and the existing calibration + `tau` path turns those logits into a `RoutingDecision`.
4. **Package the gateway as a multi-stage Docker image**:
   - builder stage on `python:3.11-slim` installs the package into an isolated prefix;
   - runtime stage copies only that prefix, drops to a non-root `appuser`, and exposes a `HEALTHCHECK` against `/healthz`.

Phase 0 already builds that image shape even though the heuristic router does not need ONNX yet. The container contract (non-root, slim runtime, health check, `/readyz`, `/metrics`) stays stable when the ONNX artifact is added.

## Alternatives considered

| Alternative | Why it was rejected |
| --- | --- |
| Serve PyTorch in the gateway | Larger image, slower start, GPU/CPU wheel matrix, training deps on the request path. |
| TorchScript only | workable, but ONNX Runtime has a smaller CPU serving footprint and a clearer train/serve boundary. |
| Separate router microservice in Phase 0 | Extra hop and deployable before the model exists; the protocol boundary is enough for now. |
| Single-stage root Docker image | Simpler Dockerfile, worse default security and larger runtime. |
| Distroless immediately | Attractive later; Phase 0 keeps `python:3.11-slim` so health checks and debugging stay straightforward. |

## Consequences

- The gateway image must not install PyTorch, CUDA, or training extras.
- Router model versions become deploy-time artifacts (`router_version` on every decision).
- Multi-stage builds are a CI requirement: `.github/workflows/ci.yml` builds `docker/gateway.Dockerfile` on every pull request.
- Non-root runtime is mandatory; the process listens on `8000` and does not need privileged capabilities.
- Phase 1 must add ONNX Runtime as an optional serving extra without changing `RouterProtocol`.
