# ADR-003: Training as Kubernetes Jobs, inference as Deployments

- Status: Accepted
- Date: 2026-12-26
- Deciders: Georgi Bozhkov

## Context

The system has two workloads with incompatible lifetimes:

- **Training / calibration** of the DeBERTa or ModernBERT router is a finite batch job. It needs GPUs or a large CPU box, writes an ONNX artifact, and should exit.
- **Inference** (the OpenAI-compatible gateway, and later the ONNX router inside it) is a long-running HTTP service. It needs readiness gating, rolling updates, horizontal scale, and Prometheus scrapes.

Running both as Deployments would leave finished trainers restarting forever. Running the gateway as a Job would make Kubernetes treat a healthy server as a completed task and never attach a Service or HPA.

## Decision

Use the Kubernetes primitive that matches the lifetime of each workload.

**Training and evaluation run as Jobs** (Phase 1+):

- a Job starts, trains or calibrates, exports ONNX, uploads the artifact, and exits `0`;
- `backoffLimit` and `activeDeadlineSeconds` bound retries and runaway runs;
- GPU node selectors stay on the Job, not on the gateway;
- a failed Job does not take down serving.

**Inference runs as a Deployment** (Phase 0 already exposes the probes this needs):

- `GET /healthz` is the liveness probe: the process is up;
- `GET /readyz` is the readiness probe: router, backends, and cache are initialized, otherwise `503` so the Service withholds traffic;
- `GET /metrics` is scraped by Prometheus;
- an HPA scales the Deployment on CPU, in-flight requests, or p95 latency once production traffic exists;
- rolling updates keep `maxUnavailable` low because `/readyz` gates new pods.

Redis, when used, is a separate StatefulSet or managed service. Prometheus in Compose is a local stand-in for the cluster scrape config.

## Alternatives considered

| Alternative | Why it was rejected |
| --- | --- |
| Train inside the gateway Deployment | Mixes batch GPU work with latency-sensitive HTTP; a training OOM would kill serving. |
| CronJob for the gateway | Wrong lifetime; inference is continuous. |
| One Deployment for trainer and server | Finished trainers restart; resource requests cannot differ cleanly. |
| Knative / serverless only | Possible later for bursty inference; Phase 0 needs ordinary probes and HPA semantics first. |
| Manual VM processes | No readiness gating, no declarative rollback, no HPA. |

## Consequences

- Phase 0 must keep `/healthz` and `/readyz` distinct. Liveness stays cheap; readiness reflects dependency initialization.
- Gateway pods stay CPU-only and non-root so the Deployment can schedule densely.
- Training images and serving images version independently (see ADR-002).
- Later manifests will live under `deploy/k8s/` with a Job for training and a Deployment + Service + HPA + ServiceMonitor for the gateway.
- CI does not need a cluster: probe contracts are covered by FastAPI tests, and the image build is covered by the Docker job.
