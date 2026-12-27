# Kubernetes runbook

Phase 3 installs the gateway, ONNX `router-service`, and Redis with the Helm chart at `charts/llm-cost-router`. Terraform provisions clusters; Helm owns the application release. Decision record: [ADR-006](adr/ADR-006-kubernetes-helm-terraform-and-kind-ci.md).

## Prerequisites

- Docker
- `kind`, `kubectl`, and Helm 3
- Images built locally (kind nodes cannot pull `:kind` tags from a registry):

```bash
docker build -f docker/gateway.Dockerfile -t llm-cost-reduction-router:kind .
docker build -f docker/router.Dockerfile -t llm-cost-reduction-router-scorer:kind .
```

The training image defaults to CPU PyTorch wheels. GPU training on an 8 GB card:

```bash
docker build -f docker/training.Dockerfile \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 \
  -t llm-cost-reduction-router-train:gpu .
```

## One-command local cluster test

```bash
./scripts/kind-smoke-test.sh
```

The script creates (or reuses) the `llm-cost-router` kind cluster from `deploy/kind/kind-config.yaml`, builds and loads the serving images, installs the chart with `values-kind.yaml`, waits for rollouts, and checks `/healthz`, `/readyz`, `/metrics`, and `/v1/chat/completions` including `X-Router-Tier` and `X-Router-Variant`. Every `curl` uses `--connect-timeout` and `--max-time`. If the kind NodePort mapping is not reachable within 15 seconds, the script falls back to `kubectl port-forward`. CI sets `USE_PORT_FORWARD=1` so the smoke test talks to the live Services through the API server.

Manual equivalent:

```bash
kind create cluster --name llm-cost-router --config deploy/kind/kind-config.yaml
kind load docker-image llm-cost-reduction-router:kind --name llm-cost-router
kind load docker-image llm-cost-reduction-router-scorer:kind --name llm-cost-router
helm upgrade --install llm-cost-router charts/llm-cost-router \
  --namespace llm-router --create-namespace \
  --values charts/llm-cost-router/values-kind.yaml \
  --wait --timeout 8m
```

`values-kind.yaml` sets `imagePullPolicy: IfNotPresent`, `ROUTER_AUTO_BOOTSTRAP=true`, NodePorts `30080`/`30081`, and modest CPU/memory so a 2-vCPU GitHub Actions runner or a 16 GB laptop can schedule the stack. Host ports `8000` and `8001` are mapped on `127.0.0.1` in the kind config. Prefer `kubectl port-forward` when a NodePort mapping hangs.

Optional multi-node cluster: `deploy/kind/kind-config-multinode.yaml`.

## Inspect pods, probes, and HPA

```bash
kubectl -n llm-router get pods,svc,deploy,hpa,pdb,networkpolicy
kubectl -n llm-router describe deploy/llm-cost-router-gateway
kubectl -n llm-router describe deploy/llm-cost-router-router
```

Probe contract:

| Probe | Path | Role |
| --- | --- | --- |
| `startupProbe` | `/readyz` | Holds liveness until the process (and ONNX session) is ready |
| `readinessProbe` | `/readyz` | Service endpoints stay empty until the pod can serve |
| `livenessProbe` | `/healthz` | Restarts a wedged process after startup succeeds |

ONNX load, and especially a cold bootstrap, can exceed a default liveness window. If `livenessProbe` ran during model load, kubelet would kill a healthy starting container. The startup probe exists so that does not happen.

Port-forward when you are not using the kind host mappings:

```bash
kubectl -n llm-router port-forward svc/llm-cost-router-gateway 8000:8000
kubectl -n llm-router port-forward svc/llm-cost-router-router 8001:8001
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8001/readyz
curl -sD - http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local-llama","messages":[{"role":"user","content":"Say hello in one sentence."}],"temperature":0}'
```

Default and production values enable `autoscaling/v2` HPAs. `values-kind.yaml` disables HPA so a single-node cluster keeps `replicas: 1`.

```bash
kubectl -n llm-router get hpa
kubectl -n llm-router describe hpa llm-cost-router-gateway
```

## Canary rollout

```bash
helm upgrade llm-cost-router charts/llm-cost-router \
  --namespace llm-router --reuse-values \
  --set canary.enabled=true \
  --set canary.weight=0.1 \
  --set canary.shadowEnabled=true
kubectl -n llm-router rollout status deploy/llm-cost-router-router-canary
```

The gateway ConfigMap then sets `ROUTER_CANARY_URL` to the canary Service. Watch `X-Router-Variant` (`v1` vs `v2`) and Prometheus series `router_canary_requests_total` / `router_shadow_comparisons_total`. Roll back with `--set canary.enabled=false`.

## Training Job

Training is a Kubernetes Job, not a Deployment (ADR-003, ADR-006). Build and load the training image, then:

```bash
docker build -f docker/training.Dockerfile \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu \
  -t llm-cost-reduction-router-train:kind .
kind load docker-image llm-cost-reduction-router-train:kind --name llm-cost-router
helm upgrade llm-cost-router charts/llm-cost-router \
  --namespace llm-router --reuse-values \
  --set trainingJob.enabled=true
kubectl -n llm-router logs job/llm-cost-router-train -f
```

The Job runs `llm-router-train` (tiny mode by default), calibrates, and exports ONNX into an `emptyDir`. Production should persist or upload that artifact; the Job is ephemeral batch compute and must exit.

## Terraform

```bash
# local kind cluster + Helm release
terraform -chdir=infra/terraform/environments/local-kind init
terraform -chdir=infra/terraform/environments/local-kind apply

# EKS blueprint (plan only until you have credentials and a registry)
terraform -chdir=infra/terraform/environments/aws-eks init
terraform -chdir=infra/terraform/environments/aws-eks plan
```

See [`infra/terraform/README.md`](../infra/terraform/README.md). Never commit `.terraform/`, `*.tfstate*`, or real `terraform.tfvars`.

## Troubleshooting

### CrashLoopBackOff

```bash
kubectl -n llm-router logs deploy/llm-cost-router-router --previous
kubectl -n llm-router describe pod -l app.kubernetes.io/component=router
```

Common causes:

- Image not loaded into kind (`ErrImageNeverPull` / `ImagePullBackOff` with `IfNotPresent` and a missing local tag). Rebuild and `kind load docker-image`.
- `ROUTER_AUTO_BOOTSTRAP=false` and no ONNX files in the image. The router image bakes a tiny bundle; a custom image must mount or copy `router.onnx` + `router_metadata.json`.
- Read-only root filesystem without the `/tmp` emptyDir (the chart mounts it).

### OOMKilled

```bash
kubectl -n llm-router get pod -l app.kubernetes.io/component=router -o jsonpath='{.items[*].status.containerStatuses[*].lastState}'
```

Raise `router.resources.limits.memory` (kind overlay is 384Mi). Training Jobs need the larger `trainingJob.resources` block. Gateway OOM is rarer; check for unbounded in-memory cache if Redis is disabled.

### Unready probes

```bash
kubectl -n llm-router get pods
kubectl -n llm-router describe pod -l app.kubernetes.io/component=gateway
```

- `startupProbe` failures on `/readyz`: ONNX session not loaded yet, or Redis/cache init hanging. Increase `failureThreshold` rather than pointing liveness at `/readyz`.
- `readinessProbe` 503: gateway runtime not initialized; check Redis DNS (`llm-cost-router-redis`) and `ROUTER_SERVICE_URL`.
- Liveness failing after Ready: process deadlock or `/healthz` not reachable. Confirm the container still listens on `8000`/`8001`.

NetworkPolicy on kind's default CNI is not enforced. On Calico/Cilium, a too-tight policy can make `/score` time out and the gateway fall back to the heuristic (`X-Router-Fallback: true`). Confirm gateway egress to the router pods on port 8001.

### Helm upgrade stuck

```bash
helm -n llm-router history llm-cost-router
kubectl -n llm-router get events --sort-by=.lastTimestamp
```

`helm upgrade --atomic` (Terraform module default) rolls back a failed wait. For local debugging, `helm upgrade --install ... --wait=false` and inspect pods.
