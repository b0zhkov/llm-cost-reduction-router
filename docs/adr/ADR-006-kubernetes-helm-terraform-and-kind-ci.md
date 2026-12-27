# ADR-006: Ship the platform with Helm, Terraform, and a live `kind` CI smoke test

- Status: Accepted
- Date: 2026-12-27
- Deciders: Georgi Bozhkov

## Context

ADR-003 already chose Kubernetes Jobs for training and Deployments for serving. Phase 2 then split the request path into a FastAPI gateway, a dedicated ONNX `router-service`, optional canary `v2`, and Redis. Phase 3 has to put that topology on a real cluster without turning operations into a pile of environment-specific YAML.

Three weaker options show up immediately:

- **Raw `kubectl apply` manifests.** Every environment copies the same objects and then edits image tags, replica counts, resource sizes, and probe timings by hand. Drift is silent. A local `kind` overlay and a production overlay diverge until nobody can say which file is canonical.
- **Docker Compose alone.** Compose is the right inner-loop for Phase 0–2. It does not give rolling updates gated on `/readyz`, Horizontal Pod Autoscalers, Pod Disruption Budgets, NetworkPolicy, or a Job that trains, exports ONNX, and exits. CI that only `docker compose up` never proves the Kubernetes probe and Service contracts.
- **One mega-manifest plus shell.** Works for a demo. Fails as soon as canary `v2`, Redis, the training Job, or a GPU node pool must be toggled without rewriting the serving path.

The cluster also has two different owners. Cloud networking, the control plane, and node groups change on an infrastructure cadence. Application releases (image tags, `tau`, canary weight, HPA bounds) change on a product cadence. Mixing those in one tool makes rollbacks ambiguous.

## Decision

Phase 3 packages the application as a Helm chart (`charts/llm-cost-router`), provisions cluster and cloud infrastructure with Terraform (`infra/terraform`), and proves the result in CI by installing that chart onto a real `kind` cluster.

### 1. Helm overlays instead of copied YAML

The chart is the single source of Kubernetes objects. Environment differences live in values files:

- `values.yaml` — sane production-shaped defaults (probes, requests/limits, non-root security, Redis on).
- `values-kind.yaml` — lightweight local / GitHub Actions overlay: `imagePullPolicy: IfNotPresent`, `ROUTER_AUTO_BOOTSTRAP=true`, modest CPU/memory so a 2-vCPU runner or a 16 GB laptop can schedule the stack, HPA/PDB relaxed for a single-node cluster.
- `values-prod.yaml` — hardened example: higher replicas, HPA, PDB, NetworkPolicy, bootstrap off, `Always` pull policy, tighter security.

`helm upgrade --install` plus `--set` is the release API. Canary rollout is `canary.enabled=true`, not a second directory of manifests.

### 2. Explicit startup, readiness, and liveness probes

The gateway and `router-service` already expose distinct endpoints (ADR-003, ADR-005):

- `GET /healthz` — process is up (liveness).
- `GET /readyz` — runtime initialized; `router-service` returns `503` until the ONNX session is loaded (readiness).

ONNX model load, and especially `ROUTER_AUTO_BOOTSTRAP=true` on a cold `kind` node, can take longer than a default liveness window. If `livenessProbe` starts immediately and the process is still loading weights, kubelet kills the container, the restart looks like a crash loop, and the Service never sees a Ready endpoint.

The chart therefore sets all three probes:

- **`startupProbe`** on `/readyz` with a generous `failureThreshold` so model load / bootstrap can finish.
- **`readinessProbe`** on `/readyz` so the Service withholds traffic until the process can score or complete.
- **`livenessProbe`** on `/healthz` only after startup succeeds, so a wedged event loop is restarted without treating slow initialization as death.

### 3. Requests, limits, HPA, and PDB

Every serving container declares CPU and memory `requests` (scheduler input) and `limits` (OOM / CPU throttle boundary). Without requests, `kind` and a busy EKS node overcommit until the ONNX process is starved. Without limits, a leaked session can evict neighbors.

`HorizontalPodAutoscaler` (`autoscaling/v2`) scales the gateway and `router-service` independently: gateway replicas are I/O bound on upstream timeouts; router replicas are CPU bound on `/score` (ADR-005). `PodDisruptionBudget` keeps at least one Ready replica during voluntary drains so a node upgrade does not drop Chat Completions.

### 4. Non-root security context and NetworkPolicy

Serving images already run as uid `10001` (ADR-002). The chart enforces that at admission time:

- `runAsNonRoot: true`
- `allowPrivilegeEscalation: false`
- `capabilities.drop: ["ALL"]`
- `seccompProfile: RuntimeDefault`
- read-only root filesystem, with an `emptyDir` at `/tmp` for the Python runtime

`NetworkPolicy` defaults to deny in the release namespace, then allows only the paths the topology needs: clients (or the ingress path) to the gateway, gateway to `router-service` / canary / Redis, DNS, and optional egress for frontier HTTPS. A compromised sidecar or debug pod cannot scan Redis or `/score` just because it landed in the same namespace.

### 5. Training as a Job, serving as Deployments

This restates ADR-003 with the Phase 2 images:

- `gateway` and `router-service` (and canary `v2`) are **Deployments**. They are stateless HTTP servers, sit behind Services, and participate in HPA/PDB.
- PyTorch training + ONNX export is a **Job** (`trainingJob.enabled`). It starts, writes artifacts, and exits. `backoffLimit` and `activeDeadlineSeconds` bound retries. GPU selectors and taints belong on the Job (and on the optional `local-llm` pool), not on the gateway.
- Redis is a Deployment in this chart for `kind` and small clusters; production may replace it with a managed cache by setting `redis.enabled=false` and pointing `REDIS_URL` at that endpoint.

A finished trainer must not restart as if it were a web server. A gateway must not be modeled as a Job that Kubernetes considers complete.

### 6. Terraform owns infrastructure, Helm owns releases

Terraform manages what Helm should not:

- local `kind` cluster lifecycle (`infra/terraform/environments/local-kind`);
- AWS VPC, subnets, EKS control plane, CPU node group for gateway / router / Redis, optional GPU node group tainted `nvidia.com/gpu=true:NoSchedule` (`infra/terraform/environments/aws-eks`);
- namespace creation and the `helm_release` that installs `charts/llm-cost-router` (`infra/terraform/modules/helm-release`).

Helm manages what Terraform should not re-implement: Deployments, probes, HPA, PDB, NetworkPolicy, ConfigMaps, and the optional training Job. Cluster upgrades and application rollouts stay independently reversible.

### 7. `kind` in CI is the integration gate

Unit tests already cover `/healthz` and `/readyz`. They cannot prove that kubelet probes, Service selectors, ConfigMap env wiring, and image pull policy work together. The `kind-k8s-smoke-test` job:

1. creates a real Kubernetes cluster with `kind`;
2. builds the gateway and router images and loads them into the cluster;
3. installs the chart with `values-kind.yaml`;
4. waits for Ready pods;
5. calls `/healthz`, `/readyz`, `/metrics`, and `/v1/chat/completions` through the gateway and asserts `X-Router-Tier` and `X-Router-Variant`.

That is the Phase 3 substitute for "the YAML applied without error."

## Alternatives considered

| Alternative | Why it was rejected |
| --- | --- |
| Raw `kubectl apply -f deploy/k8s/` | No parameterized overlays; kind vs prod copies drift; canary and Redis toggles become file forks. |
| Docker Compose in CI only | Does not exercise kubelet probes, Services, or Helm releases. Fine for Phase 2, insufficient for Phase 3. |
| Kustomize overlays without Helm | workable, but Helm values + `helm_release` match the Terraform application-delivery path and `NOTES.txt` UX. |
| Liveness-only probes | ONNX load / bootstrap exceeds the liveness window; kubelet kills healthy starting pods. |
| One HPA for a combined gateway+router pod | Recouples I/O-bound and CPU-bound scale (ADR-005). |
| Privileged or root pods "to make probes easier" | Serving images already run as uid 10001; root is unnecessary attack surface. |
| Terraform `kubernetes_deployment` resources | Duplicates the chart, loses Helm rollback, and mixes app release with cluster state. |
| Skip cluster CI and trust `helm template` | Rendering YAML does not prove images start, probes pass, or the gateway can reach `router-service`. |

## Consequences

- `charts/llm-cost-router` is the only supported way to install the serving stack on Kubernetes.
- Probe paths stay `/healthz` (live) and `/readyz` (ready). Changing either is a chart and ADR change.
- `values-kind.yaml` is the CI and laptop contract; `values-prod.yaml` is the hardened example, not a second chart.
- Training remains an optional Job. Serving rollouts never wait on PyTorch.
- Terraform state and `.terraform/` stay out of git. `terraform.tfvars` with account IDs or keys is never committed; `terraform.tfvars.example` is.
- CI must keep the existing Python, Docker, training, and ONNX jobs green, and add Helm lint/template, Terraform validate, and the live `kind` smoke test.
- ADR-003 still holds for Job vs Deployment lifetimes. This ADR specifies *how* those objects are packaged, secured, scaled, and proven.
