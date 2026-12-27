# Terraform for the LLM Cost Reduction Router

Terraform owns **cluster and cloud infrastructure**. Helm owns **application releases**. See [ADR-006](../../docs/adr/ADR-006-kubernetes-helm-terraform-and-kind-ci.md).

```text
infra/terraform/
  modules/helm-release/     # namespace + helm_release of charts/llm-cost-router
  environments/local-kind/  # kind cluster + values-kind.yaml
  environments/aws-eks/     # VPC + EKS + CPU/GPU node groups + values-prod.yaml
```

State files, `.terraform/`, and real `*.tfvars` stay out of git. Copy `terraform.tfvars.example` when you need local overrides.

## Local `kind`

Requires Docker, `kind`, and Terraform. Build and load images first (`scripts/kind-smoke-test.sh` does this end-to-end). Then:

```bash
docker build -f docker/gateway.Dockerfile -t llm-cost-reduction-router:kind .
docker build -f docker/router.Dockerfile -t llm-cost-reduction-router-scorer:kind .

terraform -chdir=infra/terraform/environments/local-kind init
terraform -chdir=infra/terraform/environments/local-kind apply
```

The environment creates a single-node kind cluster with host ports `8000`/`8001` mapped to NodePorts `30080`/`30081`, then installs the chart with `values-kind.yaml`. Load the local images into the cluster before apply if the nodes cannot pull them:

```bash
kind load docker-image llm-cost-reduction-router:kind --name llm-cost-router
kind load docker-image llm-cost-reduction-router-scorer:kind --name llm-cost-router
```

Destroy with `terraform -chdir=infra/terraform/environments/local-kind destroy`.

## AWS EKS (blueprint)

`environments/aws-eks` is a production-shaped starting point, not an automatic deploy from CI:

- VPC with public and private subnets across three AZs, single NAT gateway
- EKS control plane
- CPU managed node group for gateway, `router-service`, and Redis
- Optional GPU node group (`enable_gpu_node_group=true`) tainted `nvidia.com/gpu=true:NoSchedule` for `local-llm` or GPU training Jobs
- `helm-release` module installing `values-prod.yaml`

```bash
cp infra/terraform/environments/aws-eks/terraform.tfvars.example terraform.tfvars
# edit account-specific values; never commit terraform.tfvars
terraform -chdir=infra/terraform/environments/aws-eks init
terraform -chdir=infra/terraform/environments/aws-eks plan
```

Push gateway and router images to a registry and set `gateway.image.repository` / `router.image.repository` (or overlay another values file) before apply. Create the frontier API Secret named in `values-prod.yaml` (`llm-router-frontier`) out of band.

## Validate

```bash
terraform fmt -check -recursive infra/terraform
for dir in \
  infra/terraform/modules/helm-release \
  infra/terraform/environments/local-kind \
  infra/terraform/environments/aws-eks
do
  terraform -chdir="$dir" init -backend=false
  terraform -chdir="$dir" validate
done
```
