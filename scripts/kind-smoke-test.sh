#!/usr/bin/env bash
# Build serving images, load them into kind, install the Helm chart, and run
# live HTTP checks against gateway -> router-service inside Kubernetes.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLUSTER_NAME="${CLUSTER_NAME:-llm-cost-router}"
NAMESPACE="${NAMESPACE:-llm-router}"
RELEASE="${RELEASE:-llm-cost-router}"
KIND_CONFIG="${KIND_CONFIG:-${ROOT}/deploy/kind/kind-config.yaml}"
VALUES_FILE="${VALUES_FILE:-${ROOT}/charts/llm-cost-router/values-kind.yaml}"
GATEWAY_IMAGE="${GATEWAY_IMAGE:-llm-cost-reduction-router:kind}"
ROUTER_IMAGE="${ROUTER_IMAGE:-llm-cost-reduction-router-scorer:kind}"
GATEWAY_URL="${GATEWAY_URL:-http://127.0.0.1:8000}"
ROUTER_URL="${ROUTER_URL:-http://127.0.0.1:8001}"
KEEP_CLUSTER="${KEEP_CLUSTER:-1}"
SKIP_BUILD="${SKIP_BUILD:-0}"

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required command: $1" >&2
    exit 1
  }
}

need docker
need kind
need helm
need kubectl
need curl

cleanup() {
  if [[ "${KEEP_CLUSTER}" != "1" ]]; then
    kind delete cluster --name "${CLUSTER_NAME}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if ! kind get clusters | grep -qx "${CLUSTER_NAME}"; then
  echo "==> creating kind cluster ${CLUSTER_NAME}"
  kind create cluster --name "${CLUSTER_NAME}" --config "${KIND_CONFIG}" --wait 120s
else
  echo "==> reusing kind cluster ${CLUSTER_NAME}"
  kubectl cluster-info --context "kind-${CLUSTER_NAME}" >/dev/null
fi

kubectl config use-context "kind-${CLUSTER_NAME}" >/dev/null

if [[ "${SKIP_BUILD}" != "1" ]]; then
  echo "==> building ${GATEWAY_IMAGE}"
  docker build -f "${ROOT}/docker/gateway.Dockerfile" -t "${GATEWAY_IMAGE}" "${ROOT}"
  echo "==> building ${ROUTER_IMAGE}"
  docker build -f "${ROOT}/docker/router.Dockerfile" -t "${ROUTER_IMAGE}" "${ROOT}"
fi

echo "==> loading images into kind"
kind load docker-image "${GATEWAY_IMAGE}" --name "${CLUSTER_NAME}"
kind load docker-image "${ROUTER_IMAGE}" --name "${CLUSTER_NAME}"

echo "==> installing Helm release ${RELEASE}"
helm upgrade --install "${RELEASE}" "${ROOT}/charts/llm-cost-router" \
  --namespace "${NAMESPACE}" \
  --create-namespace \
  --values "${VALUES_FILE}" \
  --wait \
  --timeout 8m

echo "==> waiting for rollouts"
gateway_deploy="$(kubectl -n "${NAMESPACE}" get deploy -l app.kubernetes.io/component=gateway -o jsonpath='{.items[0].metadata.name}')"
router_deploy="$(kubectl -n "${NAMESPACE}" get deploy -l app.kubernetes.io/component=router -o jsonpath='{.items[0].metadata.name}')"
redis_deploy="$(kubectl -n "${NAMESPACE}" get deploy -l app.kubernetes.io/component=redis -o jsonpath='{.items[0].metadata.name}')"
kubectl -n "${NAMESPACE}" rollout status "deploy/${gateway_deploy}" --timeout=180s
kubectl -n "${NAMESPACE}" rollout status "deploy/${router_deploy}" --timeout=180s
if [[ -n "${redis_deploy}" ]]; then
  kubectl -n "${NAMESPACE}" rollout status "deploy/${redis_deploy}" --timeout=120s
fi

echo "==> pods"
kubectl -n "${NAMESPACE}" get pods -o wide

wait_http() {
  local url="$1"
  local attempts="${2:-30}"
  local i
  for ((i = 1; i <= attempts; i++)); do
    if curl -fsS "${url}" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  echo "timed out waiting for ${url}" >&2
  return 1
}

echo "==> waiting for NodePort endpoints"
wait_http "${GATEWAY_URL}/healthz" 45
wait_http "${ROUTER_URL}/readyz" 45

echo "==> GET ${GATEWAY_URL}/healthz"
health="$(curl -fsS "${GATEWAY_URL}/healthz")"
echo "${health}"
echo "${health}" | grep -q '"status"' 

echo "==> GET ${GATEWAY_URL}/readyz"
ready="$(curl -fsS "${GATEWAY_URL}/readyz")"
echo "${ready}"
echo "${ready}" | grep -q 'ready'

echo "==> GET ${ROUTER_URL}/readyz"
router_ready="$(curl -fsS "${ROUTER_URL}/readyz")"
echo "${router_ready}"
echo "${router_ready}" | grep -q 'ready'

echo "==> GET ${GATEWAY_URL}/metrics"
metrics="$(curl -fsS "${GATEWAY_URL}/metrics")"
echo "${metrics}" | grep -q 'llm_router_'

echo "==> GET ${ROUTER_URL}/metrics"
router_metrics="$(curl -fsS "${ROUTER_URL}/metrics")"
echo "${router_metrics}" | grep -q 'router_service_'

echo "==> POST ${GATEWAY_URL}/v1/chat/completions"
headers_file="$(mktemp)"
body_file="$(mktemp)"
curl -fsS -D "${headers_file}" -o "${body_file}" \
  "${GATEWAY_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"local-llama","messages":[{"role":"user","content":"Say hello in one sentence."}],"temperature":0}'

echo "----- response headers -----"
cat "${headers_file}"
echo "----- response body -----"
cat "${body_file}"
echo

grep -qi '^X-Router-Tier:' "${headers_file}"
grep -qi '^X-Router-Variant:' "${headers_file}"
grep -q '"choices"' "${body_file}"

tier="$(grep -i '^X-Router-Tier:' "${headers_file}" | awk '{print $2}' | tr -d '\r')"
variant="$(grep -i '^X-Router-Variant:' "${headers_file}" | awk '{print $2}' | tr -d '\r')"
fallback="$(grep -i '^X-Router-Fallback:' "${headers_file}" | awk '{print $2}' | tr -d '\r')"
echo "X-Router-Tier=${tier} X-Router-Variant=${variant} X-Router-Fallback=${fallback}"

if [[ "${variant}" != "v1" ]]; then
  echo "expected ONNX primary variant v1, got: ${variant}" >&2
  kubectl -n "${NAMESPACE}" logs "deploy/${router_deploy}" --tail=80 || true
  kubectl -n "${NAMESPACE}" logs "deploy/${gateway_deploy}" --tail=80 || true
  exit 1
fi
if [[ "${fallback}" == "true" ]]; then
  echo "gateway fell back from router-service; ONNX path did not serve the request" >&2
  exit 1
fi

echo "==> kind smoke test passed"
