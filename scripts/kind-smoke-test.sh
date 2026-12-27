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
USE_PORT_FORWARD="${USE_PORT_FORWARD:-0}"
NODEPORT_WAIT_SECONDS="${NODEPORT_WAIT_SECONDS:-15}"
PORT_FORWARD_GATEWAY_PORT="${PORT_FORWARD_GATEWAY_PORT:-18000}"
PORT_FORWARD_ROUTER_PORT="${PORT_FORWARD_ROUTER_PORT:-18001}"

PORT_FORWARD_PIDS=()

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

# Every HTTP probe is bounded so a hung NodePort socket cannot stall CI.
curl_smoke() {
  curl -fsS --connect-timeout 3 --max-time 10 "$@"
}

curl_chat() {
  curl -fsS --connect-timeout 3 --max-time 15 "$@"
}

stop_port_forwards() {
  local pid
  for pid in "${PORT_FORWARD_PIDS[@]+"${PORT_FORWARD_PIDS[@]}"}"; do
    if kill -0 "${pid}" >/dev/null 2>&1; then
      kill "${pid}" >/dev/null 2>&1 || true
      wait "${pid}" >/dev/null 2>&1 || true
    fi
  done
  PORT_FORWARD_PIDS=()
}

cleanup() {
  stop_port_forwards
  if [[ "${KEEP_CLUSTER}" != "1" ]]; then
    kind delete cluster --name "${CLUSTER_NAME}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

wait_http() {
  local url="$1"
  local timeout_seconds="${2:-15}"
  local deadline=$((SECONDS + timeout_seconds))
  while ((SECONDS < deadline)); do
    if curl_smoke "${url}" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  return 1
}

start_port_forward() {
  local svc="$1"
  local local_port="$2"
  local remote_port="$3"
  local log_file
  log_file="$(mktemp)"
  kubectl -n "${NAMESPACE}" port-forward "svc/${svc}" "${local_port}:${remote_port}" >"${log_file}" 2>&1 &
  local pid=$!
  PORT_FORWARD_PIDS+=("${pid}")
  local deadline=$((SECONDS + 20))
  while ((SECONDS < deadline)); do
    if ! kill -0 "${pid}" >/dev/null 2>&1; then
      echo "port-forward for svc/${svc} exited early:" >&2
      cat "${log_file}" >&2 || true
      return 1
    fi
    if curl_smoke "http://127.0.0.1:${local_port}/healthz" >/dev/null 2>&1 \
      || curl_smoke "http://127.0.0.1:${local_port}/readyz" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "timed out waiting for port-forward svc/${svc} on ${local_port}" >&2
  cat "${log_file}" >&2 || true
  return 1
}

enable_port_forward() {
  local gateway_svc="$1"
  local router_svc="$2"
  echo "==> falling back to kubectl port-forward"
  stop_port_forwards
  start_port_forward "${gateway_svc}" "${PORT_FORWARD_GATEWAY_PORT}" 8000
  start_port_forward "${router_svc}" "${PORT_FORWARD_ROUTER_PORT}" 8001
  GATEWAY_URL="http://127.0.0.1:${PORT_FORWARD_GATEWAY_PORT}"
  ROUTER_URL="http://127.0.0.1:${PORT_FORWARD_ROUTER_PORT}"
}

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
gateway_svc="$(kubectl -n "${NAMESPACE}" get svc -l app.kubernetes.io/component=gateway -o jsonpath='{.items[0].metadata.name}')"
router_svc="$(kubectl -n "${NAMESPACE}" get svc -l app.kubernetes.io/component=router -o jsonpath='{.items[0].metadata.name}')"
kubectl -n "${NAMESPACE}" rollout status "deploy/${gateway_deploy}" --timeout=180s
kubectl -n "${NAMESPACE}" rollout status "deploy/${router_deploy}" --timeout=180s
if [[ -n "${redis_deploy}" ]]; then
  kubectl -n "${NAMESPACE}" rollout status "deploy/${redis_deploy}" --timeout=120s
fi

echo "==> pods"
kubectl -n "${NAMESPACE}" get pods -o wide
echo "==> services"
kubectl -n "${NAMESPACE}" get svc -o wide

if [[ "${USE_PORT_FORWARD}" == "1" ]]; then
  enable_port_forward "${gateway_svc}" "${router_svc}"
else
  echo "==> waiting for NodePort endpoints (${NODEPORT_WAIT_SECONDS}s)"
  if wait_http "${GATEWAY_URL}/healthz" "${NODEPORT_WAIT_SECONDS}" \
    && wait_http "${ROUTER_URL}/readyz" "${NODEPORT_WAIT_SECONDS}"; then
    echo "==> NodePort endpoints are reachable"
  else
    echo "==> NodePort ${GATEWAY_URL} / ${ROUTER_URL} not reachable within ${NODEPORT_WAIT_SECONDS}s"
    enable_port_forward "${gateway_svc}" "${router_svc}"
  fi
fi

echo "==> using gateway ${GATEWAY_URL} and router ${ROUTER_URL}"

echo "==> GET ${GATEWAY_URL}/healthz"
health="$(curl_smoke "${GATEWAY_URL}/healthz")"
echo "${health}"
echo "${health}" | grep -q '"status"'

echo "==> GET ${GATEWAY_URL}/readyz"
ready="$(curl_smoke "${GATEWAY_URL}/readyz")"
echo "${ready}"
echo "${ready}" | grep -q 'ready'

echo "==> GET ${ROUTER_URL}/readyz"
router_ready="$(curl_smoke "${ROUTER_URL}/readyz")"
echo "${router_ready}"
echo "${router_ready}" | grep -q 'ready'

echo "==> GET ${GATEWAY_URL}/metrics"
metrics="$(curl_smoke "${GATEWAY_URL}/metrics")"
echo "${metrics}" | grep -q 'llm_router_'

echo "==> GET ${ROUTER_URL}/metrics"
router_metrics="$(curl_smoke "${ROUTER_URL}/metrics")"
echo "${router_metrics}" | grep -q 'router_service_'

echo "==> POST ${GATEWAY_URL}/v1/chat/completions"
headers_file="$(mktemp)"
body_file="$(mktemp)"
curl_chat -D "${headers_file}" -o "${body_file}" \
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
