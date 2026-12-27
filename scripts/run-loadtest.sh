#!/usr/bin/env bash
# Run the mixed EN+BG k6 workload against Compose or a kind/Helm gateway.
#
# Compose (mock backends):
#   docker compose up --build -d
#   ./scripts/run-loadtest.sh
#
# kind / Helm (after ./scripts/kind-smoke-test.sh or helm upgrade):
#   kubectl -n llm-router port-forward svc/llm-cost-router-gateway 8000:8000
#   BASE_URL=http://127.0.0.1:8000 TARGET=kind ./scripts/run-loadtest.sh
#
# Watch HPA while the test runs (separate terminal):
#   kubectl -n llm-router get hpa -w
#   kubectl -n llm-router get deploy,hpa
#
# Locust (optional UI on :8089):
#   locust -f loadtests/locustfile.py --host "${BASE_URL:-http://127.0.0.1:8000}"
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
TARGET="${TARGET:-compose}"
K6_SCRIPT="${ROOT}/loadtests/k6_mixed_workload.js"
K6_IMAGE="${K6_IMAGE:-grafana/k6:0.54.0}"

if [[ ! -f "${K6_SCRIPT}" ]]; then
  echo "missing k6 script: ${K6_SCRIPT}" >&2
  exit 1
fi

echo "loadtest target=${TARGET} base_url=${BASE_URL}"
echo "health check: ${BASE_URL}/healthz"
curl --fail --silent --show-error --connect-timeout 3 --max-time 10 "${BASE_URL}/healthz" >/dev/null

if [[ "${TARGET}" == "kind" || "${TARGET}" == "k8s" ]]; then
  echo "HPA watch (run in another terminal): kubectl -n llm-router get hpa -w"
fi

run_k6_local() {
  BASE_URL="${BASE_URL}" k6 run "${K6_SCRIPT}"
}

run_k6_docker() {
  local network_args=()
  # host.docker.internal is the portable way to reach a host-published :8000.
  local docker_base="${BASE_URL}"
  if [[ "${BASE_URL}" == "http://127.0.0.1:8000" || "${BASE_URL}" == "http://localhost:8000" ]]; then
    docker_base="http://host.docker.internal:8000"
    network_args+=(--add-host=host.docker.internal:host-gateway)
  fi
  docker run --rm -i \
    "${network_args[@]}" \
    -e "BASE_URL=${docker_base}" \
    -v "${K6_SCRIPT}:/scripts/k6_mixed_workload.js:ro" \
    "${K6_IMAGE}" run /scripts/k6_mixed_workload.js
}

if command -v k6 >/dev/null 2>&1; then
  echo "using local k6 binary"
  run_k6_local
elif command -v docker >/dev/null 2>&1; then
  echo "k6 binary not found; using ${K6_IMAGE}"
  run_k6_docker
else
  echo "neither k6 nor docker is available" >&2
  exit 1
fi
