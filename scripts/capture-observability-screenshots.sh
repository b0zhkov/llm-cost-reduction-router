#!/usr/bin/env bash
# Start the Compose observability profile, generate mixed buffered + streaming
# load, wait for Grafana to scrape live Prometheus data, and capture dashboard
# screenshots. Requires Docker Compose, a browser (Playwright/Chromium), and
# optionally k6. Does not invent metrics or mock Grafana panels.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSETS="${ROOT}/docs/assets"
COMPOSE="${COMPOSE:-docker compose}"
GRAFANA_URL="${GRAFANA_URL:-http://127.0.0.1:3000}"
GATEWAY_URL="${GATEWAY_URL:-http://127.0.0.1:8000}"
KEEP_STACK="${KEEP_STACK:-0}"
SCREENSHOT_DASHBOARD="${ASSETS}/grafana-dashboard-live.png"
SCREENSHOT_TTFT="${ASSETS}/grafana-ttft-live.png"
K6_SUMMARY="${ASSETS}/k6-summary.txt"

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required command: $1" >&2
    exit 1
  }
}

need docker
mkdir -p "${ASSETS}"

cleanup() {
  if [[ "${KEEP_STACK}" != "1" ]]; then
    (cd "${ROOT}" && ${COMPOSE} --profile observability down --remove-orphans) || true
  fi
}
trap cleanup EXIT

cd "${ROOT}"
${COMPOSE} --profile observability up -d --build

echo "waiting for gateway and Grafana"
for _ in $(seq 1 60); do
  if curl -fsS --connect-timeout 2 --max-time 5 "${GATEWAY_URL}/healthz" >/dev/null 2>&1 \
    && curl -fsS --connect-timeout 2 --max-time 5 "${GRAFANA_URL}/api/health" >/dev/null 2>&1; then
    break
  fi
  sleep 3
done
curl -fsS --connect-timeout 3 --max-time 10 "${GATEWAY_URL}/healthz" >/dev/null
curl -fsS --connect-timeout 3 --max-time 10 "${GRAFANA_URL}/api/health" >/dev/null

echo "generating mixed buffered and streaming traffic"
python3 - <<'PY'
import json
import urllib.request

base = "http://127.0.0.1:8000/v1/chat/completions"
prompts = [
    "Say hello in one short sentence.",
    "Prove the theorem step by step and analyze the complexity.",
    "Редактирай този кратък абзац и поправи граматиката: Екипа отиват в офиса утре.",
    "What documents do I need to renew a residence permit? Answer in two sentences.",
]
for index in range(40):
    stream = index % 2 == 0
    payload = {
        "model": "local-llama",
        "messages": [{"role": "user", "content": prompts[index % len(prompts)]}],
        "temperature": 0,
        "stream": stream,
    }
    req = urllib.request.Request(
        base,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        response.read()
print("generated 40 mixed requests")
PY

if [[ -x "${ROOT}/scripts/run-loadtest.sh" ]]; then
  echo "running k6 mixed workload"
  BASE_URL="${GATEWAY_URL}" "${ROOT}/scripts/run-loadtest.sh" | tee "${K6_SUMMARY}"
fi

echo "waiting for Prometheus scrapes to populate Grafana"
sleep 20

capture() {
  local url="$1"
  local dest="$2"
  if command -v chromium >/dev/null 2>&1; then
    timeout 30 chromium --headless --disable-gpu --no-sandbox --window-size=1440,1600 --virtual-time-budget=15000 --screenshot="${dest}" "${url}"
  elif command -v google-chrome >/dev/null 2>&1; then
    timeout 30 google-chrome --headless --disable-gpu --no-sandbox --window-size=1440,1600 --virtual-time-budget=15000 --screenshot="${dest}" "${url}"
  elif python3 -c "import playwright" >/dev/null 2>&1; then
    python3 - <<PY
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 1100})
    page.goto("${url}", wait_until="networkidle", timeout=60000)
    page.wait_for_timeout(5000)
    page.screenshot(path="${dest}", full_page=True)
    browser.close()
PY
  else
    echo "no headless browser available to capture ${dest}" >&2
    return 1
  fi
}

DASHBOARD_URL="${GRAFANA_URL}/d/llm-cost-router/llm-cost-reduction-router?orgId=1&from=now-15m&to=now&refresh=5s"
capture "${DASHBOARD_URL}" "${SCREENSHOT_DASHBOARD}"
capture "${DASHBOARD_URL}&viewPanel=9" "${SCREENSHOT_TTFT}"
echo "wrote ${SCREENSHOT_DASHBOARD} and ${SCREENSHOT_TTFT}"
