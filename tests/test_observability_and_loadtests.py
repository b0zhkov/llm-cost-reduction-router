"""Validate Prometheus, Grafana, and load-test artifacts against real metrics."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
GATEWAY_METRICS = REPO_ROOT / "src" / "llm_router" / "observability" / "metrics.py"
ROUTER_METRICS = REPO_ROOT / "src" / "llm_router" / "router_service" / "metrics.py"
PROM_CONFIG = REPO_ROOT / "deploy" / "prometheus" / "prometheus.yml"
ALERTS = REPO_ROOT / "deploy" / "prometheus" / "alerts.yml"
DASHBOARD = REPO_ROOT / "deploy" / "grafana" / "dashboards" / "llm-cost-router.json"
K6_SCRIPT = REPO_ROOT / "loadtests" / "k6_mixed_workload.js"
LOCUSTFILE = REPO_ROOT / "loadtests" / "locustfile.py"

_METRIC_DEF = re.compile(
    r'"(llm_router_[a-z0-9_]+|router_[a-z0-9_]+)"',
)
_PROM_TOKEN = re.compile(r"\b([a-zA-Z_:][a-zA-Z0-9_:]*)\b")
_PROMQL_IGNORE = {
    "sum",
    "rate",
    "histogram_quantile",
    "clamp_min",
    "by",
    "le",
    "and",
    "or",
    "unless",
    "on",
    "ignoring",
    "group_left",
    "group_right",
    "bool",
    "avg",
    "min",
    "max",
    "count",
    "increase",
    "irate",
    "delta",
    "job",
    "instance",
    "tier",
    "outcome",
    "variant",
    "reason",
    "service",
    "model_version",
    "model",
}


def _defined_metrics() -> set[str]:
    names: set[str] = set()
    for path in (GATEWAY_METRICS, ROUTER_METRICS):
        names.update(_METRIC_DEF.findall(path.read_text(encoding="utf-8")))
    assert "llm_router_requests_total" in names
    assert "router_service_score_latency_seconds" in names
    return names


def _base_metric_name(token: str) -> str:
    for suffix in ("_bucket", "_sum", "_count"):
        if token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _referenced_metrics(expression: str) -> set[str]:
    found: set[str] = set()
    for token in _PROM_TOKEN.findall(expression):
        if token in _PROMQL_IGNORE or token.startswith("__"):
            continue
        if token[0].isdigit():
            continue
        base = _base_metric_name(token)
        if base.startswith(("llm_router_", "router_")):
            found.add(base)
    return found


def test_prometheus_config_and_alerts_parse_and_use_real_metrics() -> None:
    prom = yaml.safe_load(PROM_CONFIG.read_text(encoding="utf-8"))
    alerts = yaml.safe_load(ALERTS.read_text(encoding="utf-8"))
    assert isinstance(prom, dict)
    assert isinstance(alerts, dict)
    jobs = {job["job_name"]: job for job in prom["scrape_configs"]}
    gateway_targets = jobs["llm-router-gateway"]["static_configs"][0]["targets"]
    scorer_targets = jobs["llm-router-scorer"]["static_configs"][0]["targets"]
    assert "gateway:8000" in gateway_targets
    assert "router-service:8001" in scorer_targets
    assert "alerts.yml" in prom["rule_files"]

    defined = _defined_metrics()
    referenced: set[str] = set()
    alert_names: set[str] = set()
    for group in alerts["groups"]:
        for rule in group["rules"]:
            alert_names.add(rule["alert"])
            referenced.update(_referenced_metrics(rule["expr"]))
    missing = referenced - defined
    assert not missing, f"alerts reference unknown metrics: {sorted(missing)}"
    assert "LLMRouterEscalationRateSpike" in alert_names
    assert "LLMRouterGatewayP95LatencySLOBreach" in alert_names
    assert "LLMRouterOnnxP95LatencyHigh" in alert_names
    assert "LLMRouterOnnxErrorRateSpike" in alert_names
    assert "LLMRouterCircuitBreakerOpen" in alert_names
    assert "LLMRouterFallbackRateSpike" in alert_names
    assert "LLMRouterShadowDisagreementSpike" in alert_names
    assert "LLMRouterTtftP95High" in alert_names


def test_grafana_dashboard_is_valid_and_uses_real_metrics() -> None:
    dashboard = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    panels = dashboard["panels"]
    assert panels
    defined = _defined_metrics()
    referenced: set[str] = set()
    titles = {panel["title"] for panel in panels}
    for panel in panels:
        targets = panel.get("targets") or []
        assert targets, f"panel {panel.get('title')} has no targets"
        for target in targets:
            expr = target.get("expr")
            assert expr, f"panel {panel.get('title')} has an empty PromQL target"
            referenced.update(_referenced_metrics(expr))
    missing = referenced - defined
    assert not missing, f"dashboard references unknown metrics: {sorted(missing)}"
    assert "Request rate by tier" in titles
    assert "Estimated cost savings %" in titles
    assert "Escalation rate" in titles
    assert "Gateway latency p50 / p95 / p99" in titles
    assert "Router-service latency p50 / p95 / p99" in titles
    assert "Cache hit rate" in titles
    assert "Circuit breaker and fallback rate" in titles
    assert "Shadow disagreement rate" in titles
    assert "Streaming TTFT p50 / p95" in titles
    assert "Stream duration p95 and stream errors" in titles


def test_loadtest_scripts_exist_and_locustfile_parses() -> None:
    assert K6_SCRIPT.is_file()
    k6_source = K6_SCRIPT.read_text(encoding="utf-8")
    assert "X-Router-Tier" in k6_source
    assert "X-Router-Variant" in k6_source
    assert "/v1/chat/completions" in k6_source
    assert LOCUSTFILE.is_file()
    ast.parse(LOCUSTFILE.read_text(encoding="utf-8"))
    runner = REPO_ROOT / "scripts" / "run-loadtest.sh"
    assert runner.is_file()
    assert runner.stat().st_mode & 0o111
    capture = REPO_ROOT / "scripts" / "capture-observability-screenshots.sh"
    assert capture.is_file()
    assert capture.stat().st_mode & 0o111
