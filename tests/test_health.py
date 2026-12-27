"""Liveness, readiness, models, and metrics endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient
from tests.conftest import chat_payload

from llm_router.gateway.app import create_app


def test_healthz_is_always_ok(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readyz_is_ok_after_startup(client: TestClient) -> None:
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_readyz_is_503_before_initialization() -> None:
    app = create_app()
    with TestClient(app) as started:
        started.app.state.runtime.ready = False
        response = started.get("/readyz")
    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_models_lists_local_and_frontier(client: TestClient) -> None:
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    ids = {item["id"] for item in body["data"]}
    assert ids == {"local-llama", "gpt-4o-mini"}


def test_metrics_exposes_prometheus_series(client: TestClient) -> None:
    completion = client.post("/v1/chat/completions", json=chat_payload("Say hello."))
    assert completion.status_code == 200
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    text = metrics.text
    assert "llm_router_requests_total" in text
    assert "llm_router_decision_latency_seconds" in text
    assert "llm_router_upstream_latency_seconds" in text
    assert "llm_router_request_latency_seconds" in text
    assert "llm_router_cache_misses_total" in text
    assert "llm_router_circuit_breaker_state" in text
    assert "llm_router_estimated_savings_usd_total" in text
    assert "llm_router_estimated_cost_usd_total" in text
