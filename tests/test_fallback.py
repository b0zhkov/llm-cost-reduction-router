"""Local failures escalate to frontier and open the circuit breaker."""

from __future__ import annotations

from fastapi.testclient import TestClient
from tests.conftest import chat_payload

from llm_router.backends.mock_backend import MockLLMBackend
from llm_router.cache.store import InMemoryCacheStore
from llm_router.config import Settings
from llm_router.gateway.app import create_app
from llm_router.routing.circuit_breaker import CircuitBreaker, CircuitState
from llm_router.routing.heuristic import HeuristicRouter
from llm_router.schemas import Tier

SIMPLE = "Say hello in one short sentence."


def test_local_error_falls_back_to_frontier() -> None:
    local = MockLLMBackend(tier=Tier.LOCAL, model_name="local-llama", fail=True)
    frontier = MockLLMBackend(tier=Tier.FRONTIER, model_name="gpt-4o-mini")
    settings = Settings(backend_mode="mock", router_threshold=0.0, cache_enabled=False)
    app = create_app(
        settings,
        router=HeuristicRouter(threshold=0.0),
        cache=InMemoryCacheStore(),
        local_backend=local,
        frontier_backend=frontier,
        circuit_breaker=CircuitBreaker(failure_threshold=5),
    )
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload(SIMPLE))
    assert response.status_code == 200
    assert response.headers["X-Router-Tier"] == "frontier"
    assert response.headers["X-Router-Fallback"] == "true"
    assert len(local.calls) == 1
    assert len(frontier.calls) == 1


def test_circuit_opens_after_threshold_failures_and_skips_local() -> None:
    local = MockLLMBackend(tier=Tier.LOCAL, model_name="local-llama", fail=True)
    frontier = MockLLMBackend(tier=Tier.FRONTIER, model_name="gpt-4o-mini")
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout_seconds=60.0)
    settings = Settings(
        backend_mode="mock",
        router_threshold=0.0,
        cache_enabled=False,
        circuit_breaker_failure_threshold=2,
    )
    app = create_app(
        settings,
        router=HeuristicRouter(threshold=0.0),
        cache=InMemoryCacheStore(),
        local_backend=local,
        frontier_backend=frontier,
        circuit_breaker=breaker,
    )
    with TestClient(app) as client:
        first = client.post("/v1/chat/completions", json=chat_payload(SIMPLE))
        second = client.post("/v1/chat/completions", json=chat_payload(SIMPLE + " again"))
        third = client.post("/v1/chat/completions", json=chat_payload(SIMPLE + " third"))
        metrics = client.get("/metrics").text

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 200
    assert breaker.state is CircuitState.OPEN
    assert len(local.calls) == 2
    assert len(frontier.calls) == 3
    assert third.headers["X-Router-Fallback"] == "true"
    assert third.headers["X-Router-Tier"] == "frontier"
    assert "llm_router_circuit_breaker_state 2.0" in metrics


def test_circuit_breaker_half_open_recovers_after_success() -> None:
    now = {"t": 0.0}

    def clock() -> float:
        return now["t"]

    breaker = CircuitBreaker(
        failure_threshold=1,
        recovery_timeout_seconds=5.0,
        half_open_success_threshold=1,
        clock=clock,
    )
    breaker.record_failure()
    assert breaker.state is CircuitState.OPEN
    assert breaker.allow_request() is False
    now["t"] = 5.0
    assert breaker.state is CircuitState.HALF_OPEN
    assert breaker.allow_request() is True
    breaker.record_success()
    assert breaker.state is CircuitState.CLOSED
