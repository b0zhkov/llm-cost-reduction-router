"""Shared fixtures for gateway and unit tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from llm_router.backends.mock_backend import MockLLMBackend
from llm_router.cache.store import InMemoryCacheStore
from llm_router.config import Settings
from llm_router.gateway.app import create_app
from llm_router.routing.circuit_breaker import CircuitBreaker
from llm_router.routing.heuristic import HeuristicRouter
from llm_router.schemas import Tier


@pytest.fixture
def settings() -> Settings:
    return Settings(
        backend_mode="mock",
        router_threshold=0.65,
        cache_enabled=True,
        cache_max_temperature=0.0,
        mock_local_latency_ms=0.0,
        mock_frontier_latency_ms=0.0,
        circuit_breaker_failure_threshold=3,
        circuit_breaker_recovery_timeout_seconds=30.0,
        local_model_name="local-llama",
        frontier_model_name="gpt-4o-mini",
    )


@pytest.fixture
def local_backend() -> MockLLMBackend:
    return MockLLMBackend(tier=Tier.LOCAL, model_name="local-llama", latency_ms=0.0)


@pytest.fixture
def frontier_backend() -> MockLLMBackend:
    return MockLLMBackend(tier=Tier.FRONTIER, model_name="gpt-4o-mini", latency_ms=0.0)


@pytest.fixture
def client(
    settings: Settings,
    local_backend: MockLLMBackend,
    frontier_backend: MockLLMBackend,
) -> Iterator[TestClient]:
    app = create_app(
        settings,
        router=HeuristicRouter(threshold=settings.router_threshold),
        cache=InMemoryCacheStore(),
        local_backend=local_backend,
        frontier_backend=frontier_backend,
        circuit_breaker=CircuitBreaker(
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_timeout_seconds=settings.circuit_breaker_recovery_timeout_seconds,
        ),
    )
    with TestClient(app) as test_client:
        yield test_client


def chat_payload(
    content: str,
    *,
    temperature: float | None = 0.0,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "model": "local-llama",
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
    }
    if extra:
        payload.update(extra)
    return payload
