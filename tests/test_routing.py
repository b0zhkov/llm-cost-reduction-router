"""Pareto threshold routing between local and frontier tiers."""

from __future__ import annotations

from fastapi.testclient import TestClient
from tests.conftest import chat_payload

from llm_router.backends.mock_backend import MockLLMBackend
from llm_router.cache.store import InMemoryCacheStore
from llm_router.config import Settings
from llm_router.gateway.app import create_app
from llm_router.routing.heuristic import HeuristicRouter
from llm_router.schemas import ChatMessage, Tier

SIMPLE = "Say hello in one short sentence."
HARD = (
    "Prove the theorem step by step and analyze the complexity of this Python snippet:\n"
    "```python\n"
    "def solve(items):\n"
    "    return sorted(items)\n"
    "```\n"
    "Also cite the relevant statute article and obligation deadline."
)


def test_heuristic_prefers_local_for_simple_prompts() -> None:
    decision = HeuristicRouter(threshold=0.65).score([ChatMessage(role="user", content=SIMPLE)])
    assert decision.calibrated_prob >= 0.65
    assert decision.selected_tier is Tier.LOCAL
    assert decision.router_version == "heuristic-v0"
    assert decision.latency_ms >= 0.0


def test_heuristic_prefers_frontier_for_hard_prompts() -> None:
    decision = HeuristicRouter(threshold=0.65).score([ChatMessage(role="user", content=HARD)])
    assert decision.calibrated_prob < 0.65
    assert decision.selected_tier is Tier.FRONTIER


def test_gateway_routes_simple_prompt_to_local(client: TestClient) -> None:
    response = client.post("/v1/chat/completions", json=chat_payload(SIMPLE))
    assert response.status_code == 200
    assert response.headers["X-Router-Tier"] == "local"
    assert response.headers["X-Router-Fallback"] == "false"
    assert float(response.headers["X-Router-Confidence"]) >= 0.65
    assert response.json()["object"] == "chat.completion"


def test_gateway_routes_hard_prompt_to_frontier(client: TestClient) -> None:
    response = client.post("/v1/chat/completions", json=chat_payload(HARD))
    assert response.status_code == 200
    assert response.headers["X-Router-Tier"] == "frontier"
    assert float(response.headers["X-Router-Estimated-Savings-USD"]) == 0.0


def test_tau_one_forces_frontier_even_for_simple_prompts(
    local_backend: MockLLMBackend,
    frontier_backend: MockLLMBackend,
) -> None:
    settings = Settings(
        backend_mode="mock",
        router_threshold=1.0,
        mock_local_latency_ms=0.0,
        mock_frontier_latency_ms=0.0,
    )
    app = create_app(
        settings,
        router=HeuristicRouter(threshold=1.0),
        cache=InMemoryCacheStore(),
        local_backend=local_backend,
        frontier_backend=frontier_backend,
    )
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload(SIMPLE))
    assert response.status_code == 200
    assert response.headers["X-Router-Tier"] == "frontier"
    assert local_backend.calls == []
    assert len(frontier_backend.calls) == 1


def test_tau_zero_forces_local_even_for_hard_prompts(
    local_backend: MockLLMBackend,
    frontier_backend: MockLLMBackend,
) -> None:
    settings = Settings(
        backend_mode="mock",
        router_threshold=0.0,
        mock_local_latency_ms=0.0,
        mock_frontier_latency_ms=0.0,
    )
    app = create_app(
        settings,
        router=HeuristicRouter(threshold=0.0),
        cache=InMemoryCacheStore(),
        local_backend=local_backend,
        frontier_backend=frontier_backend,
    )
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload(HARD))
    assert response.status_code == 200
    assert response.headers["X-Router-Tier"] == "local"
    assert len(local_backend.calls) == 1
    assert frontier_backend.calls == []
