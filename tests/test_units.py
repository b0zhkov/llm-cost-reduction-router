"""Additional unit coverage for cache fallback, backends, and heuristics."""

from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from tests.conftest import chat_payload

from llm_router.backends.base import BackendError
from llm_router.backends.http_backend import OpenAICompatibleBackend
from llm_router.backends.mock_backend import MockLLMBackend
from llm_router.cache.store import InMemoryCacheStore, build_cache_store
from llm_router.config import Settings
from llm_router.cost import usage_from_response
from llm_router.gateway.app import create_app
from llm_router.routing.circuit_breaker import CircuitBreaker
from llm_router.routing.heuristic import HeuristicRouter
from llm_router.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Tier,
)


@pytest.mark.asyncio
async def test_in_memory_cache_expires_entries() -> None:
    store = InMemoryCacheStore()
    await store.set("k", "v", ttl_seconds=1)
    assert await store.get("k") == "v"
    store._items["k"] = ("v", 0.0)
    assert await store.get("k") is None
    await store.close()


@pytest.mark.asyncio
async def test_build_cache_store_falls_back_when_redis_is_unreachable() -> None:
    settings = Settings(redis_url="redis://127.0.0.1:1/0")
    store = await build_cache_store(settings)
    assert isinstance(store, InMemoryCacheStore)
    await store.close()


@pytest.mark.asyncio
@respx.mock
async def test_http_backend_http_error_and_invalid_payload() -> None:
    respx.post("http://local.test/v1/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": "boom"})
    )
    backend = OpenAICompatibleBackend(tier=Tier.LOCAL, base_url="http://local.test/v1")
    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hi")])
    try:
        with pytest.raises(BackendError, match="request failed"):
            await backend.complete(request)
    finally:
        await backend.aclose()

    respx.post("http://local.test/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"id": "bad"})
    )
    backend = OpenAICompatibleBackend(tier=Tier.LOCAL, base_url="http://local.test/v1")
    try:
        with pytest.raises(BackendError, match="invalid completion"):
            await backend.complete(request)
    finally:
        await backend.aclose()


def test_usage_is_estimated_when_upstream_omits_usage() -> None:
    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="one two three")])
    response = ChatCompletionResponse(
        id="x",
        created=1,
        model="local-llama",
        choices=[],
        usage=None,
    )
    usage = usage_from_response(request, response)
    assert usage.prompt_tokens == 3
    assert usage.total_tokens >= 4


def test_heuristic_handles_multimodal_content_and_multi_turn() -> None:
    messages = [
        ChatMessage(role="system", content="You are helpful."),
        ChatMessage(
            role="user",
            content=[{"type": "text", "text": "Please continue."}],
        ),
        ChatMessage(role="assistant", content="Sure."),
        ChatMessage(role="user", content="And now the second turn."),
        ChatMessage(role="user", content="Third."),
        ChatMessage(role="user", content="Fourth turn with more context."),
    ]
    decision = HeuristicRouter().score(messages)
    assert "multi_turn" in decision.reason or "deep_multi_turn" in decision.reason
    assert 0.0 <= decision.calibrated_prob <= 1.0


def test_streaming_requests_are_accepted(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json=chat_payload("hello", extra={"stream": True}),
    ) as response:
        body = "".join(response.iter_text())
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "data: [DONE]" in body


def test_frontier_failure_returns_502() -> None:
    local = MockLLMBackend(tier=Tier.LOCAL, model_name="local-llama")
    frontier = MockLLMBackend(tier=Tier.FRONTIER, model_name="gpt-4o-mini", fail=True)
    settings = Settings(backend_mode="mock", router_threshold=1.0, cache_enabled=False)
    app = create_app(
        settings,
        router=HeuristicRouter(threshold=1.0),
        local_backend=local,
        frontier_backend=frontier,
        circuit_breaker=CircuitBreaker(),
    )
    with TestClient(app) as test_client:
        response = test_client.post("/v1/chat/completions", json=chat_payload("hello"))
    assert response.status_code == 502
