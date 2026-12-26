"""Exact cache hit/miss behavior for deterministic requests."""

from __future__ import annotations

from fastapi.testclient import TestClient
from tests.conftest import chat_payload

from llm_router.backends.mock_backend import MockLLMBackend
from llm_router.cache.store import cache_key_for_request, request_is_cacheable
from llm_router.config import Settings
from llm_router.schemas import ChatCompletionRequest, ChatMessage

SIMPLE = "Say hello in one short sentence."


def test_identical_deterministic_requests_hit_cache(
    client: TestClient,
    local_backend: MockLLMBackend,
) -> None:
    first = client.post("/v1/chat/completions", json=chat_payload(SIMPLE, temperature=0.0))
    second = client.post("/v1/chat/completions", json=chat_payload(SIMPLE, temperature=0.0))
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.headers["X-Router-Cache"] == "MISS"
    assert second.headers["X-Router-Cache"] == "HIT"
    assert first.json()["id"] == second.json()["id"]
    assert len(local_backend.calls) == 1
    metrics = client.get("/metrics").text
    assert "llm_router_cache_hits_total" in metrics
    assert "llm_router_cache_misses_total" in metrics


def test_high_temperature_bypasses_cache(
    client: TestClient,
    local_backend: MockLLMBackend,
) -> None:
    first = client.post("/v1/chat/completions", json=chat_payload(SIMPLE, temperature=0.8))
    second = client.post("/v1/chat/completions", json=chat_payload(SIMPLE, temperature=0.8))
    assert first.headers["X-Router-Cache"] == "BYPASS"
    assert second.headers["X-Router-Cache"] == "BYPASS"
    assert len(local_backend.calls) == 2


def test_different_prompts_are_cache_misses(client: TestClient) -> None:
    first = client.post("/v1/chat/completions", json=chat_payload("Hello A", temperature=0.0))
    second = client.post("/v1/chat/completions", json=chat_payload("Hello B", temperature=0.0))
    assert first.headers["X-Router-Cache"] == "MISS"
    assert second.headers["X-Router-Cache"] == "MISS"


def test_cache_key_is_stable_for_normalized_messages() -> None:
    left = ChatCompletionRequest(
        model="local-llama",
        messages=[ChatMessage(role="user", content="  hello  ")],
        temperature=0.0,
    )
    right = ChatCompletionRequest(
        model="local-llama",
        messages=[ChatMessage(role="user", content="hello")],
        temperature=0.0,
    )
    assert cache_key_for_request(left) == cache_key_for_request(right)


def test_streaming_requests_are_not_cacheable() -> None:
    settings = Settings(cache_enabled=True, cache_max_temperature=0.0)
    request = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="hi")],
        temperature=0.0,
        stream=True,
    )
    assert request_is_cacheable(request, settings) is False
