"""OpenAI-compatible SSE streaming, TTFT metrics, and stream error handling."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from tests.conftest import chat_payload

from llm_router.backends.base import BackendError
from llm_router.backends.http_backend import OpenAICompatibleBackend
from llm_router.backends.mock_backend import MockLLMBackend
from llm_router.cache.store import InMemoryCacheStore
from llm_router.config import Settings
from llm_router.gateway.app import create_app
from llm_router.observability.metrics import Metrics
from llm_router.routing.circuit_breaker import CircuitBreaker
from llm_router.routing.heuristic import HeuristicRouter
from llm_router.schemas import ChatCompletionRequest, ChatMessage, Tier
from llm_router.streaming import event_has_token, format_sse, split_sse_buffer

SIMPLE = "Say hello in one short sentence."
HARD = "Prove the theorem step by step and analyze the complexity."


def _read_stream(client: TestClient, payload: dict[str, object]) -> tuple[httpx.Response, str]:
    with client.stream("POST", "/v1/chat/completions", json=payload) as response:
        body = "".join(response.iter_text())
        return response, body


def _sse_payloads(body: str) -> list[str]:
    events, remainder = split_sse_buffer(body if body.endswith("\n\n") else body + "\n\n")
    assert remainder.strip() == ""
    return events


def test_sse_helpers_detect_tokens_and_done() -> None:
    chunk = format_sse(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}],
        }
    ).decode()
    events, _ = split_sse_buffer(chunk)
    assert event_has_token(events[0]) is True
    assert event_has_token("[DONE]") is False


def test_streaming_response_is_openai_sse_with_router_headers(client: TestClient) -> None:
    response, body = _read_stream(client, chat_payload(SIMPLE, extra={"stream": True}))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["X-Router-Tier"] in {"local", "frontier"}
    assert response.headers["X-Router-Variant"]
    assert response.headers["X-Router-Cache"] == "BYPASS"
    payloads = _sse_payloads(body)
    assert payloads[-1] == "[DONE]"
    first = json.loads(payloads[0])
    assert first["object"] == "chat.completion.chunk"
    assert any(event_has_token(item) for item in payloads if item != "[DONE]")


def test_streaming_records_ttft_and_duration(client: TestClient) -> None:
    _read_stream(client, chat_payload(SIMPLE, extra={"stream": True}))
    metrics = client.get("/metrics").text
    assert "llm_router_ttft_seconds" in metrics
    assert "llm_router_stream_duration_seconds" in metrics
    assert 'llm_router_ttft_seconds_count{model="local-llama",tier="local"}' in metrics or (
        "llm_router_ttft_seconds_count" in metrics
    )


def test_streaming_bypasses_cache(client: TestClient) -> None:
    payload = chat_payload(SIMPLE, extra={"stream": True})
    first, _ = _read_stream(client, payload)
    second, _ = _read_stream(client, payload)
    assert first.headers["X-Router-Cache"] == "BYPASS"
    assert second.headers["X-Router-Cache"] == "BYPASS"


def test_streaming_falls_back_when_local_fails_before_first_token() -> None:
    local = MockLLMBackend(tier=Tier.LOCAL, model_name="local-llama", fail=True)
    frontier = MockLLMBackend(tier=Tier.FRONTIER, model_name="gpt-4o-mini")
    settings = Settings(
        backend_mode="mock",
        router_threshold=0.0,
        cache_enabled=False,
        mock_local_latency_ms=0.0,
        mock_frontier_latency_ms=0.0,
    )
    app = create_app(
        settings,
        router=HeuristicRouter(threshold=0.0),
        cache=InMemoryCacheStore(),
        local_backend=local,
        frontier_backend=frontier,
        circuit_breaker=CircuitBreaker(),
        metrics=Metrics(),
    )
    with TestClient(app) as client:
        response, body = _read_stream(client, chat_payload(SIMPLE, extra={"stream": True}))
        metrics = client.get("/metrics").text
    assert response.status_code == 200
    assert response.headers["X-Router-Tier"] == "frontier"
    assert response.headers["X-Router-Fallback"] == "true"
    assert "data: [DONE]" in body
    assert frontier.calls
    assert "llm_router_circuit_breaker_state" in metrics


def test_streaming_frontier_failure_returns_502() -> None:
    local = MockLLMBackend(tier=Tier.LOCAL, model_name="local-llama")
    frontier = MockLLMBackend(tier=Tier.FRONTIER, model_name="gpt-4o-mini", fail=True)
    settings = Settings(
        backend_mode="mock",
        router_threshold=1.0,
        cache_enabled=False,
        mock_local_latency_ms=0.0,
        mock_frontier_latency_ms=0.0,
    )
    app = create_app(
        settings,
        router=HeuristicRouter(threshold=1.0),
        cache=InMemoryCacheStore(),
        local_backend=local,
        frontier_backend=frontier,
        circuit_breaker=CircuitBreaker(),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json=chat_payload(HARD, extra={"stream": True}),
        )
        metrics = client.get("/metrics").text
    assert response.status_code == 502
    assert "llm_router_stream_errors_total" in metrics


class _BrokenAfterFirstChunk(MockLLMBackend):
    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[bytes]:
        first = True
        async for chunk in super().stream(request):
            if first:
                first = False
                yield chunk
                continue
            raise BackendError("upstream stream broke")


def test_streaming_midstream_error_emits_sse_error_and_done() -> None:
    local = _BrokenAfterFirstChunk(tier=Tier.LOCAL, model_name="local-llama")
    frontier = MockLLMBackend(tier=Tier.FRONTIER, model_name="gpt-4o-mini")
    settings = Settings(
        backend_mode="mock",
        router_threshold=0.0,
        cache_enabled=False,
        mock_local_latency_ms=0.0,
        mock_frontier_latency_ms=0.0,
    )
    app = create_app(
        settings,
        router=HeuristicRouter(threshold=0.0),
        cache=InMemoryCacheStore(),
        local_backend=local,
        frontier_backend=frontier,
        circuit_breaker=CircuitBreaker(),
    )
    with TestClient(app) as client:
        response, body = _read_stream(client, chat_payload(SIMPLE, extra={"stream": True}))
        metrics = client.get("/metrics").text
    assert response.status_code == 200
    assert "upstream stream failed" in body
    assert "data: [DONE]" in body
    assert "llm_router_stream_errors_total" in metrics


@pytest.mark.asyncio
@respx.mock
async def test_http_backend_streams_upstream_sse_bytes() -> None:
    sse = (
        b'data: {"id":"chatcmpl-up","object":"chat.completion.chunk","choices":'
        b'[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}\n\n'
        b"data: [DONE]\n\n"
    )
    respx.post("http://local.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            content=sse,
            headers={"Content-Type": "text/event-stream"},
        )
    )
    backend = OpenAICompatibleBackend(
        tier=Tier.LOCAL,
        base_url="http://local.test/v1",
        timeout_seconds=5.0,
    )
    request = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="hi")],
        stream=True,
        chat_template_kwargs={"enable_thinking": False},
        min_p=0.05,
        n=1,
    )
    chunks: list[bytes] = []
    try:
        async for chunk in backend.stream(request):
            chunks.append(chunk)
    finally:
        await backend.aclose()
    joined = b"".join(chunks)
    assert b"data: [DONE]" in joined
    sent = respx.calls.last.request
    payload = json.loads(sent.content)
    assert payload["stream"] is True
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["min_p"] == 0.05
    assert payload["n"] == 1


@pytest.mark.asyncio
@respx.mock
async def test_http_backend_stream_http_error_becomes_backend_error() -> None:
    respx.post("http://frontier.test/v1/chat/completions").mock(
        return_value=httpx.Response(503, text="nope")
    )
    backend = OpenAICompatibleBackend(
        tier=Tier.FRONTIER,
        base_url="http://frontier.test/v1",
        timeout_seconds=5.0,
    )
    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hi")], stream=True)
    try:
        with pytest.raises(BackendError, match="stream failed"):
            async for _chunk in backend.stream(request):
                pass
    finally:
        await backend.aclose()
