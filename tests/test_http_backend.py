"""HTTP backend forwards extras and honors upstream timeouts."""

from __future__ import annotations

import httpx
import pytest
import respx

from llm_router.backends.base import BackendError
from llm_router.backends.http_backend import OpenAICompatibleBackend
from llm_router.schemas import ChatCompletionRequest, ChatMessage, Tier


def _completion_body() -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "local-llama",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }


@pytest.mark.asyncio
@respx.mock
async def test_http_backend_forwards_unknown_fields_and_auth() -> None:
    route = respx.post("http://local.test/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_completion_body())
    )
    backend = OpenAICompatibleBackend(
        tier=Tier.LOCAL,
        base_url="http://local.test/v1",
        api_key="secret",
        timeout_seconds=120.0,
    )
    request = ChatCompletionRequest.model_validate(
        {
            "model": "local-llama",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": True},
            "min_p": 0.1,
            "n": 2,
        }
    )
    try:
        response = await backend.complete(request)
    finally:
        await backend.aclose()

    assert response.choices[0].message.content == "ok"
    assert route.called
    sent = route.calls.last.request
    assert sent.headers["Authorization"] == "Bearer secret"
    payload = sent.content
    assert b"chat_template_kwargs" in payload
    assert b"min_p" in payload
    assert b'"n":2' in payload or b'"n": 2' in payload


@pytest.mark.asyncio
@respx.mock
async def test_http_backend_timeout_becomes_backend_error() -> None:
    respx.post("http://frontier.test/v1/chat/completions").mock(
        side_effect=httpx.TimeoutException("slow")
    )
    backend = OpenAICompatibleBackend(
        tier=Tier.FRONTIER,
        base_url="http://frontier.test/v1",
        timeout_seconds=1.0,
    )
    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hi")])
    try:
        with pytest.raises(BackendError, match="timed out"):
            await backend.complete(request)
    finally:
        await backend.aclose()
