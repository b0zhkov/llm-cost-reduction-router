"""Schema extras and OpenAI-compatible defaults."""

from __future__ import annotations

from llm_router.schemas import ChatCompletionRequest, Tier


def test_request_keeps_unknown_fields() -> None:
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": False},
            "min_p": 0.02,
        }
    )
    payload = request.upstream_payload()
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["min_p"] == 0.02


def test_tier_values_are_lowercase() -> None:
    assert Tier.LOCAL.value == "local"
    assert Tier.FRONTIER.value == "frontier"
