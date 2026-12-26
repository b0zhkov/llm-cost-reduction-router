"""Unknown llama.cpp fields must survive the gateway hop."""

from __future__ import annotations

from fastapi.testclient import TestClient
from tests.conftest import chat_payload

from llm_router.backends.mock_backend import MockLLMBackend


def test_llamacpp_fields_are_preserved_on_the_backend_request(
    client: TestClient,
    local_backend: MockLLMBackend,
) -> None:
    extra = {
        "chat_template_kwargs": {"enable_thinking": False},
        "min_p": 0.05,
        "n": 1,
        "mirostat": 2,
    }
    response = client.post(
        "/v1/chat/completions",
        json=chat_payload("Rewrite this sentence.", extra=extra),
    )
    assert response.status_code == 200
    assert local_backend.calls, "simple rewrite should stay on the local tier"
    forwarded = local_backend.calls[0]
    assert forwarded.n == 1
    dumped = forwarded.upstream_payload()
    assert dumped["chat_template_kwargs"] == {"enable_thinking": False}
    assert dumped["min_p"] == 0.05
    assert dumped["n"] == 1
    assert dumped["mirostat"] == 2
