"""Torch-free router-service unit tests for the slim CI extra."""

from __future__ import annotations

from fastapi.testclient import TestClient

from llm_router.router_service.app import create_app
from llm_router.router_service.config import RouterServiceSettings
from llm_router.router_service.model import ScoreResult
from llm_router.router_service.schemas import ScoreRequest, conversation_text
from llm_router.router_service.tokenize import encode_texts, hash_token, tokenize_text
from llm_router.schemas import ChatMessage, Tier


class _StubModel:
    ready = True
    model_version = "stub-v1"

    def score_text(self, text: str) -> ScoreResult:
        p_local = 0.8 if "hello" in text.lower() else 0.2
        return ScoreResult(
            p_escalate=1.0 - p_local,
            p_local=p_local,
            tier=Tier.LOCAL if p_local >= 0.65 else Tier.FRONTIER,
            threshold=0.65,
            temperature=1.0,
            model_version=self.model_version,
            latency_ms=1.5,
            calibrated=True,
            logit=1.0,
        )


def test_tokenize_and_hash_are_stable() -> None:
    assert tokenize_text("Hello, World!") == ["hello", "world"]
    assert hash_token("hello", 4096) == hash_token("hello", 4096)
    ids, mask = encode_texts(["hello world"])
    assert ids.shape[0] == 1
    assert int(mask[0].sum()) == 2


def test_conversation_text_reads_multimodal_parts() -> None:
    payload = ScoreRequest(
        messages=[
            ChatMessage(role="user", content=[{"type": "text", "text": "Part A"}]),
        ]
    )
    assert "Part A" in conversation_text(payload)


def test_stub_model_score_health_and_metrics() -> None:
    settings = RouterServiceSettings(router_auto_bootstrap=False)
    app = create_app(settings, model=_StubModel())  # type: ignore[arg-type]
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        ready = client.get("/readyz")
        scored = client.post("/score", json={"prompt": "Say hello"})
        metrics = client.get("/metrics").text
    assert ready.status_code == 200
    assert scored.status_code == 200
    body = scored.json()
    assert body["tier"] == "local"
    assert body["model_version"] == "stub-v1"
    assert "router_service_requests_total" in metrics
    assert "router_service_model_version_info" in metrics
