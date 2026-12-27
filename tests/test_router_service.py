"""ONNX router-service loader, probes, scoring, and bootstrap."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llm_router.router_service.app import create_app
from llm_router.router_service.bootstrap import artifacts_exist, ensure_artifacts
from llm_router.router_service.config import RouterServiceSettings
from llm_router.router_service.model import OnnxRouterModel
from llm_router.router_service.schemas import ScoreRequest, conversation_text
from llm_router.router_service.tokenize import encode_texts
from llm_router.schemas import ChatMessage, Tier

pytest.importorskip("onnxruntime")
pytest.importorskip("numpy")

torch = pytest.importorskip("torch")

from llm_router.training.tokenize import encode_texts as torch_encode_texts  # noqa: E402

pytestmark = pytest.mark.onnx


@pytest.fixture(scope="module")
def onnx_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from llm_router.router_service.bootstrap import bootstrap_tiny_bundle

    output_dir = tmp_path_factory.mktemp("tiny-router")
    bootstrap_tiny_bundle(output_dir, epochs=4, seed=13)
    return output_dir


@pytest.fixture
def scorer_client(onnx_bundle: Path) -> TestClient:
    settings = RouterServiceSettings(
        router_model_dir=onnx_bundle,
        router_auto_bootstrap=False,
        router_model_version="tiny-router-v1",
    )
    return TestClient(create_app(settings))


def test_numpy_tokenizer_matches_training_encoder() -> None:
    texts = ["Say hello in one sentence.", "Докажи теоремата стъпка по стъпка."]
    np_ids, np_mask = encode_texts(texts)
    torch_ids, torch_mask = torch_encode_texts(texts)
    assert np_ids.tolist() == torch_ids.tolist()
    assert np_mask.tolist() == torch_mask.tolist()


def test_score_request_requires_text() -> None:
    with pytest.raises(ValueError, match="provide prompt"):
        ScoreRequest()


def test_conversation_text_flattens_system_and_messages() -> None:
    payload = ScoreRequest(
        system_prompt="You are helpful.",
        messages=[ChatMessage(role="user", content="Hello")],
        prompt="Follow up",
    )
    text = conversation_text(payload)
    assert "You are helpful." in text
    assert "Hello" in text
    assert "Follow up" in text


def test_ensure_artifacts_without_bootstrap_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="ROUTER_AUTO_BOOTSTRAP"):
        ensure_artifacts(
            onnx_path=tmp_path / "router.onnx",
            metadata_path=tmp_path / "router_metadata.json",
            auto_bootstrap=False,
        )


def test_onnx_model_scores_text(onnx_bundle: Path) -> None:
    model = OnnxRouterModel(onnx_bundle / "router.onnx", onnx_bundle / "router_metadata.json")
    result = model.score_text("Say hello in one short sentence.")
    assert 0.0 <= result.p_escalate <= 1.0
    assert result.tier in {Tier.LOCAL, Tier.FRONTIER}
    assert result.calibrated is True
    assert result.latency_ms >= 0.0
    assert result.model_version


def test_health_ready_metrics_and_score(scorer_client: TestClient) -> None:
    with scorer_client as client:
        health = client.get("/healthz")
        ready = client.get("/readyz")
        scored = client.post(
            "/score",
            json={
                "prompt": "Say hello in one short sentence.",
                "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
                "system_prompt": "Be brief.",
                "request_id": "req-1",
                "metadata": {"source": "test"},
            },
        )
        metrics = client.get("/metrics")

    assert health.status_code == 200
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert scored.status_code == 200
    body = scored.json()
    assert set(body) >= {
        "p_escalate",
        "tier",
        "threshold",
        "temperature",
        "model_version",
        "latency_ms",
        "calibrated",
    }
    assert body["tier"] in {"local", "frontier"}
    assert body["calibrated"] is True
    assert metrics.status_code == 200
    text = metrics.text
    assert "router_service_requests_total" in text
    assert "router_service_score_latency_seconds" in text
    assert "router_service_p_escalate" in text
    assert "router_service_model_version_info" in text


def test_readyz_is_503_when_model_missing(tmp_path: Path) -> None:
    settings = RouterServiceSettings(
        router_model_dir=tmp_path,
        router_auto_bootstrap=False,
    )
    with TestClient(create_app(settings)) as client:
        health = client.get("/healthz")
        ready = client.get("/readyz")
        scored = client.post("/score", json={"prompt": "hello"})
    assert health.status_code == 200
    assert ready.status_code == 503
    assert scored.status_code == 503


def test_bootstrap_writes_artifacts(tmp_path: Path) -> None:
    onnx_path, metadata_path = ensure_artifacts(
        onnx_path=tmp_path / "router.onnx",
        metadata_path=tmp_path / "router_metadata.json",
        auto_bootstrap=True,
        epochs=2,
        seed=13,
    )
    assert artifacts_exist(onnx_path, metadata_path)
