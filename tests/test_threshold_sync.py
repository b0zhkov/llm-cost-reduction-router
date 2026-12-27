"""Training metadata tau must become the serving default unless overridden."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.conftest import chat_payload

from llm_router.backends.mock_backend import MockLLMBackend
from llm_router.cache.store import InMemoryCacheStore
from llm_router.config import Settings
from llm_router.gateway.app import create_app
from llm_router.routing.circuit_breaker import CircuitBreaker
from llm_router.routing.heuristic import HeuristicRouter
from llm_router.schemas import Tier
from llm_router.threshold import (
    load_optimal_tau_from_metadata,
    resolve_router_threshold,
    serving_tau_fields,
)

SIMPLE = "Say hello in one short sentence."


def _write_metadata(path: Path, tau: float, *, quality: float = 0.95) -> None:
    payload = {
        "temperature": 1.2,
        **serving_tau_fields(tau, quality_retention_target=quality),
        "router_version": "tiny-router-v1",
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_resolve_prefers_explicit_override(tmp_path: Path) -> None:
    metadata = tmp_path / "router_metadata.json"
    _write_metadata(metadata, 0.55)
    assert resolve_router_threshold(0.80, metadata_path=metadata) == pytest.approx(0.80)
    assert resolve_router_threshold(None, metadata_path=metadata) == pytest.approx(0.55)
    assert resolve_router_threshold(None, service_tau=0.40) == pytest.approx(0.40)
    assert resolve_router_threshold(None) == pytest.approx(0.65)
    assert load_optimal_tau_from_metadata(metadata) == pytest.approx(0.55)


def test_empty_router_threshold_env_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROUTER_THRESHOLD", "")
    settings = Settings()
    assert settings.router_threshold is None


def test_explicit_router_threshold_env_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROUTER_THRESHOLD", "0.80")
    settings = Settings()
    assert settings.router_threshold == pytest.approx(0.80)


def test_gateway_loads_tau_from_metadata_when_unset(tmp_path: Path) -> None:
    metadata = tmp_path / "router_metadata.json"
    _write_metadata(metadata, 0.99)
    settings = Settings(
        backend_mode="mock",
        router_threshold=None,
        router_metadata_path=metadata,
        cache_enabled=False,
        mock_local_latency_ms=0.0,
        mock_frontier_latency_ms=0.0,
    )
    app = create_app(
        settings,
        cache=InMemoryCacheStore(),
        local_backend=MockLLMBackend(tier=Tier.LOCAL, model_name="local-llama"),
        frontier_backend=MockLLMBackend(tier=Tier.FRONTIER, model_name="gpt-4o-mini"),
        circuit_breaker=CircuitBreaker(),
    )
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload(SIMPLE))
        runtime = client.app.state.runtime
    assert response.status_code == 200
    assert runtime.settings.router_threshold == pytest.approx(0.99)
    # A simple prompt scores below 0.99, so the metadata tau escalates it.
    assert response.headers["X-Router-Tier"] == "frontier"


def test_gateway_honors_explicit_threshold_over_metadata(tmp_path: Path) -> None:
    metadata = tmp_path / "router_metadata.json"
    _write_metadata(metadata, 0.99)
    settings = Settings(
        backend_mode="mock",
        router_threshold=0.0,
        router_metadata_path=metadata,
        cache_enabled=False,
        mock_local_latency_ms=0.0,
        mock_frontier_latency_ms=0.0,
    )
    app = create_app(
        settings,
        router=HeuristicRouter(threshold=0.0),
        cache=InMemoryCacheStore(),
        local_backend=MockLLMBackend(tier=Tier.LOCAL, model_name="local-llama"),
        frontier_backend=MockLLMBackend(tier=Tier.FRONTIER, model_name="gpt-4o-mini"),
        circuit_breaker=CircuitBreaker(),
    )
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload(SIMPLE))
        runtime = client.app.state.runtime
    assert response.status_code == 200
    assert runtime.settings.router_threshold == pytest.approx(0.0)
    assert response.headers["X-Router-Tier"] == "local"


@pytest.mark.onnx
def test_router_service_serves_metadata_tau(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("torch")
    from llm_router.router_service.app import create_app as create_scorer
    from llm_router.router_service.bootstrap import bootstrap_tiny_bundle
    from llm_router.router_service.config import RouterServiceSettings
    from llm_router.router_service.model import OnnxRouterModel

    bootstrap_tiny_bundle(tmp_path, epochs=4, seed=13)
    metadata = json.loads((tmp_path / "router_metadata.json").read_text(encoding="utf-8"))
    assert "optimal_tau" in metadata
    assert metadata["optimal_tau"] == metadata["threshold"]
    assert metadata["quality_retention_target"] == pytest.approx(0.95)
    assert metadata.get("tau_split") == "validation"

    loaded = OnnxRouterModel(tmp_path / "router.onnx", tmp_path / "router_metadata.json")
    assert loaded.metadata.threshold == pytest.approx(float(metadata["optimal_tau"]))

    overridden = OnnxRouterModel(
        tmp_path / "router.onnx",
        tmp_path / "router_metadata.json",
        threshold_override=0.12,
    )
    assert overridden.metadata.threshold == pytest.approx(0.12)

    settings = RouterServiceSettings(router_model_dir=tmp_path, router_threshold=None)
    with TestClient(create_scorer(settings)) as client:
        body = client.get("/metadata").json()
        ready = client.get("/readyz").json()
        scored = client.post("/score", json={"prompt": SIMPLE}).json()
    assert body["optimal_tau"] == pytest.approx(float(metadata["optimal_tau"]))
    assert ready["optimal_tau"] == pytest.approx(float(metadata["optimal_tau"]))
    assert scored["threshold"] == pytest.approx(float(metadata["optimal_tau"]))

    override_settings = RouterServiceSettings(router_model_dir=tmp_path, router_threshold=0.33)
    with TestClient(create_scorer(override_settings)) as client:
        scored = client.post("/score", json={"prompt": SIMPLE}).json()
        meta = client.get("/metadata").json()
    assert scored["threshold"] == pytest.approx(0.33)
    assert meta["threshold"] == pytest.approx(0.33)


@pytest.mark.training
def test_train_cli_writes_validation_pareto_tau(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from llm_router.training.cli import eval_main, train_main

    artifacts = tmp_path / "cli-artifacts"
    reports = tmp_path / "reports"
    train_main(["--output-dir", str(artifacts), "--epochs", "8", "--seed", "13"])
    metadata = json.loads((artifacts / "router_metadata.json").read_text(encoding="utf-8"))
    calibration = json.loads((artifacts / "calibration.json").read_text(encoding="utf-8"))
    assert metadata["optimal_tau"] == metadata["threshold"]
    assert metadata["quality_retention_target"] == pytest.approx(0.95)
    assert metadata["tau_split"] == "validation"
    assert calibration["optimal_tau"] == metadata["optimal_tau"]
    serving_tau = float(metadata["optimal_tau"])

    eval_main(
        [
            "--artifacts",
            str(artifacts),
            "--report-dir",
            str(reports),
            "--gate",
        ]
    )
    updated = json.loads((artifacts / "router_metadata.json").read_text(encoding="utf-8"))
    report = json.loads((reports / "router_baseline.json").read_text(encoding="utf-8"))
    assert updated["optimal_tau"] == pytest.approx(serving_tau)
    assert updated["eval_optimal_tau"] == pytest.approx(float(report["optimal_threshold"]))
