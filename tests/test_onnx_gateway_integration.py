"""Export ONNX, serve router-service, and route a completion through the gateway."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from tests.conftest import chat_payload

from llm_router.backends.mock_backend import MockLLMBackend
from llm_router.cache.store import InMemoryCacheStore
from llm_router.config import Settings
from llm_router.gateway.app import create_app
from llm_router.observability.metrics import Metrics
from llm_router.router_service.app import create_app as create_scorer_app
from llm_router.router_service.config import RouterServiceSettings
from llm_router.routing.circuit_breaker import CircuitBreaker
from llm_router.routing.heuristic import HeuristicRouter
from llm_router.routing.http_onnx import HttpOnnxRouter
from llm_router.schemas import Tier

pytest.importorskip("onnxruntime")
pytest.importorskip("torch")

pytestmark = pytest.mark.onnx

SIMPLE = "Say hello in one short sentence."


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def onnx_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from llm_router.router_service.bootstrap import bootstrap_tiny_bundle

    output_dir = tmp_path_factory.mktemp("gateway-onnx")
    bootstrap_tiny_bundle(output_dir, epochs=4, seed=13)
    return output_dir


@pytest.fixture(scope="module")
def live_scorer(onnx_bundle: Path) -> Iterator[str]:
    port = _free_port()
    settings = RouterServiceSettings(
        router_model_dir=onnx_bundle,
        router_auto_bootstrap=False,
        router_host="127.0.0.1",
        router_port=port,
    )
    app = create_scorer_app(settings)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            response = httpx.get(f"{base_url}/readyz", timeout=0.5)
            if response.status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    else:
        server.should_exit = True
        raise RuntimeError("router-service did not become ready")
    try:
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_gateway_routes_through_live_onnx_scorer(live_scorer: str) -> None:
    metrics = Metrics()
    router = HttpOnnxRouter(
        base_url=live_scorer,
        timeout_ms=500,
        threshold=0.65,
        fallback=HeuristicRouter(threshold=0.65),
        metrics=metrics,
        variant="v1",
    )
    settings = Settings(
        backend_mode="mock",
        router_threshold=0.65,
        cache_enabled=False,
        mock_local_latency_ms=0.0,
        mock_frontier_latency_ms=0.0,
    )
    app = create_app(
        settings,
        router=router,
        cache=InMemoryCacheStore(),
        local_backend=MockLLMBackend(tier=Tier.LOCAL, model_name="local-llama", latency_ms=0.0),
        frontier_backend=MockLLMBackend(
            tier=Tier.FRONTIER, model_name="gpt-4o-mini", latency_ms=0.0
        ),
        metrics=metrics,
    )
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "min_p": 0.05, "n": 1}
    with TestClient(app) as client:
        scored = httpx.post(
            f"{live_scorer}/score",
            json={"prompt": SIMPLE, "messages": [{"role": "user", "content": SIMPLE}]},
            timeout=2.0,
        )
        completion = client.post("/v1/chat/completions", json=chat_payload(SIMPLE, extra=extra))
        gateway_metrics = client.get("/metrics").text
        scorer_metrics = httpx.get(f"{live_scorer}/metrics", timeout=2.0).text

    assert scored.status_code == 200
    assert completion.status_code == 200
    assert completion.json()["object"] == "chat.completion"
    assert completion.headers["X-Router-Tier"] in {"local", "frontier"}
    assert "X-Router-Score" in completion.headers
    assert completion.headers["X-Router-Variant"] == "v1"
    assert completion.headers["X-Router-Fallback"] == "false"
    assert "router_service_latency_seconds" in gateway_metrics
    assert "router_service_requests_total" in scorer_metrics
    assert "router_service_p_escalate" in scorer_metrics


def test_gateway_falls_back_when_router_service_is_down() -> None:
    metrics = Metrics()
    router = HttpOnnxRouter(
        base_url="http://127.0.0.1:9",
        timeout_ms=50,
        threshold=0.65,
        fallback=HeuristicRouter(threshold=0.65),
        circuit_breaker=CircuitBreaker(failure_threshold=1, recovery_timeout_seconds=30),
        metrics=metrics,
    )
    settings = Settings(
        backend_mode="mock",
        router_threshold=0.0,
        cache_enabled=False,
        mock_local_latency_ms=0.0,
        mock_frontier_latency_ms=0.0,
    )
    app = create_app(
        settings,
        router=router,
        cache=InMemoryCacheStore(),
        local_backend=MockLLMBackend(tier=Tier.LOCAL, model_name="local-llama", latency_ms=0.0),
        frontier_backend=MockLLMBackend(
            tier=Tier.FRONTIER, model_name="gpt-4o-mini", latency_ms=0.0
        ),
        circuit_breaker=CircuitBreaker(failure_threshold=3),
        metrics=metrics,
    )
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload(SIMPLE))
        rendered = client.get("/metrics").text
    assert response.status_code == 200
    assert response.json()["object"] == "chat.completion"
    assert response.headers["X-Router-Fallback"] == "true"
    assert response.headers["X-Router-Variant"] == "heuristic"
    assert "router_service_fallback_total" in rendered
