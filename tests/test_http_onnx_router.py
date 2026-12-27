"""HttpOnnxRouter timeout, circuit breaker, and heuristic fallback."""

from __future__ import annotations

import httpx
import pytest
import respx

from llm_router.observability.metrics import Metrics
from llm_router.routing.circuit_breaker import CircuitBreaker, CircuitState
from llm_router.routing.heuristic import HeuristicRouter
from llm_router.routing.http_onnx import HttpOnnxRouter
from llm_router.schemas import ChatMessage, Tier

SIMPLE = [ChatMessage(role="user", content="Say hello in one short sentence.")]
SCORE_URL = "http://router-service:8001/score"


def _router(
    *,
    metrics: Metrics | None = None,
    breaker: CircuitBreaker | None = None,
    timeout_ms: int = 150,
) -> HttpOnnxRouter:
    return HttpOnnxRouter(
        base_url="http://router-service:8001",
        timeout_ms=timeout_ms,
        threshold=0.65,
        fallback=HeuristicRouter(threshold=0.65),
        circuit_breaker=breaker or CircuitBreaker(failure_threshold=2, recovery_timeout_seconds=30),
        metrics=metrics or Metrics(),
        variant="v1",
    )


@pytest.mark.asyncio
@respx.mock
async def test_ascore_maps_p_escalate_to_local_tier() -> None:
    respx.post(SCORE_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "p_escalate": 0.12,
                "tier": "local",
                "threshold": 0.65,
                "temperature": 1.1,
                "model_version": "tiny-router-v1",
                "latency_ms": 3.2,
                "calibrated": True,
            },
        )
    )
    metrics = Metrics()
    router = _router(metrics=metrics)
    decision = await router.ascore(SIMPLE)
    await router.aclose()
    assert decision.selected_tier is Tier.LOCAL
    assert decision.calibrated_prob == pytest.approx(0.88)
    assert decision.p_escalate == pytest.approx(0.12)
    assert decision.variant == "v1"
    assert decision.fallback is False
    rendered = metrics.render().decode()
    assert "router_service_latency_seconds" in rendered


@pytest.mark.asyncio
@respx.mock
async def test_timeout_falls_back_to_heuristic() -> None:
    respx.post(SCORE_URL).mock(side_effect=httpx.TimeoutException("slow"))
    metrics = Metrics()
    router = _router(metrics=metrics)
    decision = await router.ascore(SIMPLE)
    await router.aclose()
    assert decision.fallback is True
    assert decision.variant == "heuristic"
    assert "fallback:timeout" in decision.reason
    assert 'router_service_fallback_total{reason="timeout"}' in metrics.render().decode()


@pytest.mark.asyncio
@respx.mock
async def test_unready_falls_back_to_heuristic() -> None:
    respx.post(SCORE_URL).mock(return_value=httpx.Response(503, json={"detail": "not ready"}))
    router = _router()
    decision = await router.ascore(SIMPLE)
    await router.aclose()
    assert decision.fallback is True
    assert "fallback:unready" in decision.reason


@pytest.mark.asyncio
@respx.mock
async def test_circuit_opens_and_skips_router_service() -> None:
    route = respx.post(SCORE_URL).mock(return_value=httpx.Response(500, json={"detail": "boom"}))
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout_seconds=60)
    router = _router(breaker=breaker)
    first = await router.ascore(SIMPLE)
    second = await router.ascore(SIMPLE)
    third = await router.ascore(SIMPLE)
    await router.aclose()
    assert first.fallback is True
    assert second.fallback is True
    assert third.fallback is True
    assert "fallback:circuit_open" in third.reason
    assert breaker.state is CircuitState.OPEN
    assert route.call_count == 2


@respx.mock
def test_sync_score_success() -> None:
    respx.post(SCORE_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "p_escalate": 0.91,
                "tier": "frontier",
                "threshold": 0.65,
                "temperature": 1.0,
                "model_version": "tiny-router-v1",
                "latency_ms": 4.0,
                "calibrated": True,
            },
        )
    )
    router = _router()
    decision = router.score(SIMPLE)
    assert decision.selected_tier is Tier.FRONTIER
    assert decision.fallback is False
