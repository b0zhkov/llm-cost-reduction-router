"""HTTP client for the dedicated ONNX router-service with heuristic fallback."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

import httpx

from llm_router.observability.metrics import Metrics
from llm_router.routing.circuit_breaker import CircuitBreaker
from llm_router.routing.heuristic import HeuristicRouter, conversation_text
from llm_router.schemas import ChatMessage, RoutingDecision, Tier

logger = logging.getLogger("llm_router")


def _score_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/score"):
        return trimmed
    return f"{trimmed}/score"


class HttpOnnxRouter:
    """Call ``router-service`` ``POST /score`` and fall back to the heuristic."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_ms: int = 150,
        threshold: float = 0.65,
        fallback: HeuristicRouter | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        metrics: Metrics | None = None,
        variant: str = "v1",
        client: httpx.AsyncClient | None = None,
        sync_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_ms = timeout_ms
        self.timeout_seconds = timeout_ms / 1000.0
        self.threshold = threshold
        self.fallback = fallback or HeuristicRouter(threshold=threshold)
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self.metrics = metrics
        self.variant = variant
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=self.timeout_seconds)
        self._owns_sync_client = sync_client is None and client is None
        self._sync_client = sync_client

    def score(self, messages: Sequence[ChatMessage]) -> RoutingDecision:
        """Synchronous ``RouterProtocol`` path used by non-async callers."""

        if not self.circuit_breaker.allow_request():
            return self._fallback(messages, reason="circuit_open", started=time.perf_counter())
        started = time.perf_counter()
        client = self._sync_client or httpx.Client(timeout=self.timeout_seconds)
        owns = self._sync_client is None
        try:
            response = client.post(
                _score_url(self.base_url),
                json=self._payload(messages),
                timeout=self.timeout_seconds,
            )
            return self._decision_from_response(response, messages, started)
        except httpx.TimeoutException:
            return self._fail(messages, reason="timeout", started=started)
        except httpx.HTTPError:
            return self._fail(messages, reason="http_error", started=started)
        finally:
            if owns:
                client.close()

    async def ascore(
        self,
        messages: Sequence[ChatMessage],
        **_kwargs: Any,
    ) -> RoutingDecision:
        if not self.circuit_breaker.allow_request():
            return self._fallback(messages, reason="circuit_open", started=time.perf_counter())
        started = time.perf_counter()
        try:
            response = await self._client.post(
                _score_url(self.base_url),
                json=self._payload(messages),
                timeout=self.timeout_seconds,
            )
        except httpx.TimeoutException:
            return self._fail(messages, reason="timeout", started=started)
        except httpx.HTTPError:
            return self._fail(messages, reason="http_error", started=started)
        return self._decision_from_response(response, messages, started)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
        if self._owns_sync_client and self._sync_client is not None:
            self._sync_client.close()

    def _payload(self, messages: Sequence[ChatMessage]) -> dict[str, Any]:
        return {
            "messages": [message.model_dump(mode="json") for message in messages],
            "prompt": conversation_text(messages),
        }

    def _decision_from_response(
        self,
        response: httpx.Response,
        messages: Sequence[ChatMessage],
        started: float,
    ) -> RoutingDecision:
        if response.status_code == 503:
            return self._fail(messages, reason="unready", started=started)
        try:
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError):
            return self._fail(messages, reason="http_error", started=started)
        try:
            p_escalate = float(body["p_escalate"])
            model_version = str(body.get("model_version", self.variant))
            threshold = float(body.get("threshold", self.threshold))
        except (KeyError, TypeError, ValueError):
            return self._fail(messages, reason="invalid_response", started=started)

        p_escalate = min(1.0, max(0.0, p_escalate))
        p_local = 1.0 - p_escalate
        selected = Tier.LOCAL if p_local >= self.threshold else Tier.FRONTIER
        latency_ms = (time.perf_counter() - started) * 1000.0
        self.circuit_breaker.record_success()
        if self.metrics is not None:
            self.metrics.observe_router_service_latency(latency_ms)
        return RoutingDecision(
            local_confidence=p_local,
            calibrated_prob=p_local,
            selected_tier=selected,
            reason=(
                f"onnx {self.variant} p_escalate={p_escalate:.3f} "
                f"p_local={p_local:.3f} tau={self.threshold:.3f} "
                f"service_tau={threshold:.3f}"
            ),
            latency_ms=latency_ms,
            router_version=model_version,
            variant=self.variant,
            fallback=False,
            p_escalate=p_escalate,
        )

    def _fail(
        self,
        messages: Sequence[ChatMessage],
        *,
        reason: str,
        started: float,
    ) -> RoutingDecision:
        self.circuit_breaker.record_failure()
        logger.warning(
            "router-service %s failed (%s); falling back to heuristic",
            self.variant,
            reason,
        )
        return self._fallback(messages, reason=reason, started=started)

    def _fallback(
        self,
        messages: Sequence[ChatMessage],
        *,
        reason: str,
        started: float,
    ) -> RoutingDecision:
        decision = self.fallback.score(messages)
        latency_ms = (time.perf_counter() - started) * 1000.0
        if self.metrics is not None:
            self.metrics.record_router_fallback(reason)
            self.metrics.observe_router_service_latency(latency_ms)
        p_escalate = 1.0 - decision.calibrated_prob
        return decision.model_copy(
            update={
                "latency_ms": latency_ms,
                "variant": "heuristic",
                "fallback": True,
                "p_escalate": p_escalate,
                "reason": f"fallback:{reason}; {decision.reason}",
            }
        )
