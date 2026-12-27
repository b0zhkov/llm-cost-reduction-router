"""Prometheus counters, histograms, and gauges for routing and cost."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from llm_router.routing.circuit_breaker import CircuitState
from llm_router.schemas import Tier

_STATE_VALUE = {
    CircuitState.CLOSED: 0.0,
    CircuitState.HALF_OPEN: 1.0,
    CircuitState.OPEN: 2.0,
}


class Metrics:
    """Per-process metrics registry so tests do not collide on the global default."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.requests = Counter(
            "llm_router_requests_total",
            "Chat completion requests by selected tier and outcome.",
            labelnames=("tier", "outcome"),
            registry=self.registry,
        )
        self.decision_latency = Histogram(
            "llm_router_decision_latency_seconds",
            "Router scoring latency in seconds.",
            registry=self.registry,
        )
        self.upstream_latency = Histogram(
            "llm_router_upstream_latency_seconds",
            "Upstream backend latency in seconds.",
            labelnames=("tier",),
            registry=self.registry,
        )
        self.request_latency = Histogram(
            "llm_router_request_latency_seconds",
            "End-to-end gateway Chat Completions latency in seconds.",
            buckets=(
                0.01,
                0.025,
                0.05,
                0.1,
                0.25,
                0.5,
                1.0,
                2.5,
                5.0,
                10.0,
                30.0,
                60.0,
                120.0,
                300.0,
                900.0,
            ),
            registry=self.registry,
        )
        self.cache_hits = Counter(
            "llm_router_cache_hits_total",
            "Completion cache hits.",
            registry=self.registry,
        )
        self.cache_misses = Counter(
            "llm_router_cache_misses_total",
            "Completion cache misses.",
            registry=self.registry,
        )
        self.circuit_state = Gauge(
            "llm_router_circuit_breaker_state",
            "Local-tier circuit breaker state (0=closed, 1=half_open, 2=open).",
            registry=self.registry,
        )
        self.estimated_savings = Counter(
            "llm_router_estimated_savings_usd_total",
            "Estimated USD saved versus an always-frontier baseline.",
            registry=self.registry,
        )
        self.estimated_cost = Counter(
            "llm_router_estimated_cost_usd_total",
            "Estimated USD spent on the served tier.",
            registry=self.registry,
        )
        self.canary_requests = Counter(
            "router_canary_requests_total",
            "Canary routing decisions by model variant.",
            labelnames=("variant",),
            registry=self.registry,
        )
        self.shadow_comparisons = Counter(
            "router_shadow_comparisons_total",
            "Shadow v1-vs-v2 comparisons by outcome.",
            labelnames=("outcome",),
            registry=self.registry,
        )
        self.shadow_score_delta = Histogram(
            "router_shadow_score_delta",
            "Absolute calibrated score delta between primary and shadow routers.",
            buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0),
            registry=self.registry,
        )
        self.router_service_fallback = Counter(
            "router_service_fallback_total",
            "Gateway fallbacks from router-service to the heuristic router.",
            labelnames=("reason",),
            registry=self.registry,
        )
        self.router_service_latency = Histogram(
            "router_service_latency_seconds",
            "Gateway-observed router-service scoring latency in seconds.",
            registry=self.registry,
        )
        self.ttft = Histogram(
            "llm_router_ttft_seconds",
            "Time to first streamed token in seconds.",
            labelnames=("tier", "model"),
            buckets=(
                0.01,
                0.025,
                0.05,
                0.1,
                0.25,
                0.5,
                1.0,
                2.5,
                5.0,
                10.0,
                30.0,
                60.0,
                120.0,
            ),
            registry=self.registry,
        )
        self.stream_duration = Histogram(
            "llm_router_stream_duration_seconds",
            "Total Chat Completions stream duration in seconds.",
            labelnames=("tier", "model"),
            buckets=(
                0.01,
                0.025,
                0.05,
                0.1,
                0.25,
                0.5,
                1.0,
                2.5,
                5.0,
                10.0,
                30.0,
                60.0,
                120.0,
                300.0,
                900.0,
            ),
            registry=self.registry,
        )
        self.stream_errors = Counter(
            "llm_router_stream_errors_total",
            "Streaming Chat Completions that failed before a clean [DONE].",
            labelnames=("tier", "model"),
            registry=self.registry,
        )
        self.circuit_state.set(_STATE_VALUE[CircuitState.CLOSED])

    def observe_decision(self, latency_ms: float) -> None:
        self.decision_latency.observe(max(latency_ms, 0.0) / 1000.0)

    def observe_upstream(self, tier: Tier, latency_seconds: float) -> None:
        self.upstream_latency.labels(tier=tier.value).observe(max(latency_seconds, 0.0))

    def observe_request(self, latency_seconds: float) -> None:
        self.request_latency.observe(max(latency_seconds, 0.0))

    def record_request(self, tier: Tier, outcome: str) -> None:
        self.requests.labels(tier=tier.value, outcome=outcome).inc()

    def record_cache(self, *, hit: bool) -> None:
        if hit:
            self.cache_hits.inc()
        else:
            self.cache_misses.inc()

    def set_circuit_state(self, state: CircuitState) -> None:
        self.circuit_state.set(_STATE_VALUE[state])

    def add_savings(self, usd: float) -> None:
        if usd > 0:
            self.estimated_savings.inc(usd)

    def add_cost(self, usd: float) -> None:
        if usd > 0:
            self.estimated_cost.inc(usd)

    def record_canary(self, variant: str) -> None:
        self.canary_requests.labels(variant=variant).inc()

    def record_shadow(self, *, outcome: str, score_delta: float | None) -> None:
        self.shadow_comparisons.labels(outcome=outcome).inc()
        if score_delta is not None:
            self.shadow_score_delta.observe(max(score_delta, 0.0))

    def record_router_fallback(self, reason: str) -> None:
        self.router_service_fallback.labels(reason=reason).inc()

    def observe_router_service_latency(self, latency_ms: float) -> None:
        self.router_service_latency.observe(max(latency_ms, 0.0) / 1000.0)

    def observe_ttft(self, tier: Tier, model: str, latency_seconds: float) -> None:
        self.ttft.labels(tier=tier.value, model=model).observe(max(latency_seconds, 0.0))

    def observe_stream_duration(self, tier: Tier, model: str, latency_seconds: float) -> None:
        self.stream_duration.labels(tier=tier.value, model=model).observe(max(latency_seconds, 0.0))

    def record_stream_error(self, tier: Tier, model: str) -> None:
        self.stream_errors.labels(tier=tier.value, model=model).inc()

    def render(self) -> bytes:
        return generate_latest(self.registry)
