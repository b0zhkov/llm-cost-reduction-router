"""Prometheus metrics for the ONNX router-service."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


class RouterServiceMetrics:
    """Per-process registry so tests do not collide on the global default."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.requests = Counter(
            "router_service_requests_total",
            "Score requests by outcome.",
            labelnames=("outcome",),
            registry=self.registry,
        )
        self.latency = Histogram(
            "router_service_score_latency_seconds",
            "ONNX score latency in seconds.",
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
            registry=self.registry,
        )
        self.score_distribution = Histogram(
            "router_service_p_escalate",
            "Distribution of calibrated escalate probabilities.",
            buckets=(0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0),
            registry=self.registry,
        )
        self.model_version = Gauge(
            "router_service_model_version_info",
            "Loaded router model version (value is always 1).",
            labelnames=("model_version",),
            registry=self.registry,
        )
        self.ready = Gauge(
            "router_service_ready",
            "1 when the ONNX session is loaded.",
            registry=self.registry,
        )
        self.ready.set(0.0)

    def record_request(self, outcome: str) -> None:
        self.requests.labels(outcome=outcome).inc()

    def observe_score(self, *, latency_ms: float, p_escalate: float) -> None:
        self.latency.observe(max(latency_ms, 0.0) / 1000.0)
        self.score_distribution.observe(min(1.0, max(0.0, p_escalate)))

    def set_model_version(self, model_version: str) -> None:
        self.model_version.labels(model_version=model_version).set(1.0)

    def set_ready(self, ready: bool) -> None:
        self.ready.set(1.0 if ready else 0.0)

    def render(self) -> bytes:
        return generate_latest(self.registry)
