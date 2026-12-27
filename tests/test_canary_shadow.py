"""Canary split ratios and async shadow agreement metrics."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import pytest

from llm_router.observability.metrics import Metrics
from llm_router.routing.canary import CanaryShadowRouter, select_canary_variant
from llm_router.schemas import ChatMessage, RoutingDecision, Tier

MESSAGES = [ChatMessage(role="user", content="Say hello in one short sentence.")]


class _FixedRouter:
    def __init__(self, *, prob: float, tier: Tier, variant: str, fallback: bool = False) -> None:
        self.prob = prob
        self.tier = tier
        self.variant = variant
        self.fallback = fallback
        self.calls = 0

    def score(self, messages: Sequence[ChatMessage]) -> RoutingDecision:
        self.calls += 1
        return self._decision()

    async def ascore(self, messages: Sequence[ChatMessage], **_kwargs: object) -> RoutingDecision:
        self.calls += 1
        return self._decision()

    def _decision(self) -> RoutingDecision:
        return RoutingDecision(
            local_confidence=self.prob,
            calibrated_prob=self.prob,
            selected_tier=self.tier,
            reason=self.variant,
            latency_ms=1.0,
            router_version=self.variant,
            variant=self.variant,
            fallback=self.fallback,
            p_escalate=1.0 - self.prob,
        )


def test_hash_split_is_deterministic_and_near_weight() -> None:
    weight = 0.25
    picks = [
        select_canary_variant(identity=f"req-{index}", weight=weight, use_hash=True)
        for index in range(400)
    ]
    assert picks == [
        select_canary_variant(identity=f"req-{index}", weight=weight, use_hash=True)
        for index in range(400)
    ]
    ratio = picks.count("v2") / len(picks)
    assert 0.15 <= ratio <= 0.35
    assert select_canary_variant(identity="x", weight=0.0) == "v1"
    assert select_canary_variant(identity="x", weight=1.0) == "v2"


@pytest.mark.asyncio
async def test_canary_weight_one_always_uses_candidate() -> None:
    primary = _FixedRouter(prob=0.9, tier=Tier.LOCAL, variant="v1")
    candidate = _FixedRouter(prob=0.2, tier=Tier.FRONTIER, variant="v2")
    metrics = Metrics()
    router = CanaryShadowRouter(
        primary=primary,
        candidate=candidate,
        canary_weight=1.0,
        metrics=metrics,
    )
    decision = await router.ascore(MESSAGES)
    assert decision.variant == "v2"
    assert candidate.calls == 1
    assert primary.calls == 0
    assert 'router_canary_requests_total{variant="v2"}' in metrics.render().decode()


@pytest.mark.asyncio
async def test_shadow_records_agreement_without_changing_primary() -> None:
    primary = _FixedRouter(prob=0.9, tier=Tier.LOCAL, variant="v1")
    candidate = _FixedRouter(prob=0.8, tier=Tier.LOCAL, variant="v2")
    metrics = Metrics()
    router = CanaryShadowRouter(
        primary=primary,
        candidate=candidate,
        canary_weight=0.0,
        shadow_enabled=True,
        metrics=metrics,
    )
    decision = await router.ascore(MESSAGES)
    await asyncio.sleep(0.05)
    await router.aclose()
    assert decision.variant == "v1"
    assert primary.calls == 1
    assert candidate.calls == 1
    rendered = metrics.render().decode()
    assert 'router_shadow_comparisons_total{outcome="agree"}' in rendered
    assert "router_shadow_score_delta" in rendered


@pytest.mark.asyncio
async def test_shadow_records_disagreement_and_error() -> None:
    primary = _FixedRouter(prob=0.9, tier=Tier.LOCAL, variant="v1")
    disagree = _FixedRouter(prob=0.1, tier=Tier.FRONTIER, variant="v2")
    metrics = Metrics()
    router = CanaryShadowRouter(
        primary=primary,
        candidate=disagree,
        shadow_enabled=True,
        metrics=metrics,
    )
    await router.ascore(MESSAGES)
    await asyncio.sleep(0.05)
    assert 'router_shadow_comparisons_total{outcome="disagree"}' in metrics.render().decode()
    await router.aclose()

    failing = _FixedRouter(prob=0.1, tier=Tier.FRONTIER, variant="v2", fallback=True)
    error_metrics = Metrics()
    error_router = CanaryShadowRouter(
        primary=primary,
        candidate=failing,
        shadow_enabled=True,
        metrics=error_metrics,
    )
    await error_router.ascore(MESSAGES)
    await asyncio.sleep(0.05)
    await error_router.aclose()
    assert 'router_shadow_comparisons_total{outcome="error"}' in error_metrics.render().decode()
