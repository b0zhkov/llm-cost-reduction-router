"""Canary traffic split and non-blocking shadow comparison for router v1 vs v2."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random
from collections.abc import Sequence
from typing import Any

from llm_router.observability.metrics import Metrics
from llm_router.routing.heuristic import conversation_text
from llm_router.routing.scoring import close_router, score_messages
from llm_router.schemas import ChatMessage, RoutingDecision

logger = logging.getLogger("llm_router")


def conversation_identity(messages: Sequence[ChatMessage], request_id: str | None = None) -> str:
    if request_id:
        return request_id
    return hashlib.sha256(conversation_text(messages).encode("utf-8")).hexdigest()


def select_canary_variant(
    *,
    identity: str,
    weight: float,
    use_hash: bool = True,
    rng: random.Random | None = None,
) -> str:
    """Return ``v2`` with probability ``weight``, else ``v1``."""

    if weight <= 0.0:
        return "v1"
    if weight >= 1.0:
        return "v2"
    if use_hash:
        digest = hashlib.sha256(identity.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") / float(2**64)
        return "v2" if bucket < weight else "v1"
    draw = (rng or random.Random()).random()
    return "v2" if draw < weight else "v1"


class CanaryShadowRouter:
    """Split live traffic to a canary and optionally shadow-score v2."""

    def __init__(
        self,
        *,
        primary: Any,
        candidate: Any | None = None,
        canary_weight: float = 0.0,
        shadow_enabled: bool = False,
        use_hash: bool = True,
        metrics: Metrics | None = None,
        rng: random.Random | None = None,
    ) -> None:
        if not 0.0 <= canary_weight <= 1.0:
            raise ValueError("canary_weight must be in [0, 1]")
        self.primary = primary
        self.candidate = candidate
        self.canary_weight = canary_weight
        self.shadow_enabled = shadow_enabled
        self.use_hash = use_hash
        self.metrics = metrics
        self.rng = rng
        self._shadow_tasks: set[asyncio.Task[None]] = set()

    def score(self, messages: Sequence[ChatMessage]) -> RoutingDecision:
        identity = conversation_identity(messages)
        variant = self._choose_variant(identity)
        router = self._router_for(variant)
        decision = router.score(messages)
        if not isinstance(decision, RoutingDecision):
            raise TypeError("router.score must return a RoutingDecision")
        self._record_canary(variant)
        updated = decision.model_copy(update={"variant": decision.variant or variant})
        return updated

    async def ascore(
        self,
        messages: Sequence[ChatMessage],
        **kwargs: Any,
    ) -> RoutingDecision:
        request_id = kwargs.get("request_id")
        identity = conversation_identity(
            messages, request_id=str(request_id) if request_id else None
        )
        variant = self._choose_variant(identity)
        router = self._router_for(variant)
        decision = await score_messages(router, messages, **kwargs)
        self._record_canary(variant)
        if self.shadow_enabled and self.candidate is not None and variant == "v1":
            task = asyncio.create_task(self._shadow_compare(messages, decision, kwargs))
            self._shadow_tasks.add(task)
            task.add_done_callback(self._shadow_tasks.discard)
        updated = decision.model_copy(update={"variant": decision.variant or variant})
        return updated

    async def aclose(self) -> None:
        pending = list(self._shadow_tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await close_router(self.primary)
        if self.candidate is not None:
            await close_router(self.candidate)

    def _choose_variant(self, identity: str) -> str:
        if self.candidate is None:
            return "v1"
        return select_canary_variant(
            identity=identity,
            weight=self.canary_weight,
            use_hash=self.use_hash,
            rng=self.rng,
        )

    def _router_for(self, variant: str) -> Any:
        if variant == "v2" and self.candidate is not None:
            return self.candidate
        return self.primary

    def _record_canary(self, variant: str) -> None:
        if self.metrics is not None:
            self.metrics.record_canary(variant)

    async def _shadow_compare(
        self,
        messages: Sequence[ChatMessage],
        primary: RoutingDecision,
        kwargs: dict[str, Any],
    ) -> None:
        if self.candidate is None:
            return
        try:
            shadow = await score_messages(self.candidate, messages, **kwargs)
        except Exception:
            logger.warning("shadow router-service call failed", exc_info=True)
            if self.metrics is not None:
                self.metrics.record_shadow(outcome="error", score_delta=None)
            return
        if shadow.fallback:
            if self.metrics is not None:
                self.metrics.record_shadow(outcome="error", score_delta=None)
            return
        delta = abs(primary.calibrated_prob - shadow.calibrated_prob)
        outcome = "agree" if primary.selected_tier is shadow.selected_tier else "disagree"
        if self.metrics is not None:
            self.metrics.record_shadow(outcome=outcome, score_delta=delta)
