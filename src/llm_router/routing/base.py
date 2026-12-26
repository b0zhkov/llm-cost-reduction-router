"""Router interface shared by the Phase 0 heuristic and the Phase 1 ONNX model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from llm_router.schemas import ChatMessage, RoutingDecision


@runtime_checkable
class RouterProtocol(Protocol):
    """Score a conversation and propose a serving tier."""

    def score(self, messages: Sequence[ChatMessage]) -> RoutingDecision:
        """Return local confidence, calibrated probability, and a proposed tier."""
        ...
