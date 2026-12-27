"""Helpers for sync and async ``RouterProtocol`` implementations."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

from llm_router.routing.base import RouterProtocol
from llm_router.schemas import ChatMessage, RoutingDecision


async def score_messages(
    router: RouterProtocol,
    messages: Sequence[ChatMessage],
    **kwargs: Any,
) -> RoutingDecision:
    """Await ``ascore`` when the router is async; otherwise call ``score``."""

    ascore = getattr(router, "ascore", None)
    if callable(ascore):
        result = ascore(messages, **kwargs)
        if inspect.isawaitable(result):
            decision = await result
            if not isinstance(decision, RoutingDecision):
                raise TypeError("ascore must return a RoutingDecision")
            return decision
    return router.score(messages)


async def close_router(router: RouterProtocol) -> None:
    closer = getattr(router, "aclose", None)
    if callable(closer):
        result = closer()
        if inspect.isawaitable(result):
            await result
