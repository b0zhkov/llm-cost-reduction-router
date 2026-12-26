"""Deterministic offline backend for demos and CI."""

from __future__ import annotations

import asyncio
import hashlib
import time

from llm_router.backends.base import BackendError
from llm_router.routing.heuristic import conversation_text
from llm_router.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionUsage,
    Tier,
)


class MockLLMBackend:
    """Return stable completions with realistic token usage and simulated latency."""

    def __init__(
        self,
        *,
        tier: Tier,
        model_name: str,
        latency_ms: float = 0.0,
        fail: bool = False,
    ) -> None:
        self.tier = tier
        self.model_name = model_name
        self.latency_ms = latency_ms
        self.fail = fail
        self.calls: list[ChatCompletionRequest] = []

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.calls.append(request)
        if self.latency_ms > 0:
            await asyncio.sleep(self.latency_ms / 1000.0)
        if self.fail:
            raise BackendError(f"mock {self.tier.value} backend failed")

        prompt = conversation_text(request.messages)
        digest = hashlib.sha256(f"{self.tier.value}:{prompt}".encode()).hexdigest()[:12]
        content = (
            f"[{self.tier.value}:{self.model_name}] "
            f"Deterministic mock completion {digest} for: {prompt[:240]}"
        )
        prompt_tokens = max(1, len(prompt.split()))
        completion_tokens = max(1, len(content.split()))
        model = request.model or self.model_name
        return ChatCompletionResponse(
            id=f"chatcmpl-mock-{self.tier.value}-{digest}",
            created=int(time.time()),
            model=model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    async def health(self) -> bool:
        return not self.fail

    async def aclose(self) -> None:
        return None
