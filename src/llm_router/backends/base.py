"""Backend protocol for local and frontier Chat Completions servers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from llm_router.schemas import ChatCompletionRequest, ChatCompletionResponse, Tier


class BackendError(RuntimeError):
    """Raised when an upstream backend fails or times out."""


@runtime_checkable
class LLMBackend(Protocol):
    tier: Tier

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse: ...

    def stream(self, request: ChatCompletionRequest) -> AsyncIterator[bytes]: ...

    async def health(self) -> bool: ...

    async def aclose(self) -> None: ...
