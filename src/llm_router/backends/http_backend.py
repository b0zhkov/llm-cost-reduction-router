"""httpx client for any OpenAI-compatible Chat Completions server."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx

from llm_router.backends.base import BackendError
from llm_router.schemas import ChatCompletionRequest, ChatCompletionResponse, Tier


def _completions_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    return f"{trimmed}/chat/completions"


class OpenAICompatibleBackend:
    """Forward Chat Completions, including unknown llama.cpp fields."""

    def __init__(
        self,
        *,
        tier: Tier,
        base_url: str,
        api_key: str = "",
        timeout_seconds: float = 120.0,
        default_model: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.tier = tier
        self.base_url = base_url
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.default_model = default_model
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        payload = request.upstream_payload()
        if not payload.get("model") and self.default_model:
            payload["model"] = self.default_model
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            response = await self._client.post(
                _completions_url(self.base_url),
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            body: dict[str, Any] = response.json()
        except httpx.TimeoutException as exc:
            raise BackendError(f"{self.tier.value} backend timed out") from exc
        except httpx.HTTPError as exc:
            raise BackendError(f"{self.tier.value} backend request failed: {exc}") from exc
        except ValueError as exc:
            raise BackendError(f"{self.tier.value} backend returned invalid JSON") from exc
        try:
            return ChatCompletionResponse.model_validate(body)
        except Exception as exc:
            raise BackendError(f"{self.tier.value} backend returned an invalid completion") from exc

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[bytes]:
        payload = request.upstream_payload()
        payload["stream"] = True
        if not payload.get("model") and self.default_model:
            payload["model"] = self.default_model
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            async with self._client.stream(
                "POST",
                _completions_url(self.base_url),
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            ) as response:
                if response.status_code >= 400:
                    detail = (await response.aread()).decode("utf-8", errors="replace")[:500]
                    raise BackendError(
                        f"{self.tier.value} backend stream failed: "
                        f"HTTP {response.status_code} {detail}"
                    )
                async for chunk in response.aiter_bytes():
                    if chunk:
                        yield chunk
        except BackendError:
            raise
        except httpx.TimeoutException as exc:
            raise BackendError(f"{self.tier.value} backend timed out") from exc
        except httpx.HTTPError as exc:
            raise BackendError(f"{self.tier.value} backend stream failed: {exc}") from exc

    async def health(self) -> bool:
        return True

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
