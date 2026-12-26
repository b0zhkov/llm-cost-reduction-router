"""SHA-256 completion cache with Redis and in-memory implementations."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Protocol, runtime_checkable

from llm_router.config import Settings
from llm_router.schemas import ChatCompletionRequest, ChatMessage


@runtime_checkable
class CacheStore(Protocol):
    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, ttl_seconds: int) -> None: ...

    async def ping(self) -> bool: ...

    async def close(self) -> None: ...


def _normalize_content(content: str | list[dict[str, Any]] | None) -> Any:
    if content is None:
        return None
    if isinstance(content, str):
        return content.strip()
    return content


def _normalize_message(message: ChatMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "role": message.role,
        "content": _normalize_content(message.content),
    }
    if message.name:
        payload["name"] = message.name
    extras = message.model_extra or {}
    for key in sorted(extras):
        payload[key] = extras[key]
    return payload


def cache_key_for_request(request: ChatCompletionRequest) -> str:
    """Deterministic SHA-256 over normalized messages, model, and temperature."""

    material = {
        "messages": [_normalize_message(message) for message in request.messages],
        "model": request.model or "",
        "temperature": request.temperature,
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def request_is_cacheable(request: ChatCompletionRequest, settings: Settings) -> bool:
    """Cache only enabled, non-streaming, low-temperature requests."""

    if not settings.cache_enabled:
        return False
    if request.stream:
        return False
    temperature = 0.0 if request.temperature is None else request.temperature
    return temperature <= settings.cache_max_temperature


class InMemoryCacheStore:
    """Process-local fallback used when Redis is unset or unreachable."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[str, float | None]] = {}

    async def get(self, key: str) -> str | None:
        item = self._items.get(key)
        if item is None:
            return None
        value, expires_at = item
        if expires_at is not None and time.monotonic() >= expires_at:
            self._items.pop(key, None)
            return None
        return value

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        expires_at = time.monotonic() + ttl_seconds if ttl_seconds > 0 else None
        self._items[key] = (value, expires_at)

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        self._items.clear()


class RedisCacheStore:
    """Async Redis cache. Values are UTF-8 JSON envelopes."""

    def __init__(self, url: str) -> None:
        from redis.asyncio import Redis

        self._client: Redis[str] = Redis.from_url(url, decode_responses=True)

    async def get(self, key: str) -> str | None:
        value = await self._client.get(key)
        if value is None:
            return None
        return value

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        await self._client.set(key, value, ex=ttl_seconds)

    async def ping(self) -> bool:
        result = await self._client.ping()
        return bool(result)

    async def close(self) -> None:
        close = getattr(self._client, "aclose", None)
        if close is not None:
            await close()
        else:
            await self._client.close()


async def build_cache_store(settings: Settings) -> CacheStore:
    """Prefer Redis when configured; fall back to memory if the ping fails."""

    if not settings.redis_url:
        return InMemoryCacheStore()
    store = RedisCacheStore(settings.redis_url)
    try:
        if await store.ping():
            return store
    except Exception:
        await store.close()
    return InMemoryCacheStore()
