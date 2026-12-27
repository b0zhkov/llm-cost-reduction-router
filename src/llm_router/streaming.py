"""OpenAI-compatible SSE helpers for Chat Completions streaming."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable
from typing import Any

SSE_DONE = b"data: [DONE]\n\n"
SSE_MEDIA_TYPE = "text/event-stream"


def format_sse(payload: dict[str, Any] | str) -> bytes:
    """Encode one OpenAI SSE event, including the trailing blank line."""

    if payload == "[DONE]":
        return SSE_DONE
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def split_sse_buffer(buffer: str) -> tuple[list[str], str]:
    """Split complete SSE events from a decode buffer.

    Returns ``(events, remainder)`` where each event is the concatenated
    ``data:`` payload (without the ``data:`` prefix).
    """

    events: list[str] = []
    while True:
        separator = buffer.find("\n\n")
        if separator < 0:
            return events, buffer
        raw_event = buffer[:separator]
        buffer = buffer[separator + 2 :]
        data_lines: list[str] = []
        for line in raw_event.splitlines():
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if data_lines:
            events.append("\n".join(data_lines))


def event_has_token(data: str) -> bool:
    """Return True when an SSE payload carries a first content/tool token."""

    stripped = data.strip()
    if not stripped or stripped == "[DONE]":
        return False
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return True
    if not isinstance(payload, dict):
        return False
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    first = choices[0]
    if not isinstance(first, dict):
        return False
    delta = first.get("delta")
    if isinstance(delta, dict):
        content = delta.get("content")
        if isinstance(content, str) and content:
            return True
        if delta.get("tool_calls"):
            return True
    text = first.get("text")
    return isinstance(text, str) and bool(text)


def extract_delta_text(data: str) -> str:
    """Return assistant text from a chunk, or empty if none is present."""

    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return ""
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    delta = first.get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("content"), str):
        return str(delta["content"])
    message = first.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return str(message["content"])
    return ""


def extract_usage(data: str) -> dict[str, int] | None:
    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    try:
        prompt = int(usage.get("prompt_tokens", 0))
        completion = int(usage.get("completion_tokens", 0))
        total = int(usage.get("total_tokens", prompt + completion))
    except (TypeError, ValueError):
        return None
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


async def iterate_sse_bytes(chunks: AsyncIterator[bytes]) -> AsyncIterator[tuple[bytes, list[str]]]:
    """Yield raw chunks plus any newly completed SSE data payloads."""

    buffer = ""
    async for raw in chunks:
        buffer += raw.decode("utf-8", errors="replace")
        events, buffer = split_sse_buffer(buffer)
        yield raw, events
    if buffer.strip():
        events, _ = split_sse_buffer(buffer + "\n\n")
        if events:
            yield b"", events


def mock_completion_chunks(
    *,
    completion_id: str,
    created: int,
    model: str,
    content: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> Iterable[bytes]:
    """Build a deterministic OpenAI-style SSE sequence for the mock backend."""

    yield format_sse(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        }
    )
    pieces = _split_content(content)
    for piece in pieces:
        yield format_sse(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": piece},
                        "finish_reason": None,
                    }
                ],
            }
        )
    yield format_sse(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    )
    yield SSE_DONE


def _split_content(content: str) -> list[str]:
    if not content:
        return [""]
    midpoint = max(1, len(content) // 2)
    if midpoint >= len(content):
        return [content]
    return [content[:midpoint], content[midpoint:]]
