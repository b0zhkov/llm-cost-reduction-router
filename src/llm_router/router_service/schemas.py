"""Request and response models for ``POST /score``."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_router.schemas import ChatMessage, Tier


class ScoreRequest(BaseModel):
    """Prompt payload accepted by the ONNX scorer."""

    model_config = ConfigDict(extra="allow")

    prompt: str | None = None
    messages: list[ChatMessage] | None = None
    system_prompt: str | None = None
    request_id: str | None = None
    metadata: dict[str, Any] | None = None

    @model_validator(mode="after")
    def require_text(self) -> ScoreRequest:
        if self.prompt and self.prompt.strip():
            return self
        if self.messages:
            return self
        if self.system_prompt and self.system_prompt.strip():
            return self
        raise ValueError("provide prompt, messages, or system_prompt")


class ScoreResponse(BaseModel):
    """Calibrated escalate score returned to the gateway."""

    p_escalate: float = Field(ge=0.0, le=1.0)
    tier: Tier
    threshold: float = Field(ge=0.0, le=1.0)
    temperature: float = Field(gt=0.0)
    model_version: str
    latency_ms: float = Field(ge=0.0)
    calibrated: bool


def conversation_text(payload: ScoreRequest) -> str:
    """Flatten system prompt, messages, and raw prompt into one encoder string."""

    parts: list[str] = []
    if payload.system_prompt:
        parts.append(payload.system_prompt)
    if payload.messages:
        for message in payload.messages:
            parts.append(_message_text(message))
    if payload.prompt:
        parts.append(payload.prompt)
    return "\n".join(part for part in parts if part)


def _message_text(message: ChatMessage) -> str:
    content = message.content
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    chunks: list[str] = []
    for item in content:
        text = item.get("text")
        if isinstance(text, str):
            chunks.append(text)
    return "\n".join(chunks)
