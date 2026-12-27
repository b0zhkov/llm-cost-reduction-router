"""OpenAI-compatible request/response models and routing contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Tier(StrEnum):
    """Serving tier selected for a completion."""

    LOCAL = "local"
    FRONTIER = "frontier"


class ChatMessage(BaseModel):
    """A single Chat Completions message. Extra provider fields are preserved."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI Chat Completions request.

    ``extra="allow"`` keeps llama.cpp fields from ``ai_sanitizator-main``
    (``chat_template_kwargs``, ``n``, ``min_p``, and similar) intact.
    """

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage]
    temperature: float | None = None
    top_p: float | None = None
    n: int | None = None
    stream: bool | None = None
    stop: str | list[str] | None = None
    max_tokens: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    user: str | None = None
    seed: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None

    def upstream_payload(self) -> dict[str, Any]:
        """Serialize known and unknown fields for an upstream Chat Completions call."""

        return self.model_dump(mode="json", exclude_none=True)


class ChatCompletionChoice(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: int = 0
    message: ChatMessage
    finish_reason: str | None = "stop"
    logprobs: Any | None = None


class CompletionUsage(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible Chat Completions response."""

    model_config = ConfigDict(extra="allow")

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: CompletionUsage | None = None
    system_fingerprint: str | None = None


class RoutingDecision(BaseModel):
    """Router output consumed by the gateway and recorded in metrics."""

    local_confidence: float = Field(ge=0.0, le=1.0)
    calibrated_prob: float = Field(ge=0.0, le=1.0)
    selected_tier: Tier
    reason: str
    latency_ms: float = Field(ge=0.0)
    router_version: str
    variant: str = "heuristic"
    fallback: bool = False
    p_escalate: float | None = Field(default=None, ge=0.0, le=1.0)


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str = "llm-cost-reduction-router"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class HealthStatus(BaseModel):
    status: str
