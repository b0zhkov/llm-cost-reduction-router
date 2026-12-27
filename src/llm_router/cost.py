"""Token-cost estimates used for savings headers and Prometheus counters."""

from __future__ import annotations

from llm_router.config import Settings
from llm_router.routing.heuristic import conversation_text
from llm_router.schemas import ChatCompletionRequest, ChatCompletionResponse, CompletionUsage, Tier


def usage_from_stream_text(
    request: ChatCompletionRequest,
    completion: str,
    usage: dict[str, int] | None = None,
) -> CompletionUsage:
    if usage is not None:
        return CompletionUsage(
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            total_tokens=int(usage.get("total_tokens", 0)),
        )
    prompt_tokens = max(1, len(conversation_text(request.messages).split()))
    completion_tokens = max(1, len(completion.split())) if completion else 1
    return CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def usage_from_response(
    request: ChatCompletionRequest, response: ChatCompletionResponse
) -> CompletionUsage:
    if response.usage is not None:
        return response.usage
    prompt_tokens = max(1, len(conversation_text(request.messages).split()))
    completion = ""
    if response.choices and isinstance(response.choices[0].message.content, str):
        completion = response.choices[0].message.content
    completion_tokens = max(1, len(completion.split()))
    return CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def estimate_cost_usd(usage: CompletionUsage, *, input_price: float, output_price: float) -> float:
    return (usage.prompt_tokens / 1_000_000.0) * input_price + (
        usage.completion_tokens / 1_000_000.0
    ) * output_price


def estimate_tier_cost(usage: CompletionUsage, tier: Tier, settings: Settings) -> float:
    if tier is Tier.LOCAL:
        return estimate_cost_usd(
            usage,
            input_price=settings.local_input_price_per_1m,
            output_price=settings.local_output_price_per_1m,
        )
    return estimate_cost_usd(
        usage,
        input_price=settings.frontier_input_price_per_1m,
        output_price=settings.frontier_output_price_per_1m,
    )


def estimate_savings_usd(usage: CompletionUsage, served_tier: Tier, settings: Settings) -> float:
    frontier_cost = estimate_tier_cost(usage, Tier.FRONTIER, settings)
    actual_cost = estimate_tier_cost(usage, served_tier, settings)
    return max(0.0, frontier_cost - actual_cost)
