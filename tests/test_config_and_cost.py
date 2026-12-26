"""Settings validation and savings estimates."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm_router.config import Settings
from llm_router.cost import estimate_savings_usd
from llm_router.schemas import CompletionUsage, Tier


def test_upstream_timeout_accepts_long_sanitizer_rewrites() -> None:
    settings = Settings(upstream_timeout_seconds=900.0)
    assert settings.upstream_timeout_seconds == 900.0


def test_upstream_timeout_rejects_values_above_900() -> None:
    with pytest.raises(ValidationError):
        Settings(upstream_timeout_seconds=901.0)


def test_empty_redis_url_becomes_none() -> None:
    settings = Settings(redis_url="")
    assert settings.redis_url is None


def test_local_tier_reports_positive_savings_versus_frontier() -> None:
    settings = Settings(
        local_input_price_per_1m=0.05,
        local_output_price_per_1m=0.08,
        frontier_input_price_per_1m=0.15,
        frontier_output_price_per_1m=0.60,
    )
    usage = CompletionUsage(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000)
    savings = estimate_savings_usd(usage, Tier.LOCAL, settings)
    assert savings > 0.0
    assert estimate_savings_usd(usage, Tier.FRONTIER, settings) == 0.0
