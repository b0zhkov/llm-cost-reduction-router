"""Runtime settings loaded from the environment."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class BackendMode(StrEnum):
    """How the gateway talks to upstream models."""

    MOCK = "mock"
    HTTP = "http"


class Settings(BaseSettings):
    """Process configuration. Secrets come from the environment, never from code."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "llm-cost-reduction-router"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000

    backend_mode: BackendMode = BackendMode.MOCK
    local_llm_base_url: str = "http://127.0.0.1:8080/v1"
    frontier_llm_base_url: str = "https://api.openai.com/v1"
    frontier_api_key: str = ""
    local_api_key: str = ""
    local_model_name: str = "local-llama"
    frontier_model_name: str = "gpt-4o-mini"

    upstream_timeout_seconds: float = Field(default=120.0, ge=1.0, le=900.0)
    # None means "not explicitly set": serving loads optimal_tau from metadata.
    router_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    router_version: str = "heuristic-v0"
    router_service_url: str | None = None
    router_model_dir: Path = Path("models/tiny-router")
    router_metadata_path: Path | None = None
    router_timeout_ms: int = Field(default=150, ge=10, le=10_000)
    router_canary_url: str | None = None
    router_canary_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    router_shadow_enabled: bool = False
    router_canary_hash: bool = True

    redis_url: str | None = None
    cache_enabled: bool = True
    cache_ttl_seconds: int = Field(default=3600, ge=1)
    cache_max_temperature: float = Field(default=0.0, ge=0.0)

    local_input_price_per_1m: float = Field(default=0.05, ge=0.0)
    local_output_price_per_1m: float = Field(default=0.08, ge=0.0)
    frontier_input_price_per_1m: float = Field(default=0.15, ge=0.0)
    frontier_output_price_per_1m: float = Field(default=0.60, ge=0.0)

    circuit_breaker_failure_threshold: int = Field(default=3, ge=1)
    circuit_breaker_recovery_timeout_seconds: float = Field(default=30.0, ge=0.1)
    circuit_breaker_half_open_success_threshold: int = Field(default=1, ge=1)

    mock_local_latency_ms: float = Field(default=8.0, ge=0.0)
    mock_frontier_latency_ms: float = Field(default=20.0, ge=0.0)

    @field_validator(
        "redis_url",
        "router_service_url",
        "router_canary_url",
        "router_metadata_path",
        "router_threshold",
        mode="before",
    )
    @classmethod
    def empty_optional_str_is_none(cls, value: object) -> object:
        if value == "":
            return None
        return value

    def resolved_metadata_path(self) -> Path:
        if self.router_metadata_path is not None:
            return self.router_metadata_path
        return self.router_model_dir / "router_metadata.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
