"""Runtime settings for the ONNX router-service process."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RouterServiceSettings(BaseSettings):
    """Process configuration. Artifact paths come from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "llm-router-scorer"
    log_level: str = "INFO"
    router_host: str = "0.0.0.0"
    router_port: int = 8001

    router_model_dir: Path = Path("models/tiny-router")
    router_model_path: Path | None = None
    router_metadata_path: Path | None = None
    router_auto_bootstrap: bool = False
    router_bootstrap_epochs: int = Field(default=12, ge=1, le=64)
    router_bootstrap_seed: int = 13

    router_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    router_model_version: str | None = None

    @field_validator("router_model_path", "router_metadata_path", mode="before")
    @classmethod
    def empty_path_is_none(cls, value: object) -> object:
        if value == "":
            return None
        return value

    def resolved_model_path(self) -> Path:
        if self.router_model_path is not None:
            return self.router_model_path
        return self.router_model_dir / "router.onnx"

    def resolved_metadata_path(self) -> Path:
        if self.router_metadata_path is not None:
            return self.router_metadata_path
        return self.resolved_model_path().with_name("router_metadata.json")


@lru_cache(maxsize=1)
def get_router_service_settings() -> RouterServiceSettings:
    return RouterServiceSettings()
