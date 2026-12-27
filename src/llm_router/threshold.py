"""Resolve the serving Pareto threshold from metadata or an explicit override."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("llm_router")

HEURISTIC_DEFAULT_TAU = 0.65
DEFAULT_QUALITY_RETENTION_TARGET = 0.95


def load_optimal_tau_from_metadata(path: str | Path) -> float | None:
    """Return ``optimal_tau`` / ``threshold`` from ``router_metadata.json``."""

    metadata_path = Path(path)
    if not metadata_path.is_file():
        return None
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("could not read router metadata at %s", metadata_path)
        return None
    if not isinstance(payload, dict):
        return None
    return _tau_from_mapping(payload)


def load_quality_retention_target(path: str | Path) -> float | None:
    """Return the quality-retention target stored next to ``optimal_tau``."""

    metadata_path = Path(path)
    if not metadata_path.is_file():
        return None
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    raw = payload.get("quality_retention_target", payload.get("min_quality_retention"))
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value > 1.0:
        value = value / 100.0
    if 0.0 < value <= 1.0:
        return value
    return None


def resolve_router_threshold(
    explicit: float | None,
    *,
    metadata_path: str | Path | None = None,
    service_tau: float | None = None,
    fallback: float = HEURISTIC_DEFAULT_TAU,
) -> float:
    """Pick the serving tau.

    Precedence:
    1. Explicit ``ROUTER_THRESHOLD`` / constructor override
    2. ``optimal_tau`` from ``router_metadata.json``
    3. Threshold advertised by ``router-service``
    4. Heuristic default ``0.65``
    """

    if explicit is not None:
        return _validate_tau(explicit)
    if metadata_path is not None:
        loaded = load_optimal_tau_from_metadata(metadata_path)
        if loaded is not None:
            return loaded
    if service_tau is not None:
        return _validate_tau(service_tau)
    return _validate_tau(fallback)


def serving_tau_fields(
    optimal_tau: float,
    *,
    quality_retention_target: float = DEFAULT_QUALITY_RETENTION_TARGET,
) -> dict[str, float]:
    """Metadata keys written by training and consumed by serving."""

    tau = _validate_tau(optimal_tau)
    target = float(quality_retention_target)
    if target > 1.0:
        target = target / 100.0
    return {
        "optimal_tau": tau,
        "threshold": tau,
        "quality_retention_target": target,
        "min_quality_retention": target,
    }


def _tau_from_mapping(payload: dict[str, Any]) -> float | None:
    raw = payload.get("optimal_tau", payload.get("threshold"))
    if raw is None:
        return None
    try:
        return _validate_tau(float(raw))
    except (TypeError, ValueError):
        return None


def _validate_tau(value: float) -> float:
    tau = float(value)
    if not 0.0 <= tau <= 1.0:
        raise ValueError(f"router threshold must be in [0, 1], got {tau}")
    return tau
