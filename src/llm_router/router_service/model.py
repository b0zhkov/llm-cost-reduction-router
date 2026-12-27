"""ONNX Runtime loader for a calibrated Phase 1 router export."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from llm_router.router_service.tokenize import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_VOCAB_SIZE,
    encode_texts,
)
from llm_router.schemas import Tier


@dataclass(frozen=True, slots=True)
class RouterModelMetadata:
    """Serving metadata exported next to ``router.onnx``."""

    temperature: float
    threshold: float
    model_version: str
    vocab_size: int
    max_length: int
    tokenizer_type: str
    calibrated: bool

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> RouterModelMetadata:
        tokenizer = payload.get("tokenizer")
        tokenizer_cfg = tokenizer if isinstance(tokenizer, dict) else {}
        vocab_size = int(
            tokenizer_cfg.get("vocab_size", payload.get("vocab_size", DEFAULT_VOCAB_SIZE))
        )
        max_length = int(
            tokenizer_cfg.get("max_length", payload.get("max_length", DEFAULT_MAX_LENGTH))
        )
        threshold = payload.get("threshold", payload.get("optimal_tau", 0.65))
        version = payload.get("model_version", payload.get("router_version", "unknown"))
        temperature = float(payload.get("temperature", 1.0))
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        return cls(
            temperature=temperature,
            threshold=float(threshold),
            model_version=str(version),
            vocab_size=vocab_size,
            max_length=max_length,
            tokenizer_type=str(tokenizer_cfg.get("type", "hashed-crc32")),
            calibrated=True,
        )


@dataclass(frozen=True, slots=True)
class ScoreResult:
    """Calibrated escalate probability and the tier implied by ``threshold``."""

    p_escalate: float
    p_local: float
    tier: Tier
    threshold: float
    temperature: float
    model_version: str
    latency_ms: float
    calibrated: bool
    logit: float


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


class OnnxRouterModel:
    """Load a frozen ONNX graph and score conversation text on CPU."""

    def __init__(
        self,
        onnx_path: str | Path,
        metadata_path: str | Path | None = None,
        *,
        threshold_override: float | None = None,
        model_version_override: str | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError(
                "ONNX scoring requires the serve extra: pip install -e '.[serve]'"
            ) from exc

        self.onnx_path = Path(onnx_path)
        self.metadata_path = (
            Path(metadata_path)
            if metadata_path is not None
            else self.onnx_path.with_name("router_metadata.json")
        )
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"router metadata not found: {self.metadata_path}")

        payload = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("router metadata must be a JSON object")
        metadata = RouterModelMetadata.from_mapping(payload)
        threshold = metadata.threshold if threshold_override is None else threshold_override
        version = (
            metadata.model_version if model_version_override is None else model_version_override
        )
        self.metadata = RouterModelMetadata(
            temperature=metadata.temperature,
            threshold=threshold,
            model_version=version,
            vocab_size=metadata.vocab_size,
            max_length=metadata.max_length,
            tokenizer_type=metadata.tokenizer_type,
            calibrated=metadata.calibrated,
        )
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {item.name for item in self._session.get_inputs()}
        if "input_ids" not in self._input_names or "attention_mask" not in self._input_names:
            raise ValueError(
                f"ONNX graph inputs {sorted(self._input_names)} must include "
                "input_ids and attention_mask"
            )

    @property
    def ready(self) -> bool:
        return self._session is not None

    @property
    def model_version(self) -> str:
        return self.metadata.model_version

    def score_text(self, text: str) -> ScoreResult:
        started = time.perf_counter()
        input_ids, attention_mask = encode_texts(
            [text],
            vocab_size=self.metadata.vocab_size,
            max_length=self.metadata.max_length,
        )
        outputs = self._session.run(
            ["logits"],
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            },
        )
        logit = float(np.asarray(outputs[0], dtype=np.float32).reshape(-1)[0])
        p_local = _sigmoid(logit / self.metadata.temperature)
        p_local = min(1.0, max(0.0, p_local))
        p_escalate = 1.0 - p_local
        tier = Tier.LOCAL if p_local >= self.metadata.threshold else Tier.FRONTIER
        latency_ms = (time.perf_counter() - started) * 1000.0
        return ScoreResult(
            p_escalate=p_escalate,
            p_local=p_local,
            tier=tier,
            threshold=self.metadata.threshold,
            temperature=self.metadata.temperature,
            model_version=self.metadata.model_version,
            latency_ms=latency_ms,
            calibrated=self.metadata.calibrated,
            logit=logit,
        )
