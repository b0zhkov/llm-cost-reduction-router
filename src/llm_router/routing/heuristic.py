"""Deterministic baseline router used until the calibrated encoder is trained."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

from llm_router.schemas import ChatMessage, RoutingDecision, Tier

_CODE_PATTERNS = (
    re.compile(r"```"),
    re.compile(r"\b(def|class|import|from|return|async|await)\b"),
    re.compile(r"\b(function|const|let|var|SELECT|FROM|WHERE)\b", re.IGNORECASE),
    re.compile(r"[{};<>]{3,}"),
)
_REASONING_PATTERNS = (
    re.compile(
        r"\b(prove|theorem|lemma|derive|therefore|step[- ]by[- ]step|"
        r"complexity|optimize|analyze|analyse|formal(ly)?|counterexample)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(citation|statute|article|paragraph|regulation|directive|"
        r"obligation|deadline|jurisdiction)\b",
        re.IGNORECASE,
    ),
)


def _message_text(message: ChatMessage) -> str:
    content = message.content
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        text = item.get("text")
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts)


def conversation_text(messages: Sequence[ChatMessage]) -> str:
    return "\n".join(_message_text(message) for message in messages)


class HeuristicRouter:
    """Score prompts with length, code, reasoning, and multi-turn signals.

    Phase 0 uses identity calibration: ``calibrated_prob == local_confidence``.
    Phase 1 will replace this class with an ONNX encoder that implements the
    same ``RouterProtocol``.
    """

    def __init__(self, *, threshold: float = 0.65, router_version: str = "heuristic-v0") -> None:
        self.threshold = threshold
        self.router_version = router_version

    def score(self, messages: Sequence[ChatMessage]) -> RoutingDecision:
        started = time.perf_counter()
        text = conversation_text(messages)
        local_confidence, reasons = self._local_confidence(messages, text)
        calibrated_prob = local_confidence
        selected = Tier.LOCAL if calibrated_prob >= self.threshold else Tier.FRONTIER
        latency_ms = (time.perf_counter() - started) * 1000.0
        reason = (
            f"heuristic local_confidence={local_confidence:.3f} "
            f"tau={self.threshold:.3f}; " + ", ".join(reasons)
        )
        return RoutingDecision(
            local_confidence=local_confidence,
            calibrated_prob=calibrated_prob,
            selected_tier=selected,
            reason=reason,
            latency_ms=latency_ms,
            router_version=self.router_version,
        )

    def _local_confidence(
        self, messages: Sequence[ChatMessage], text: str
    ) -> tuple[float, list[str]]:
        score = 0.92
        reasons: list[str] = ["base=0.92"]

        length = len(text)
        if length > 4000:
            score -= 0.35
            reasons.append("very_long_prompt")
        elif length > 1500:
            score -= 0.22
            reasons.append("long_prompt")
        elif length > 600:
            score -= 0.10
            reasons.append("medium_prompt")
        else:
            reasons.append("short_prompt")

        if any(pattern.search(text) for pattern in _CODE_PATTERNS):
            score -= 0.28
            reasons.append("code_signal")

        if any(pattern.search(text) for pattern in _REASONING_PATTERNS):
            score -= 0.24
            reasons.append("reasoning_or_legal_signal")

        user_turns = sum(1 for message in messages if message.role == "user")
        if user_turns >= 4:
            score -= 0.18
            reasons.append("deep_multi_turn")
        elif user_turns >= 2:
            score -= 0.08
            reasons.append("multi_turn")

        clamped = min(1.0, max(0.0, score))
        return clamped, reasons
