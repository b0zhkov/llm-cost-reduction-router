"""Local-tier circuit breaker: CLOSED → OPEN → HALF_OPEN → CLOSED."""

from __future__ import annotations

import time
from collections.abc import Callable
from enum import StrEnum
from threading import Lock


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Trip the local tier after consecutive failures and probe after a cooldown."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 30.0,
        half_open_success_threshold: int = 1,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self.half_open_success_threshold = half_open_success_threshold
        self._clock = clock or time.monotonic
        self._lock = Lock()
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._half_open_successes = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_half_open_locked()
            return self._state

    def allow_request(self) -> bool:
        """Return True when a local-tier call is allowed."""

        with self._lock:
            self._maybe_half_open_locked()
            return self._state is not CircuitState.OPEN

    def record_success(self) -> None:
        with self._lock:
            if self._state is CircuitState.HALF_OPEN:
                self._half_open_successes += 1
                if self._half_open_successes >= self.half_open_success_threshold:
                    self._close_locked()
                return
            self._consecutive_failures = 0

    def record_failure(self) -> None:
        with self._lock:
            if self._state is CircuitState.HALF_OPEN:
                self._open_locked()
                return
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._open_locked()

    def snapshot(self) -> dict[str, float | int | str]:
        with self._lock:
            self._maybe_half_open_locked()
            return {
                "state": self._state.value,
                "consecutive_failures": self._consecutive_failures,
                "half_open_successes": self._half_open_successes,
            }

    def _maybe_half_open_locked(self) -> None:
        if self._state is not CircuitState.OPEN or self._opened_at is None:
            return
        if (self._clock() - self._opened_at) >= self.recovery_timeout_seconds:
            self._state = CircuitState.HALF_OPEN
            self._half_open_successes = 0

    def _open_locked(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = self._clock()
        self._consecutive_failures = self.failure_threshold
        self._half_open_successes = 0

    def _close_locked(self) -> None:
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._half_open_successes = 0
        self._opened_at = None
