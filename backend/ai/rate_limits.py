"""
In-process rate limiting per (destination, model) catalog entry.

Separate concepts (see config/ai.toml):
  * per-minute throughput (rpm, tpm): calls are spaced so a known budget is
    not exceeded. A TPM budget is NOT a request-size limit; but a single
    request needing more tokens than the WHOLE per-minute budget can never
    fit, so it is refused up front (AIExceedsRateBudgetError).
  * daily budgets (rpd, tpd) are NOT counted here any more: since CP6b they
    are enforced persistently, across restarts and processes, in the
    authorisation transaction (backend/modules/ai_governance/usage.py),
    using the reset window documented for each model (daily_reset).
    This limiter still honours a live "no requests left today" header.

Sources of limit values, in order of authority:
  1. live rate-limit headers from the provider (RateLimitInfo), when sent;
  2. dated catalog values; "unknown" means no advance throttling.

Nothing here ever sends a request: refusing or waiting happens BEFORE a call.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from backend.ai.errors import AIExceedsRateBudgetError, LocalRateLimitError, ProviderQuotaExhaustedError
from backend.ai.types import RateLimitInfo
from backend.shared.ai_catalog import RateLimits

WINDOW_SECONDS = 60.0


def _known(value) -> int | None:
    return value if isinstance(value, int) else None


@dataclass
class _State:
    minute: deque = field(default_factory=deque)       # (timestamp, tokens)
    # From live headers:
    header_tpm: int | None = None
    tokens_blocked_until: float = 0.0
    requests_blocked_until: float = 0.0


class RateLimiter:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._states: dict[str, _State] = {}
        self._lock = threading.Lock()

    def _state(self, key: str) -> _State:
        state = self._states.setdefault(key, _State())
        now = self._clock()
        while state.minute and now - state.minute[0][0] >= WINDOW_SECONDS:
            state.minute.popleft()
        return state

    def plan(self, key: str, limits: RateLimits, estimated_tokens: int) -> float:
        """
        Seconds to wait before this call may be sent (0 = send now).
        Raises before anything is sent if the call can never or should not
        be made now.
        """
        with self._lock:
            state = self._state(key)
            now = self._clock()

            tpm = state.header_tpm or _known(limits.tpm)
            if tpm is not None and estimated_tokens > tpm:
                raise AIExceedsRateBudgetError(f"estimated {estimated_tokens} tokens > TPM {tpm}")

            if state.requests_blocked_until > now:
                raise ProviderQuotaExhaustedError("provider reports no requests left today", transmitted="no")

            wait = max(0.0, state.tokens_blocked_until - now)

            rpm = _known(limits.rpm)
            if rpm is not None and len(state.minute) >= rpm:
                wait = max(wait, state.minute[0][0] + WINDOW_SECONDS - now)

            if tpm is not None:
                used = sum(tokens for _, tokens in state.minute)
                if used + estimated_tokens > tpm:
                    freed, needed = 0, used + estimated_tokens - tpm
                    for timestamp, tokens in state.minute:
                        freed += tokens
                        if freed >= needed:
                            wait = max(wait, timestamp + WINDOW_SECONDS - now)
                            break
            return wait

    def record(self, key: str, tokens: int, info: RateLimitInfo | None = None) -> None:
        """Account for a call that reached (or may have reached) the provider."""
        with self._lock:
            state = self._state(key)
            now = self._clock()
            state.minute.append((now, max(0, tokens)))
            if info is not None:
                self._apply_headers(state, info, now)

    def observe(self, key: str, info: RateLimitInfo | None) -> None:
        """Update from headers of a rejected call (e.g. a 429) without counting it."""
        if info is None:
            return
        with self._lock:
            self._apply_headers(self._state(key), info, self._clock())

    @staticmethod
    def _apply_headers(state: _State, info: RateLimitInfo, now: float) -> None:
        if info.limit_tokens_minute:
            state.header_tpm = info.limit_tokens_minute
        if info.remaining_tokens_minute == 0 and info.reset_tokens_seconds:
            state.tokens_blocked_until = now + info.reset_tokens_seconds
        if info.remaining_requests_day == 0 and info.reset_requests_seconds:
            state.requests_blocked_until = now + info.reset_requests_seconds


def refuse_if_wait_too_long(wait: float, max_wait: float) -> None:
    if wait > max_wait:
        raise LocalRateLimitError(f"would need to wait {wait:.1f}s (max {max_wait:.1f}s)")
