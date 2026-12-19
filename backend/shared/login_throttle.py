"""
Slows down password guessing (security hardening, 2026-12-04).

After LOGIN_MAX_FAILURES failed sign-ins for the same email, or from the same client
address, within LOGIN_FAILURE_WINDOW_SECONDS, further attempts are refused with 429
until the oldest failure leaves the window. A successful sign-in clears that
email's failures.

Kept in memory on purpose: it is cheap, needs no database change, and ThesisGuard
runs as one process. It resets when the server restarts (a known limitation).
"""

import threading
import time
from collections import defaultdict, deque

from backend.config import settings
from backend.shared.exceptions import AppException

_lock = threading.Lock()
_failures: dict[str, deque] = defaultdict(deque)


def _keys(email: str, client: str | None) -> list[str]:
    keys = [f"email:{email.strip().lower()}"]
    if client:
        keys.append(f"client:{client}")
    return keys


def _prune(entries: deque, now: float) -> None:
    window = settings.login_failure_window_seconds
    while entries and now - entries[0] > window:
        entries.popleft()


def check_allowed(email: str, client: str | None, now: float | None = None) -> None:
    """Raise 429 TOO_MANY_LOGIN_ATTEMPTS if this email or client is locked out."""
    now = time.monotonic() if now is None else now
    with _lock:
        for key in _keys(email, client):
            entries = _failures.get(key)
            if not entries:
                continue
            _prune(entries, now)
            if len(entries) >= settings.login_max_failures:
                retry_after = max(1, int(settings.login_failure_window_seconds - (now - entries[0])) + 1)
                raise AppException(
                    code="TOO_MANY_LOGIN_ATTEMPTS",
                    message="Too many failed sign-in attempts. Please wait a few minutes and try again.",
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                )


def record_failure(email: str, client: str | None, now: float | None = None) -> None:
    now = time.monotonic() if now is None else now
    with _lock:
        for key in _keys(email, client):
            entries = _failures[key]
            _prune(entries, now)
            entries.append(now)


def record_success(email: str) -> None:
    with _lock:
        _failures.pop(f"email:{email.strip().lower()}", None)


def reset() -> None:
    """Forget every failure (used by tests)."""
    with _lock:
        _failures.clear()
