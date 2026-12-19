"""
Transmission records: metadata-only log events for every outgoing decision
and every provider attempt.

Guarantees:
  * Only allow-listed keys can be logged, and string values must look like
    identifiers (short, no spaces). Anything else is replaced by
    "<redacted>", so prompts, thesis text, quotations, student answers or
    keys cannot leak into logs even through a programming mistake.
  * No raw user or document ids. Events of one run share a random
    request_id. Across runs, a user can optionally be correlated through a
    keyed pseudonym (HMAC with LOG_PSEUDONYM_KEY): stable for the same user,
    not reversible without the key, and unlinkable after the key changes.
    Without a key, no user reference is logged at all.
  * One "ai_attempt" event per actual provider call (initial, retry or
    repair), emitted even when the call fails or times out, because a
    failed call may still have delivered data.
"""

import hashlib
import hmac
import json
import logging
import re
import uuid

logger = logging.getLogger("backend.ai.transmission")

_ALLOWED_KEYS = {
    "event", "request_id", "subject_ref", "task", "task_version", "purpose",
    "destination", "provider", "plan", "model", "profile", "data_class",
    "decision", "reason", "risks", "attempt_no", "attempt_kind", "transmitted",
    "outcome", "duration_ms", "input_tokens", "output_tokens", "fields_sent",
    "attempts", "repairs", "items_dropped", "quotes_located", "semantic_support",
    "stage",
}
_SAFE_STRING = re.compile(r"^[A-Za-z0-9_.:/@+\-]{0,80}$")
REDACTED = "<redacted>"


def new_request_id() -> str:
    return uuid.uuid4().hex


def subject_ref(user_id: int, key: str | None) -> str | None:
    """Keyed pseudonym for a user; None when no key is configured."""
    if not key:
        return None
    digest = hmac.new(key.encode("utf-8"), f"user:{user_id}".encode("utf-8"), hashlib.sha256)
    return digest.hexdigest()[:16]


def _safe_value(value):
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if _SAFE_STRING.match(value) else REDACTED
    if isinstance(value, (list, tuple)):
        return [_safe_value(item) for item in value]
    if isinstance(value, dict):
        return {
            (key if isinstance(key, str) and _SAFE_STRING.match(key) else REDACTED): _safe_value(item)
            for key, item in value.items()
        }
    return REDACTED


def safe_metadata(value: dict) -> dict:
    """The same allow-listing used for logs, for metadata stored in the database."""
    return _safe_value(dict(value))


def emit(event: str, **fields) -> dict:
    """Log one metadata event; returns the record that was logged."""
    record = {"event": event}
    for key, value in fields.items():
        if key not in _ALLOWED_KEYS:
            continue   # unknown keys are dropped, never logged
        if value is not None:
            record[key] = _safe_value(value)
    logger.info("ai_event %s", json.dumps(record, sort_keys=True))
    return record
