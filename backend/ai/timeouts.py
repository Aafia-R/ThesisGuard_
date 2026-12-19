"""
How long ONE provider attempt can possibly take, and therefore how long an
'authorized' call record may stay open before recovery may treat it as
abandoned.

httpx timeouts apply per network OPERATION, not per request: a server that
keeps trickling bytes never trips the read timeout. The adapter therefore
also enforces an overall deadline (OpenAICompatibleProvider.generate):

    nominal budget = POOL + CONNECT + 2 * WRITE + read
                     (wait for a connection, connect, send headers and body,
                      wait for and receive the response)

The deadline is checked whenever a chunk of the response arrives, so a
receive operation that started just before the deadline can still last up
to one read timeout:

    max_attempt_seconds(read) = nominal budget + read
                              = POOL + CONNECT + 2 * WRITE + 2 * read

Retries and repairs do not widen this: each attempt has its own call record,
created by its own authorisation transaction (T1).

After the attempt, recording its outcome is one more short write
transaction (it may wait for SQLite's write lock, 5 seconds by default),
plus response parsing. COMPLETION_MARGIN_SECONDS covers that generously.

The invariant ThesisGuard enforces (at startup and before every task run):

    AI_CALL_STALE_AFTER_MINUTES * 60 >= max_attempt_seconds(read) + COMPLETION_MARGIN_SECONDS

so recovery can never mark a call abandoned while it may still be running.
"""

import math

CONNECT_TIMEOUT = 10.0
WRITE_TIMEOUT = 30.0
POOL_TIMEOUT = 10.0
COMPLETION_MARGIN_SECONDS = 60.0


def nominal_attempt_budget(read_timeout: float) -> float:
    """The overall deadline the adapter enforces for one attempt."""
    return POOL_TIMEOUT + CONNECT_TIMEOUT + 2 * WRITE_TIMEOUT + read_timeout


def max_attempt_seconds(read_timeout: float) -> float:
    """The longest one attempt can take: the deadline plus one in-progress read."""
    return nominal_attempt_budget(read_timeout) + read_timeout


def required_stale_after_minutes(read_timeout: float) -> int:
    """Smallest AI_CALL_STALE_AFTER_MINUTES that is safe for this read timeout."""
    return math.ceil((max_attempt_seconds(read_timeout) + COMPLETION_MARGIN_SECONDS) / 60)


def recovery_stale_after_minutes(configured_minutes: int, catalog, task_timeouts) -> int:
    """
    The threshold RECOVERY actually uses: the configured value, but never less
    than what the slowest model in the catalog (and the slowest task) may
    need. Recovery can run in any process sharing the database, including
    one with AI disabled or a smaller AI_CALL_STALE_AFTER_MINUTES; this floor
    means such a process still cannot treat another process's live call as
    abandoned (as long as both use the same catalog and code).
    """
    slowest = max([*(model.timeout_seconds for model in catalog.models.values()), *task_timeouts])
    return max(configured_minutes, required_stale_after_minutes(slowest))
