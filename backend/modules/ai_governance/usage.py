"""
Persistent AI usage: the authorisation transaction (T1), completion of call
records, daily limits, and recovery of abandoned calls.

Order for every provider attempt (see AIService):
    early policy check -> per-minute spacing (in-process) ->
    T1 = BEGIN IMMEDIATE:
           final policy + consent check (consent looked up IN T1)
           provider daily quota window check
           conditional reservation of the user and global UTC-day counters
           INSERT the call record ('authorized', with the exact consent id)
         COMMIT
    -> send (no transaction open) -> complete_call_record() exactly once

Why no double counting or races:
  * BEGIN IMMEDIATE takes SQLite's single write lock first, so a revocation,
    account deletion or clean-up cannot slip in between the consent lookup
    and the commit. If T1 fails for any reason, it rolls back completely:
    nothing reserved, nothing recorded, nothing sent.
  * Each reservation is a conditional UPDATE (`... WHERE requests + 1 <= max
    AND tokens + :reserved <= max`): check and increment in one statement.
    Once actual usage has pushed a counter over its limit, every further
    reservation fails.
  * Completion runs `UPDATE ... WHERE id = :id AND status = 'authorized'` and
    adjusts counters ONLY if exactly one row changed. A second completion
    changes zero rows and does nothing else (the database does not raise an
    error for that; the row count is the check). A trigger additionally
    freezes completed records against direct modification.
  * A crash between T1 and completion leaves the full reservation charged;
    recovery later completes the record as 'abandoned' with no counter change.

The database cannot know WHICH code performs a valid authorized->completed
update; complete_call_record() is the only completion path in the
application (a test scans for others).
"""

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import func, select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from backend.ai.errors import AIUsageLimitError
from backend.ai.usage_gate import AttemptContext, Reservation, compute_charge, raise_for_decision
from backend.database.connection import ImmediateSessionLocal
from backend.modules.ai_governance.consents import DatabaseConsentChecker
from backend.modules.ai_governance.models import AICallRecord, AIUsageSharedCounter, AIUsageUserCounter
from backend.policy import transmission
from backend.policy.consent import facts_fingerprint
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import AICatalog, ModelSpec

logger = logging.getLogger(__name__)

GLOBAL = {"scope": "global", "subject": ""}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class DailyLimits:
    user_requests: int
    user_tokens: int
    global_requests: int
    global_tokens: int

    @classmethod
    def from_settings(cls, settings) -> "DailyLimits":
        return cls(settings.ai_user_daily_request_limit, settings.ai_user_daily_token_limit,
                   settings.ai_global_daily_request_limit, settings.ai_global_daily_token_limit)


def _known(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


# --- Provider daily quota windows ------------------------------------------------------

WINDOW_LABELS = {
    "utc_midnight": "exact_utc",
    "rolling_24h": "rolling_24h",
    "provider_calendar": "provider_calendar_conservative",
    "unknown": "local_ceiling_unknown_window",
}


def model_window_usage(session: Session, model: ModelSpec, now: datetime) -> tuple[int, int]:
    """
    (requests, tokens) counted against a model's daily quota. In-flight
    ('authorized') records count at their FULL reservation.

      utc_midnight       today's UTC usage_day
      rolling_24h        the last 24 hours
      provider_calendar  the last 25 hours: every provider calendar day (23,
      unknown            24 or 25 hours long) fits inside some 25-hour window,
                         so staying under N per 25 hours keeps our usage under
                         N per provider day. For "unknown" this is only
                         ThesisGuard's own ceiling, not a provider guarantee.
    """
    reset = model.rate_limits.daily_reset
    if reset == "utc_midnight":
        window = AICallRecord.usage_day == now.date()
    else:
        hours = 24 if reset == "rolling_24h" else 25
        window = AICallRecord.created_at > now - timedelta(hours=hours)
    requests, tokens = session.execute(
        select(
            func.coalesce(func.sum(func.coalesce(AICallRecord.charged_requests, 1)), 0),
            func.coalesce(func.sum(func.coalesce(
                AICallRecord.charged_tokens,
                AICallRecord.reserved_input_tokens + AICallRecord.reserved_output_tokens,
            )), 0),
        ).where(AICallRecord.model_key == model.key, window)
    ).one()
    return int(requests), int(tokens)


def _check_model_quota(session: Session, model: ModelSpec, now: datetime, reserved: int) -> None:
    rpd, tpd = _known(model.rate_limits.rpd), _known(model.rate_limits.tpd)
    if rpd is None and tpd is None:
        return
    requests, tokens = model_window_usage(session, model, now)
    if rpd is not None and requests + 1 > rpd:
        raise AIUsageLimitError("model", f"{model.key}: {requests} requests in window")
    if tpd is not None and tokens + reserved > tpd:
        raise AIUsageLimitError("model", f"{model.key}: {tokens} tokens in window")


# --- Counters -----------------------------------------------------------------------------


def _reserve(session: Session, table, keys: dict, max_requests: int, max_tokens: int,
             tokens: int, scope: str) -> None:
    session.execute(sqlite_insert(table).values(**keys).on_conflict_do_nothing())
    conditions = [getattr(table, name) == value for name, value in keys.items()]
    result = session.execute(
        update(table)
        .where(*conditions, table.requests + 1 <= max_requests, table.tokens + tokens <= max_tokens)
        .values(requests=table.requests + 1, tokens=table.tokens + tokens)
    )
    if result.rowcount != 1:
        raise AIUsageLimitError(scope)


def _adjust(session: Session, table, keys: dict, requests: int, tokens: int) -> None:
    if requests == 0 and tokens == 0:
        return
    conditions = [getattr(table, name) == value for name, value in keys.items()]
    session.execute(
        update(table).where(*conditions)
        .values(requests=table.requests + requests, tokens=table.tokens + tokens)
    )


# --- Completion (the only application path from 'authorized' to 'completed') -------------


def complete_in_session(session: Session, record_id: int, *, transmitted: str, outcome: str,
                        documented_rejection: bool, input_tokens: int | None,
                        output_tokens: int | None, duration_ms: int | None, now: datetime) -> bool:
    """
    Inside an open write transaction: complete one record exactly once.
    Returns False (and changes nothing) if it was already completed.

    The guard is the conditional UPDATE's affected-row count: SQLite does not
    raise an error when `WHERE status = 'authorized'` matches nothing, so the
    count is checked explicitly and counters are adjusted only for exactly one.
    """
    row = session.execute(
        select(AICallRecord.user_id, AICallRecord.usage_day, AICallRecord.reserved_input_tokens,
               AICallRecord.reserved_output_tokens, AICallRecord.created_at)
        .where(AICallRecord.id == record_id)
    ).one_or_none()
    if row is None:
        return False
    user_id, usage_day, reserved_in, reserved_out, created_at = row
    charged_requests, charged_tokens = compute_charge(
        transmitted=transmitted, documented_rejection=documented_rejection,
        reserved_input=reserved_in, reserved_output=reserved_out,
        input_tokens=input_tokens, output_tokens=output_tokens,
    )
    result = session.execute(
        update(AICallRecord)
        .where(AICallRecord.id == record_id, AICallRecord.status == "authorized")
        .values(status="completed", transmitted=transmitted, outcome=outcome,
                charged_requests=charged_requests, charged_tokens=charged_tokens,
                input_tokens=_non_negative(input_tokens), output_tokens=_non_negative(output_tokens),
                duration_ms=_non_negative(duration_ms), completed_at=max(now, created_at))
    )
    if result.rowcount != 1:
        return False
    delta_requests = charged_requests - 1
    delta_tokens = charged_tokens - (reserved_in + reserved_out)
    if user_id is not None:
        _adjust(session, AIUsageUserCounter, {"user_id": user_id, "day": usage_day}, delta_requests, delta_tokens)
    _adjust(session, AIUsageSharedCounter, {**GLOBAL, "day": usage_day}, delta_requests, delta_tokens)
    return True


def _non_negative(value):
    return None if value is None else max(0, int(value))


def complete_call_record(record_id: int, *, session_factory=ImmediateSessionLocal,
                         now: datetime | None = None, **outcome) -> bool:
    session = session_factory()
    try:
        with session.begin():
            return complete_in_session(session, record_id, now=now or utcnow(), **outcome)
    finally:
        session.close()


def recover_abandoned_in_session(session: Session, now: datetime, stale_after: timedelta, limit: int) -> int:
    """Complete stale 'authorized' records as abandoned: assumed sent, charged in full."""
    ids = list(session.scalars(
        select(AICallRecord.id).where(AICallRecord.status == "authorized",
                                      AICallRecord.created_at < now - stale_after)
        .order_by(AICallRecord.id).limit(limit)
    ))
    for record_id in ids:
        complete_in_session(session, record_id, transmitted="assumed", outcome="abandoned",
                            documented_rejection=False, input_tokens=None, output_tokens=None,
                            duration_ms=None, now=now)
    return len(ids)


def recover_abandoned_calls(*, stale_after_minutes: int, session_factory=ImmediateSessionLocal,
                            now: datetime | None = None, batch: int = 500) -> int:
    """Startup recovery (also part of daily maintenance)."""
    now = now or utcnow()
    total = 0
    while True:
        session = session_factory()
        try:
            with session.begin():
                count = recover_abandoned_in_session(session, now, timedelta(minutes=stale_after_minutes), batch)
        finally:
            session.close()
        total += count
        if count < batch:
            break
    if total:
        logger.warning("Completed %s abandoned AI call record(s) as assumed-transmitted.", total)
    return total


# --- The gate ---------------------------------------------------------------------------


class DatabaseUsageGate:
    def __init__(self, *, policy: PolicyEngine, catalog: AICatalog, limits: DailyLimits,
                 session_factory=ImmediateSessionLocal, clock=utcnow, hooks=None):
        self.policy = policy
        self.catalog = catalog
        self.limits = limits
        self.session_factory = session_factory
        self.clock = clock
        # Test-only pause points: hooks(name) is called at named moments.
        self.hooks = hooks or (lambda name: None)

    def authorize_attempt(self, context: AttemptContext) -> Reservation:
        """Transaction T1: the authorisation boundary of one attempt."""
        now = self.clock()
        destination = context.destination
        reserved = context.reserved_input_tokens + context.reserved_output_tokens
        session = self.session_factory()
        try:
            with session.begin():
                self.hooks("t1_started")
                decision = self.policy.authorize(
                    destination=destination.key, data_class=context.data_class,
                    purpose=context.purpose, user_id=context.user_id,
                    consent=DatabaseConsentChecker(self.catalog, session=session), at=now,
                )
                raise_for_decision(decision)
                self.hooks("t1_authorized")

                _check_model_quota(session, context.model, now, reserved)
                day = now.date()
                _reserve(session, AIUsageUserCounter, {"user_id": context.user_id, "day": day},
                         self.limits.user_requests, self.limits.user_tokens, reserved, "user")
                _reserve(session, AIUsageSharedCounter, {**GLOBAL, "day": day},
                         self.limits.global_requests, self.limits.global_tokens, reserved, "global")

                record = AICallRecord(
                    request_id=context.request_id, attempt_no=context.attempt_no,
                    attempt_kind=context.attempt_kind, user_id=context.user_id,
                    consent_id=decision.consent_id, consent_required=decision.reason == "consented",
                    task=context.task, task_version=context.task_version, purpose=context.purpose,
                    data_class=context.data_class.label, profile=decision.profile,
                    destination=destination.key, destination_plan=destination.plan,
                    model_key=context.model.key, provider_model=context.model.provider_model,
                    terms_checked=destination.terms_checked,
                    terms_url=destination.terms_url if destination.terms_checked else None,
                    facts_fingerprint=facts_fingerprint(destination), status="authorized",
                    usage_day=day, reserved_input_tokens=context.reserved_input_tokens,
                    reserved_output_tokens=context.reserved_output_tokens,
                    fields_sent=transmission.safe_metadata(context.fields_sent), created_at=now,
                )
                session.add(record)
                session.flush()
                self.hooks("t1_before_commit")
            return Reservation(record.id, decision, context.reserved_input_tokens,
                               context.reserved_output_tokens)
        finally:
            session.close()

    def complete_attempt(self, reservation: Reservation, context: AttemptContext, *,
                         transmitted: str, outcome: str, documented_rejection: bool,
                         input_tokens: int | None, output_tokens: int | None,
                         duration_ms: int) -> bool:
        return complete_call_record(
            reservation.record_id, session_factory=self.session_factory, now=self.clock(),
            transmitted=transmitted, outcome=outcome, documented_rejection=documented_rejection,
            input_tokens=input_tokens, output_tokens=output_tokens, duration_ms=duration_ms,
        )


def usage_today(session: Session, user_id: int, day: date) -> tuple[int, int]:
    row = session.execute(
        select(AIUsageUserCounter.requests, AIUsageUserCounter.tokens)
        .where(AIUsageUserCounter.user_id == user_id, AIUsageUserCounter.day == day)
    ).one_or_none()
    return (row[0], row[1]) if row else (0, 0)


def global_today(session: Session, day: date) -> tuple[int, int]:
    row = session.execute(
        select(AIUsageSharedCounter.requests, AIUsageSharedCounter.tokens)
        .where(AIUsageSharedCounter.scope == "global", AIUsageSharedCounter.subject == "",
               AIUsageSharedCounter.day == day)
    ).one_or_none()
    return (row[0], row[1]) if row else (0, 0)
