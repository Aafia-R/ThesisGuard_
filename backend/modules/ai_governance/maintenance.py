"""
Retention clean-up for AI records, run at most once per 24 hours.

Scheduling: a background task checks every AI_MAINTENANCE_CHECK_SECONDS
(default: hourly) whether a run is due, so an idle server still cleans up.

No overlapping work, even across processes:
  1. CLAIM: one short transaction sets a fresh random owner_token and a
     5-minute lease, only if the last run finished >= 24 h ago and no
     unexpired lease exists. One changed row = we own this run.
  2. Each BATCH is its own BEGIN IMMEDIATE transaction that FIRST renews the
     lease `WHERE owner_token = :token`. If that changes no row, another
     process has taken over: the batch is rolled back (nothing done) and the
     run stops. Because a takeover is itself a write and SQLite allows one
     writer at a time, a takeover can only happen BETWEEN batches, never
     during one: no batch ever runs without ownership.
  3. A run stops after AI_MAINTENANCE_MAX_SECONDS. Unfinished work releases
     the lease WITHOUT setting last_finished_at, so the run stays due and
     the next hourly check continues it.
  4. FINISH sets last_finished_at only `WHERE owner_token = :token`; an owner
     that lost the lease cannot record completion.

Steps (in this order): complete abandoned call records; delete call
records older than 90 days; delete counters older than 35 days; end stale
or expired consents; delete consents that ended more than 90 days ago and
that no remaining call record references. Then the thesis-analysis and
literature clean-up, and the viva retention steps (backend/modules/viva/
retention.py): end abandoned sessions, minimise answers older than 90
days, purge sessions finished > 180 days ago, purge unused old question sets.

Retention never contradicts itself: a call record only references a consent
that was valid when the record was created, so that consent ends at or
after then and is kept at least as long as the record. The NOT EXISTS check
is an additional safeguard.

All maintenance work uses its own transactions, never T1's.
"""

import asyncio
import logging
import secrets
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, delete, exists, select, update
from sqlalchemy.orm import Session

from backend.database.connection import ImmediateSessionLocal
from backend.modules.ai_governance.consents import end_stale_consents
from backend.modules.ai_governance.models import (
    AICallRecord,
    AIConsent,
    AIUsageSharedCounter,
    AIUsageUserCounter,
    MaintenanceRun,
)
from backend.modules.ai_governance.usage import recover_abandoned_in_session

logger = logging.getLogger(__name__)

RUN_NAME = "ai_retention"
RUN_INTERVAL = timedelta(hours=24)
LEASE = timedelta(minutes=5)
BATCH = 500
CALL_RECORD_RETENTION = timedelta(days=90)
COUNTER_RETENTION = timedelta(days=35)
ENDED_CONSENT_RETENTION = timedelta(days=90)

_in_process = threading.Lock()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def claim(session_factory, now: datetime) -> str | None:
    token = secrets.token_hex(16)
    session = session_factory()
    try:
        with session.begin():
            result = session.execute(
                update(MaintenanceRun)
                .where(
                    MaintenanceRun.name == RUN_NAME,
                    (MaintenanceRun.last_finished_at.is_(None))
                    | (MaintenanceRun.last_finished_at <= now - RUN_INTERVAL),
                    (MaintenanceRun.lease_until.is_(None)) | (MaintenanceRun.lease_until < now),
                )
                .values(owner_token=token, lease_until=now + LEASE, last_started_at=now)
            )
        return token if result.rowcount == 1 else None
    finally:
        session.close()


def renew_in_session(session: Session, token: str, now: datetime) -> bool:
    result = session.execute(
        update(MaintenanceRun)
        .where(MaintenanceRun.name == RUN_NAME, MaintenanceRun.owner_token == token)
        .values(lease_until=now + LEASE)
    )
    return result.rowcount == 1


def release(session_factory, token: str, now: datetime, *, finished: bool) -> bool:
    values = {"owner_token": None, "lease_until": None}
    if finished:
        values["last_finished_at"] = now
    session = session_factory()
    try:
        with session.begin():
            result = session.execute(
                update(MaintenanceRun)
                .where(MaintenanceRun.name == RUN_NAME, MaintenanceRun.owner_token == token)
                .values(**values)
            )
        return result.rowcount == 1
    finally:
        session.close()


class _OwnershipLost(Exception):
    pass


def _steps(catalog, now_fn, stale_after: timedelta):
    """Each step does one batch inside the caller's transaction; returns rows handled."""
    consent_cursor = {"after": 0}

    def recover(session):
        if stale_after is None:      # no catalog: the safe threshold is unknown, so never recover
            return 0
        return recover_abandoned_in_session(session, now_fn(), stale_after, BATCH)

    def delete_old_records(session):
        ids = select(AICallRecord.id).where(AICallRecord.created_at < now_fn() - CALL_RECORD_RETENTION) \
            .order_by(AICallRecord.id).limit(BATCH)
        return session.execute(delete(AICallRecord).where(AICallRecord.id.in_(ids))).rowcount

    def delete_old_counters(session):
        cutoff = (now_fn() - COUNTER_RETENTION).date()
        user = session.execute(delete(AIUsageUserCounter).where(AIUsageUserCounter.day < cutoff)).rowcount
        shared = session.execute(delete(AIUsageSharedCounter).where(AIUsageSharedCounter.day < cutoff)).rowcount
        return user + shared

    def end_stale(session):
        if catalog is None:
            return 0
        examined, last_id = end_stale_consents(session, catalog, now_fn(), consent_cursor["after"], BATCH)
        if last_id is not None:
            consent_cursor["after"] = last_id
        return examined

    def delete_ended_consents(session):
        referenced = exists().where(AICallRecord.consent_id == AIConsent.id)
        ids = select(AIConsent.id).where(
            and_(AIConsent.ended_at.is_not(None),
                 AIConsent.ended_at < now_fn() - ENDED_CONSENT_RETENTION,
                 ~referenced)
        ).limit(BATCH)
        return session.execute(delete(AIConsent).where(AIConsent.id.in_(ids))).rowcount

    def purge_stale_analysis(session):
        # Thesis analysis built from text that has since changed: delete the
        # content (statements, evidence), keep the run metadata (CP8, D6).
        from backend.modules.thesis_analysis.repository import purge_stale_in_session
        return purge_stale_in_session(session, BATCH)

    def fail_orphaned_analysis_runs(session):
        # Analysis runs left 'running' that no worker can ever finish.
        from backend.modules.thesis_analysis.repository import fail_orphaned_runs_in_session
        return fail_orphaned_runs_in_session(session, now_fn(), BATCH)

    def close_orphaned_literature_searches(session):
        from backend.modules.literature.repository import close_orphaned_in_session
        return close_orphaned_in_session(session, now_fn(), BATCH)

    def purge_expired_literature(session):
        # Retention: works not retrieved again for 180 days, old finished searches.
        from backend.modules.literature.repository import purge_expired_in_session
        return purge_expired_in_session(session, now_fn(), BATCH)

    def delete_old_analysis_metadata(session):
        from backend.modules.thesis_analysis.repository import delete_old_metadata_in_session
        return delete_old_metadata_in_session(session, now_fn(), BATCH)

    # Viva retention (backend/modules/viva/retention.py), in this order: end
    # abandoned sessions, minimise old answers, purge old finished sessions,
    # THEN purge question sets no remaining session uses.
    def end_abandoned_viva_sessions(session):
        from backend.modules.viva.retention import end_abandoned_sessions
        return end_abandoned_sessions(session, now_fn(), BATCH)

    def minimise_old_viva_answers(session):
        from backend.modules.viva.retention import minimise_old_answers
        return minimise_old_answers(session, now_fn(), BATCH)

    def purge_finished_viva_sessions(session):
        from backend.modules.viva.retention import purge_finished_sessions
        return purge_finished_sessions(session, now_fn(), BATCH)

    def purge_unused_question_sets(session):
        from backend.modules.viva.retention import purge_unused_question_sets as purge
        return purge(session, now_fn(), BATCH)

    return [("recover_abandoned", recover), ("delete_call_records", delete_old_records),
            ("delete_counters", delete_old_counters), ("end_stale_consents", end_stale),
            ("delete_ended_consents", delete_ended_consents),
            ("purge_stale_analysis", purge_stale_analysis),
            ("fail_orphaned_analysis_runs", fail_orphaned_analysis_runs),
            ("close_orphaned_literature_searches", close_orphaned_literature_searches),
            ("purge_expired_literature", purge_expired_literature),
            ("delete_old_analysis_metadata", delete_old_analysis_metadata),
            ("end_abandoned_viva_sessions", end_abandoned_viva_sessions),
            ("minimise_old_viva_answers", minimise_old_viva_answers),
            ("purge_finished_viva_sessions", purge_finished_viva_sessions),
            ("purge_unused_question_sets", purge_unused_question_sets)]


def run_maintenance_if_due(*, settings, catalog_loader: Callable | None = None,
                           session_factory=ImmediateSessionLocal, clock=utcnow,
                           monotonic=time.monotonic, between_batches: Callable | None = None) -> str:
    """
    Returns one of: "not_due", "busy", "finished", "time_limit", "ownership_lost".
    `between_batches(step_name)` is a test hook called before each batch.
    """
    if not _in_process.acquire(blocking=False):
        return "busy"
    try:
        token = claim(session_factory, clock())
        if token is None:
            return "not_due"

        catalog = None
        if catalog_loader is not None:
            try:
                catalog = catalog_loader()
            except Exception as error:   # never stop clean-up because of the catalog
                logger.error("Maintenance could not load the AI catalog (%s); consent staleness skipped.",
                             type(error).__name__)

        deadline = monotonic() + settings.ai_maintenance_max_seconds
        # Recovery threshold: the setting, raised to the catalog-wide floor.
        stale_after = None
        if catalog is not None:
            from backend.ai.setup import recovery_threshold_minutes
            stale_after = timedelta(minutes=recovery_threshold_minutes(settings, catalog))
        counts: dict[str, int] = {}
        try:
            for name, step in _steps(catalog, clock, stale_after):
                while True:
                    if monotonic() > deadline:
                        release(session_factory, token, clock(), finished=False)
                        logger.info("AI maintenance paused at its time limit; it continues on the next check.")
                        return "time_limit"
                    if between_batches is not None:
                        between_batches(name)
                    session = session_factory()
                    try:
                        with session.begin():
                            if not renew_in_session(session, token, clock()):
                                raise _OwnershipLost()
                            handled = step(session)
                    finally:
                        session.close()
                    counts[name] = counts.get(name, 0) + handled
                    if handled < BATCH:
                        break
        except _OwnershipLost:
            logger.warning("AI maintenance lost its lease to another run and stopped.")
            return "ownership_lost"

        if not release(session_factory, token, clock(), finished=True):
            logger.warning("AI maintenance lost its lease before finishing; completion not recorded.")
            return "ownership_lost"
        if any(counts.values()):
            logger.info("AI maintenance finished: %s", {k: v for k, v in counts.items() if v})
        return "finished"
    finally:
        _in_process.release()


async def maintenance_loop(*, settings, catalog_loader: Callable | None = None) -> None:
    """Background task started by the app: check now, then every check interval."""
    while True:
        try:
            await asyncio.to_thread(run_maintenance_if_due, settings=settings, catalog_loader=catalog_loader)
        except Exception as error:
            logger.error("AI maintenance failed (%s); it will be retried on the next check.",
                         type(error).__name__)
        await asyncio.sleep(settings.ai_maintenance_check_seconds)
