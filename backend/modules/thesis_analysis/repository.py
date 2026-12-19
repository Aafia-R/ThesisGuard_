"""
Database access for analysis runs, items and evidence.

Writes that must be consistent use BEGIN IMMEDIATE sessions (one writer at a
time), so a document cannot be reprocessed between the check of its content
fingerprint and the write of the analysis built from that content.

D6 (agreed): only the LATEST successful run per (document, aspect) keeps
content (items + evidence). Older content is deleted; the old run rows stay
as minimal metadata with status 'superseded' (or 'stale_purged' /
'deleted_by_owner').
"""

from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from backend.database.connection import ImmediateSessionLocal
from backend.modules.documents.models import ThesisDocument
from backend.modules.thesis_analysis.models import AnalysisEvidence, AnalysisItem, AnalysisJob, AnalysisRun

RETENTION = timedelta(days=90)
ORPHAN_AFTER = timedelta(hours=24)       # runs without a job: only for direct (non-job) callers


class OwnershipLost(Exception):
    """The writer no longer owns the job: reason 'cancelled' or 'lease_lost'."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def locked_now(session: Session) -> datetime:
    """
    Take SQLite's write lock FIRST, then read the clock.

    An ImmediateSessionLocal transaction issues BEGIN IMMEDIATE when its
    connection is first used, which may wait (up to 5 s) for another writer.
    A timestamp read before that wait can be stale: a lease that expired
    while waiting would still look valid. session.connection() starts the
    transaction (and so takes the lock) before utcnow() is read.
    """
    session.connection()
    return utcnow()


def create_run(*, document_id: int, job_id: int | None, aspect: str, task: str, task_version: int,
               content_fingerprint: str, structure_fingerprint: str, chunker_version: int,
               owner_token: str | None = None, session_factory=ImmediateSessionLocal) -> int:
    """
    Start a run (status 'running'). A run that belongs to a job is only
    started by the job's CURRENT owner (fencing, checked in this write
    transaction); otherwise OwnershipLost is raised and nothing is written.
    """
    session = session_factory()
    try:
        with session.begin():
            if job_id is not None:
                state = _ownership(session, job_id, owner_token)
                if state != "owned":
                    raise OwnershipLost(state)
            run = AnalysisRun(document_id=document_id, job_id=job_id, aspect=aspect, task=task,
                              task_version=task_version, content_fingerprint=content_fingerprint,
                              structure_fingerprint=structure_fingerprint, chunker_version=chunker_version,
                              status="running", started_at=utcnow())
            session.add(run)
            session.flush()
            return run.id
    finally:
        session.close()


def fail_run(run_id: int, error_code: str, coverage: dict | None = None, provenance=None,
             owner_token: str | None = None, session_factory=ImmediateSessionLocal) -> None:
    """
    Close a run as failed. Ownership is checked in this transaction: a
    writer that no longer owns the job still closes ITS OWN run (so it is
    never left 'running'), but records why it lost ownership instead of its
    own error code. Only a 'running' run is ever changed.
    """
    session = session_factory()
    try:
        with session.begin():
            run = session.get(AnalysisRun, run_id)
            if run is None or run.status != "running":
                return
            if run.job_id is not None:
                state = _ownership(session, run.job_id, owner_token)
                if state != "owned":
                    error_code = "cancelled_by_owner" if state == "cancelled" else "lease_lost"
            values = {"status": "failed", "error_code": error_code[:60], "finished_at": utcnow()}
            if coverage is not None:
                values["coverage"] = coverage
            if provenance is not None:
                values.update(model_key=provenance.model_key, destination=provenance.destination,
                              request_id=provenance.request_id)
            session.execute(update(AnalysisRun).where(AnalysisRun.id == run_id,
                                                      AnalysisRun.status == "running").values(**values))
    finally:
        session.close()


def complete_run(*, document_id: int, run_id: int, aspect: str, expected_content_fingerprint: str,
                 items, coverage: dict, provenance, owner_token: str | None = None,
                 session_factory=ImmediateSessionLocal) -> str:
    """
    One write transaction:
      1. compare-and-set: the document's content fingerprint must still be the
         one the analysis was built from; otherwise the result is discarded;
      2. delete the content of the previous successful run of this aspect and
         mark that run 'superseded' (metadata kept);
      3. mark this run 'succeeded' and insert its items and evidence.
    Before any of that, the run must still be 'running' AND, if it belongs to
    a job, the writer must still OWN that job (fencing: job running, same
    owner token, lease not expired), checked in this same transaction:
      * job cancelled (owner deleted the analysis) -> 'cancelled';
      * ownership lost (lease expired, or another worker reclaimed the job)
        -> 'lease_lost'; a stale worker can never save over a newer one.
    The run is then closed as failed and nothing is saved.
    Returns 'succeeded', 'discarded', 'cancelled', 'lease_lost' or 'not_running'.
    """
    session = session_factory()
    try:
        with session.begin():
            now = locked_now(session)
            current = session.scalar(select(ThesisDocument.content_fingerprint)
                                     .where(ThesisDocument.id == document_id))
            run = session.get(AnalysisRun, run_id)
            if run is None or run.status != "running":
                return "not_running"
            if run.job_id is not None:
                state = _ownership(session, run.job_id, owner_token, now)
                if state != "owned":
                    run.status, run.finished_at = "failed", now
                    run.error_code = "cancelled_by_owner" if state == "cancelled" else "lease_lost"
                    run.coverage = coverage
                    return "cancelled" if state == "cancelled" else "lease_lost"
            if current != expected_content_fingerprint:
                run.status, run.error_code, run.finished_at = "discarded_content_changed", "content_changed", now
                run.coverage = coverage
                return "discarded"

            previous = list(session.scalars(select(AnalysisRun.id).where(
                AnalysisRun.document_id == document_id, AnalysisRun.aspect == aspect,
                AnalysisRun.status == "succeeded")))
            if previous:
                session.execute(delete(AnalysisItem).where(AnalysisItem.run_id.in_(previous)))
                session.execute(update(AnalysisRun).where(AnalysisRun.id.in_(previous))
                                .values(status="superseded"))

            run.status, run.finished_at, run.coverage = "succeeded", now, coverage
            run.model_key, run.destination, run.request_id = (
                provenance.model_key, provenance.destination, provenance.request_id)
            session.flush()

            for position, result in enumerate(items):
                item = AnalysisItem(document_id=document_id, run_id=run_id, aspect=aspect, kind=result.kind,
                                    position=position, statement=result.statement, status=result.status,
                                    reasoning=result.reasoning, model_confidence=result.model_confidence)
                session.add(item)
                session.flush()
                session.add_all([
                    AnalysisEvidence(document_id=document_id, item_id=item.id, position=index,
                                     page_number=ev.page_number, start_offset=ev.start_offset,
                                     end_offset=ev.end_offset, quote_sha256=ev.quote_sha256,
                                     match=ev.match, role=ev.role, semantic_support="not_evaluated")
                    for index, ev in enumerate(result.evidence)
                ])
            return "succeeded"
    finally:
        session.close()


def current_runs(db: Session, document: ThesisDocument) -> list[AnalysisRun]:
    """Succeeded runs built from the document's CURRENT content."""
    return list(db.scalars(select(AnalysisRun).where(
        AnalysisRun.document_id == document.id, AnalysisRun.status == "succeeded",
        AnalysisRun.content_fingerprint == document.content_fingerprint,
    ).order_by(AnalysisRun.aspect)))


def items_for_runs(db: Session, run_ids: list[int]) -> list[AnalysisItem]:
    if not run_ids:
        return []
    return list(db.scalars(select(AnalysisItem).where(AnalysisItem.run_id.in_(run_ids))
                           .order_by(AnalysisItem.run_id, AnalysisItem.position)))


def evidence_for_items(db: Session, item_ids: list[int]) -> list[AnalysisEvidence]:
    if not item_ids:
        return []
    return list(db.scalars(select(AnalysisEvidence).where(AnalysisEvidence.item_id.in_(item_ids))
                           .order_by(AnalysisEvidence.item_id, AnalysisEvidence.position)))


def _ownership(session: Session, job_id: int, owner_token: str | None, now: datetime | None = None) -> str:
    """
    Fencing check, ALWAYS called inside the caller's write transaction
    (BEGIN IMMEDIATE holds SQLite's write lock, so the answer cannot change
    before the caller's write commits). Owning means: the job is running,
    carries exactly this owner token, and its lease has not expired. An
    expired lease is never "regained", even if nobody has reclaimed the job.
    The time is read only once the lock is held (locked_now), so a lease
    that expired while waiting for the lock counts as expired.
    Returns 'owned', 'cancelled' or 'lease_lost'.
    """
    now = now or locked_now(session)
    job = session.execute(select(AnalysisJob.status, AnalysisJob.owner_token, AnalysisJob.lease_until)
                          .where(AnalysisJob.id == job_id)).one_or_none()
    if job is not None and job.status == "cancelled":
        return "cancelled"
    if (job is None or job.status != "running" or owner_token is None or job.owner_token != owner_token
            or job.lease_until is None or job.lease_until < now):
        return "lease_lost"
    return "owned"


def delete_content(document_id: int, session_factory=ImmediateSessionLocal) -> int:
    """
    Owner request, one write transaction: delete all analysis content, fail
    every run still in flight (so its result can never be saved), and cancel
    any queued or running ANALYSIS job (other kinds are left alone). Run
    metadata is kept.
    """
    session = session_factory()
    try:
        with session.begin():
            now = utcnow()
            removed = session.execute(delete(AnalysisItem).where(AnalysisItem.document_id == document_id)).rowcount
            session.execute(update(AnalysisRun).where(AnalysisRun.document_id == document_id,
                                                      AnalysisRun.status == "succeeded")
                            .values(status="deleted_by_owner"))
            session.execute(update(AnalysisRun).where(AnalysisRun.document_id == document_id,
                                                      AnalysisRun.status == "running")
                            .values(status="failed", error_code="cancelled_by_owner", finished_at=now))
            # Only ANALYSIS jobs: literature searches, question generation and
            # viva evaluations of the same document are not this request's to
            # cancel (each module cancels its own jobs when its content is deleted).
            session.execute(update(AnalysisJob).where(AnalysisJob.document_id == document_id,
                                                      AnalysisJob.kind == "analysis",
                                                      AnalysisJob.status.in_(("queued", "running")))
                            .values(status="cancelled", owner_token=None, lease_until=None,
                                    finished_at=utcnow(), error_code="cancelled_by_owner"))
            return removed
    finally:
        session.close()


def purge_stale_in_session(session: Session, limit: int) -> int:
    """
    Content of succeeded runs whose content fingerprint is no longer the
    document's (the thesis text changed): delete it, keep the run metadata.
    """
    stale = list(session.scalars(
        select(AnalysisRun.id).join(ThesisDocument, ThesisDocument.id == AnalysisRun.document_id)
        .where(AnalysisRun.status == "succeeded",
               (ThesisDocument.content_fingerprint.is_(None))
               | (ThesisDocument.content_fingerprint != AnalysisRun.content_fingerprint))
        .limit(limit)))
    if stale:
        session.execute(delete(AnalysisItem).where(AnalysisItem.run_id.in_(stale)))
        session.execute(update(AnalysisRun).where(AnalysisRun.id.in_(stale)).values(status="stale_purged"))
    return len(stale)


def fail_orphaned_runs_in_session(session: Session, now: datetime, limit: int) -> int:
    """
    Runs still 'running' that can never finish: their job is no longer
    running (no worker owns it, so fencing would reject any result), or they
    have no job and started more than ORPHAN_AFTER ago. Closed as failed
    ('orphaned'). Runs of a running job are left to lease reclaim.
    """
    job_not_running = select(AnalysisJob.id).where(AnalysisJob.id == AnalysisRun.job_id,
                                                   AnalysisJob.status != "running").exists()
    ids = list(session.scalars(select(AnalysisRun.id).where(
        AnalysisRun.status == "running",
        job_not_running | (AnalysisRun.job_id.is_(None) & (AnalysisRun.started_at < now - ORPHAN_AFTER)),
    ).limit(limit)))
    if ids:
        session.execute(update(AnalysisRun).where(AnalysisRun.id.in_(ids), AnalysisRun.status == "running")
                        .values(status="failed", error_code="orphaned", finished_at=now))
    return len(ids)


def delete_old_metadata_in_session(session: Session, now: datetime, limit: int) -> int:
    """Finished jobs and non-current run metadata older than 90 days."""
    cutoff = now - RETENTION
    runs = select(AnalysisRun.id).where(AnalysisRun.status.not_in(("succeeded", "running")),
                                        AnalysisRun.finished_at < cutoff).limit(limit)
    removed = session.execute(delete(AnalysisRun).where(AnalysisRun.id.in_(runs))).rowcount
    jobs = select(AnalysisJob.id).where(AnalysisJob.status.not_in(("queued", "running")),
                                        AnalysisJob.finished_at < cutoff).limit(limit)
    removed += session.execute(delete(AnalysisJob).where(AnalysisJob.id.in_(jobs))).rowcount
    return removed
