"""
Background analysis jobs.

Why a job queue: one analysis task on a local CPU model can take minutes, far
too long for an HTTP request. A request only ENQUEUES a job (202); a single
background worker inside the app processes jobs one at a time.

Ownership (the same lease idea as maintenance, made crash-friendly):
  * claiming a job sets a fresh random OWNER TOKEN and a SHORT lease
    (AI_ANALYSIS_LEASE_SECONDS, default 180 s);
  * while an aspect runs, a HEARTBEAT thread renews the lease every
    lease/4 with that token; a renewal only succeeds while the job is
    running, carries the same token and the lease has NOT expired, so an
    expired or superseded worker never regains ownership;
  * every lease check reads the clock only AFTER taking SQLite's write lock
    (repository.locked_now): a lease that expires while waiting for the
    lock is expired;
  * the heartbeat stops renewing once the aspect has run longer than its
    worst-case budget (aspect_budget): a hung worker cannot keep a job
    forever; its lease then expires and the job can be reclaimed;
  * a crashed process stops heartbeating, so its job can be reclaimed within
    about one lease (3 minutes by default), with no special startup step;
  * every run write is FENCED by the token inside its database transaction
    (repository._ownership): a stale worker can never write a result;
  * a reclaimed job RESUMES: aspects this job already completed for the
    current content are not sent to the model again;
  * a job interrupted MAX_INTERRUPTIONS times is failed instead of being
    reclaimed forever.

Shutdown (cooperative): the worker is a DAEMON thread with a stop signal
(WorkerControl). On shutdown the app sets the signal; the worker starts no
new aspect and no new model call, and RELEASES its job (back to 'queued',
token-checked) so a restart resumes it at once. If a model call is still in
flight after a short grace period, the app releases the job itself (with the
worker's token) and exits without waiting: the abandoned call's result can
never be saved, because the release ended that worker's ownership.

At most one queued/running job per document (partial unique index).
"""

import logging
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from backend.ai.errors import AIError
from backend.ai.service import MAX_REPAIRS, MAX_RETRIES, AIService
from backend.ai.timeouts import COMPLETION_MARGIN_SECONDS, max_attempt_seconds
from backend.database.connection import ImmediateSessionLocal, SessionLocal
from backend.modules.documents.models import ThesisDocument
from backend.modules.thesis_analysis.models import JOB_KINDS, AnalysisJob, AnalysisRun
from backend.modules.thesis_analysis.repository import locked_now
from backend.modules.thesis_analysis.runner import analyse_aspect
from backend.shared.exceptions import AppException
from backend.shared.safe_logging import describe_exception

logger = logging.getLogger(__name__)

# Worst case for ONE aspect (AIService.run_task): the first request and the
# repair request can each be retried MAX_RETRIES times -> (1+2) * (1+1) = 6.
ATTEMPTS_PER_ASPECT = (1 + MAX_RETRIES) * (1 + MAX_REPAIRS)
LEASE_MARGIN_SECONDS = 120         # context assembly, database writes, scheduling
MAX_INTERRUPTIONS = 3              # interrupted runs after which a job is failed, not reclaimed
MAX_BACKOFF_SECONDS = 300          # worker back-off while the AI service cannot be built
SHUTDOWN_GRACE_SECONDS = 10        # how long shutdown waits for the worker to stop by itself


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def lease_for(read_timeout: float, max_retry_wait: float = 0.0) -> timedelta:
    """
    Worst-case duration of one aspect: every possible attempt at its maximum
    time (backend/ai/timeouts.py), plus recording its outcome, plus the two
    waits that may precede it (our rate limiter and a retry back-off /
    Retry-After, both capped at the task's max_retry_wait_seconds), plus a
    margin. Used as the heartbeat's progress cap.
    """
    per_attempt = max_attempt_seconds(read_timeout) + COMPLETION_MARGIN_SECONDS + 2 * max_retry_wait
    return timedelta(seconds=ATTEMPTS_PER_ASPECT * per_attempt + LEASE_MARGIN_SECONDS)


def task_budget(service: AIService, task_names) -> timedelta:
    """
    The longest ONE run of any of the named tasks may legitimately take with
    the models actually CONFIGURED for them (not the slowest model in the
    catalog). A task whose model is not configured fails before any attempt,
    so only its own timeout counts.

    Every job passes the tasks IT runs (CP14): question generation and answer
    evaluation used to reuse the analysis budget, which is too short whenever
    their own timeout or model override is longer than the analysis tasks'.
    """
    names = list(task_names)
    if not names:
        raise ValueError("task_budget needs at least one task name")
    budgets = []
    for name in names:
        spec = service.tasks.get(name)
        try:
            read_timeout = service.read_timeout(spec, service.resolve_model(spec.name))
        except AIError:
            read_timeout = float(spec.timeout_seconds)
        budgets.append(lease_for(read_timeout, spec.max_retry_wait_seconds))
    return max(budgets)


def aspect_budget(service: AIService) -> timedelta:
    """The heartbeat budget of one analysis aspect: task_budget over the analysis tasks."""
    names = [spec.name for spec in service.tasks.specs() if spec.purpose == "thesis_analysis"]
    return task_budget(service, names) if names else lease_for(120.0)


def default_lease() -> timedelta:
    from backend.config import settings
    return timedelta(seconds=settings.ai_analysis_lease_seconds)


class AnalysisAlreadyRunningError(AppException):
    def __init__(self):
        super().__init__("ANALYSIS_ALREADY_RUNNING",
                         "An analysis of this document is already queued or running.", 409)


def enqueue(document_id: int, aspects: list[str], content_fingerprint: str,
            session_factory=ImmediateSessionLocal, *, kind: str = "analysis") -> AnalysisJob:
    session = session_factory()
    try:
        try:
            with session.begin():
                job = AnalysisJob(document_id=document_id, aspects=list(aspects), status="queued", kind=kind,
                                  content_fingerprint=content_fingerprint, created_at=utcnow())
                session.add(job)
                session.flush()
                return job
        except IntegrityError:
            raise AnalysisAlreadyRunningError() from None
    finally:
        session.close()


def claim_next(lease: timedelta, now: datetime | None = None,
               session_factory=ImmediateSessionLocal, kinds: tuple[str, ...] | None = None) -> tuple[int, str] | None:
    """
    One write transaction: take the oldest queued job, or a running job whose
    lease expired (its worker crashed or hung). On a reclaim, the job's runs
    still 'running' are closed as 'interrupted'; a job that has now been
    interrupted MAX_INTERRUPTIONS times is failed ('repeatedly_interrupted')
    and the next candidate is considered instead. `now` (tests only)
    replaces the clock, which is otherwise read after taking the lock.
    """
    token = secrets.token_hex(16)
    session = session_factory()
    try:
        with session.begin():
            now = now or locked_now(session)
            while True:
                query = select(AnalysisJob).where(
                    (AnalysisJob.status == "queued")
                    | ((AnalysisJob.status == "running") & (AnalysisJob.lease_until < now)))
                if kinds is not None:                 # a worker only claims jobs it can run
                    query = query.where(AnalysisJob.kind.in_(kinds))
                job = session.scalar(query.order_by(AnalysisJob.id).limit(1))
                if job is None:
                    return None
                if job.status == "running":         # reclaimed after a crash or hang
                    session.execute(update(AnalysisRun).where(AnalysisRun.job_id == job.id,
                                                              AnalysisRun.status == "running")
                                    .values(status="failed", error_code="interrupted", finished_at=now))
                    interruptions = session.scalar(select(func.count()).select_from(AnalysisRun).where(
                        AnalysisRun.job_id == job.id, AnalysisRun.error_code == "interrupted"))
                    if interruptions >= MAX_INTERRUPTIONS:
                        job.status, job.owner_token, job.lease_until = "failed", None, None
                        job.finished_at, job.error_code = now, "repeatedly_interrupted"
                        session.flush()
                        logger.warning("Analysis job %s failed: interrupted %s times.", job.id, interruptions)
                        continue
                job.status, job.owner_token, job.lease_until = "running", token, now + lease
                job.started_at = job.started_at or now
                return job.id, token
    finally:
        session.close()


def renew(job_id: int, token: str, lease: timedelta, session_factory=ImmediateSessionLocal) -> bool:
    """
    Extend the lease, ONLY while this worker still owns the job: running,
    same token, lease not yet expired (checked with the time read after the
    write lock is held). Returns False once ownership is lost; a lost or
    expired lease is never regained. Database errors propagate (the
    heartbeat treats them as transient).
    """
    session = session_factory()
    try:
        with session.begin():
            now = locked_now(session)
            result = session.execute(update(AnalysisJob).where(
                AnalysisJob.id == job_id, AnalysisJob.owner_token == token, AnalysisJob.status == "running",
                AnalysisJob.lease_until >= now,
            ).values(lease_until=now + lease))
            return result.rowcount == 1
    finally:
        session.close()


def finish(job_id: int, token: str, status: str, aspects_done: int, error_code: str | None,
           session_factory=ImmediateSessionLocal) -> bool:
    """Record the outcome, only as the current owner with an unexpired lease."""
    session = session_factory()
    try:
        with session.begin():
            now = locked_now(session)
            result = session.execute(update(AnalysisJob).where(
                AnalysisJob.id == job_id, AnalysisJob.owner_token == token, AnalysisJob.status == "running",
                AnalysisJob.lease_until >= now,
            ).values(status=status, owner_token=None, lease_until=None, finished_at=now,
                     aspects_done=aspects_done, error_code=error_code))
            return result.rowcount == 1
    finally:
        session.close()


def release(job_id: int, token: str, session_factory=ImmediateSessionLocal) -> bool:
    """
    Shutdown: give the job back (status 'queued', no owner) so the next
    worker resumes it at once, and close this job's runs still 'running' as
    'worker_stopped' (not counted as interruptions). Only the holder of the
    current owner token can release: a stale worker never alters a newer
    worker's job. An in-flight result of the released worker is rejected by
    fencing afterwards (the job is no longer running under its token).
    """
    session = session_factory()
    try:
        with session.begin():
            now = locked_now(session)
            result = session.execute(update(AnalysisJob).where(
                AnalysisJob.id == job_id, AnalysisJob.owner_token == token, AnalysisJob.status == "running",
            ).values(status="queued", owner_token=None, lease_until=None))
            if result.rowcount != 1:
                return False
            session.execute(update(AnalysisRun).where(AnalysisRun.job_id == job_id,
                                                      AnalysisRun.status == "running")
                            .values(status="failed", error_code="worker_stopped", finished_at=now))
            return True
    finally:
        session.close()


class Heartbeat:
    """
    Keeps one aspect's lease alive while it runs (in a daemon thread).

      * renews every `interval` seconds with the owner token (renew());
      * a renewal that matches no row means ownership is LOST: `lost` is set
        and the heartbeat stops (the runner checks it before calling the
        model; fencing rejects any later write anyway);
      * a database error (e.g. SQLite "database is locked") is TRANSIENT:
        logged by type and retried at the next tick, never reported as lost.
        If it persists until the lease expires, the next successful renewal
        attempt reports the loss;
      * after `cap` (the aspect's worst-case budget) it stops renewing and
        sets `capped`: no meaningful progress, so the lease is allowed to
        expire and the job becomes reclaimable.
    Each renewal uses its own short session; the thread never shares one.
    Use as a context manager; leaving it (or halt()) stops and joins it.
    """

    def __init__(self, job_id: int, token: str, lease: timedelta, interval: float, cap: timedelta,
                 session_factory=ImmediateSessionLocal):
        self.job_id, self.token, self.lease = job_id, token, lease
        self.interval, self.cap_seconds = interval, cap.total_seconds()
        self.session_factory = session_factory
        self.lost, self.capped = threading.Event(), threading.Event()
        self.transient_errors = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"analysis-heartbeat-{job_id}", daemon=True)

    def __enter__(self):
        self._started = time.monotonic()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.halt()
        return False

    def halt(self, timeout: float | None = None) -> bool:
        """Stop renewing and wait for the thread (at most one renewal, i.e. one lock wait, is in flight)."""
        self._stop.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=self.interval + 30 if timeout is None else timeout)
        return not self._thread.is_alive()

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def still_owner(self) -> bool:
        return not self.lost.is_set()

    def _run(self):
        while not self._stop.wait(self.interval):
            if time.monotonic() - self._started >= self.cap_seconds:
                self.capped.set()
                logger.warning("Analysis job %s: aspect exceeded its time budget; lease no longer renewed.",
                               self.job_id)
                return
            try:
                owned = renew(self.job_id, self.token, self.lease, self.session_factory)
            except Exception as error:                   # transient (e.g. database locked): retry next tick
                self.transient_errors += 1
                logger.warning("Analysis job %s: lease renewal failed (%s); retrying.",
                               self.job_id, describe_exception(error))
                continue
            if self._stop.is_set():
                return
            if not owned:
                self.lost.set()
                logger.info("Analysis job %s: ownership lost (lease expired, reclaimed or cancelled).",
                            self.job_id)
                return


@dataclass
class CurrentJob:
    job_id: int
    token: str
    heartbeat: Heartbeat | None = None


class WorkerControl:
    """
    Shared by the worker thread and the app's shutdown: the stop signal, and
    the job the worker currently owns (so shutdown can release it with the
    worker's own token if the worker is stuck in a model call).
    """

    def __init__(self, kinds: tuple[str, ...] | None = None):
        self.stop = threading.Event()
        # Job kinds this worker may claim (None = all). E.g. with AI disabled
        # but literature search enabled, only ("literature",).
        self.kinds = kinds
        self._lock = threading.Lock()
        self._current: CurrentJob | None = None

    def stopping(self) -> bool:
        return self.stop.is_set()

    def set_current(self, job_id: int, token: str) -> None:
        with self._lock:
            self._current = CurrentJob(job_id, token)

    def set_heartbeat(self, heartbeat: Heartbeat | None) -> None:
        with self._lock:
            if self._current is not None:
                self._current.heartbeat = heartbeat

    def clear_current(self) -> None:
        with self._lock:
            self._current = None

    def current(self) -> CurrentJob | None:
        with self._lock:
            return None if self._current is None else CurrentJob(**vars(self._current))


def _completed_for_current_content(job_id: int, aspect: str) -> bool:
    """Has THIS job already produced the current successful analysis of this aspect?"""
    with SessionLocal() as db:
        return db.scalar(select(func.count()).select_from(AnalysisRun)
                         .join(ThesisDocument, ThesisDocument.id == AnalysisRun.document_id)
                         .where(AnalysisRun.job_id == job_id, AnalysisRun.aspect == aspect,
                                AnalysisRun.status == "succeeded",
                                AnalysisRun.content_fingerprint == ThesisDocument.content_fingerprint)) > 0


STOP_OUTCOMES = ("skipped:document_deleted", "skipped:cancelled", "skipped:lease_lost")

# Other job kinds run through the same claim / lease / fencing / shutdown
# machinery; their work is done by a handler registered by their module
# (register_kind). Literature jobs need no AI service.
KIND_HANDLERS: dict = {}
NON_AI_KINDS = ("literature",)


def register_kind(kind: str, handler) -> None:
    if kind not in JOB_KINDS or kind == "analysis":
        raise ValueError(f"unknown or reserved job kind {kind!r}")
    KIND_HANDLERS[kind] = handler


def run_next_job(service, session_factory=ImmediateSessionLocal, now: datetime | None = None,
                 lease: timedelta | None = None, heartbeat_interval: float | None = None,
                 control: WorkerControl | None = None) -> bool:
    """Process one job if any is waiting. Returns True if a job was claimed."""
    control = control or WorkerControl()
    if control.stopping():
        return False
    lease = lease or default_lease()
    interval = heartbeat_interval if heartbeat_interval is not None else lease.total_seconds() / 4
    kinds = control.kinds
    if service is None:                          # no AI service: only jobs that need none
        kinds = tuple(k for k in (kinds or JOB_KINDS) if k in NON_AI_KINDS)
    claimed = claim_next(lease, now, session_factory, kinds)
    if claimed is None:
        return False
    job_id, token = claimed
    control.set_current(job_id, token)
    try:
        session = session_factory()
        try:
            job = session.get(AnalysisJob, job_id)
            if job is None:                      # document deleted right after the claim (cascade)
                logger.info("Analysis job %s stopped: its document was deleted.", job_id)
                return True
            document_id, aspects, kind = job.document_id, list(job.aspects), job.kind
        finally:
            session.close()

        handler = KIND_HANDLERS.get(kind)
        if handler is not None:                  # literature, questions, evaluation
            return handler(job_id=job_id, token=token, lease=lease, interval=interval, control=control,
                           session_factory=session_factory, service=service)
        budget = aspect_budget(service)

        outcomes = []
        for aspect in aspects:
            if control.stopping():               # shutdown: start nothing new, hand the job back
                _release_on_stop(job_id, token, session_factory)
                return True
            if not renew(job_id, token, lease, session_factory):
                logger.info("Analysis job %s stopped: cancelled or ownership lost.", job_id)
                return True
            if _completed_for_current_content(job_id, aspect):   # resumed job: never sent again
                outcomes.append("succeeded")
                continue
            with Heartbeat(job_id, token, lease, interval, budget, session_factory) as heartbeat:
                control.set_heartbeat(heartbeat)
                outcome = analyse_aspect(service, document_id, aspect, job_id, owner_token=token,
                                         still_owner=heartbeat.still_owner, stopping=control.stopping)
            control.set_heartbeat(None)
            if outcome == "skipped:worker_stopped":
                _release_on_stop(job_id, token, session_factory)
                return True
            outcomes.append(outcome)
            if outcome.startswith(STOP_OUTCOMES) or heartbeat.lost.is_set():
                break

        succeeded = sum(1 for outcome in outcomes if outcome == "succeeded")
        if succeeded == len(aspects):
            status, error = "succeeded", None
        elif succeeded:
            status, error = "partially_succeeded", None
        else:
            status = "failed"
            error = next((o.split(":", 1)[1] for o in outcomes if ":" in o), "no_result")[:60]
        if not finish(job_id, token, status, len(outcomes), error, session_factory):
            logger.info("Analysis job %s: outcome not recorded (cancelled or ownership lost).", job_id)
        return True
    finally:
        control.clear_current()


def _release_on_stop(job_id: int, token: str, session_factory) -> None:
    if release(job_id, token, session_factory):
        logger.info("Analysis job %s released at shutdown; it resumes on the next start.", job_id)


class AnalysisWorker:
    """
    The background worker: one DAEMON thread processing jobs one at a time.

    Why a daemon thread (not asyncio.to_thread): a thread started with
    to_thread cannot be cancelled, and Python waits for it at exit, so a
    shutdown would wait for the whole remaining job. A daemon thread with a
    stop signal lets shutdown stop it cooperatively, and never keeps the
    process alive. While the AI service cannot be built (misconfiguration),
    the wait doubles up to max_backoff instead of logging the same error
    every poll.
    """

    def __init__(self, service_factory, poll_seconds: float, max_backoff: float = MAX_BACKOFF_SECONDS,
                 control: WorkerControl | None = None, run=None):
        self.service_factory, self.poll_seconds, self.max_backoff = service_factory, poll_seconds, max_backoff
        self.control = control or WorkerControl()
        self._run = run or run_next_job
        self._thread = threading.Thread(target=self.loop, name="analysis-worker", daemon=True)

    def start(self) -> None:
        self._thread.start()

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def loop(self) -> None:
        service, delay = None, self.poll_seconds
        while not self.control.stopping():
            try:
                if service is None and self.service_factory is not None:
                    service = self.service_factory()
                while not self.control.stopping() and self._run(service, control=self.control):
                    pass
                delay, wait = self.poll_seconds, self.poll_seconds
            except Exception as error:
                logger.error("Analysis worker error (%s); retrying in %.0f s.", describe_exception(error), delay)
                wait, delay = delay, min(delay * 2, self.max_backoff)
            self.control.stop.wait(wait)

    def stop(self, grace: float = SHUTDOWN_GRACE_SECONDS) -> bool:
        """
        Signal the worker and wait up to `grace` seconds for it to stop by
        itself (it releases its job). If it is still busy (a model call in
        flight), release its job with ITS token and stop its heartbeat, then
        return without waiting: the daemon thread cannot keep the process
        alive, and its eventual result is rejected by fencing.
        Returns True if the worker stopped by itself.
        """
        self.control.stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=grace)
        if not self._thread.is_alive():
            return True
        current = self.control.current()
        if current is not None:
            if current.heartbeat is not None:
                current.heartbeat.halt(timeout=10)
            if release(current.job_id, current.token):
                logger.info("Analysis job %s released at shutdown while a model call was in flight; "
                            "its result will not be saved, and the job resumes on the next start.",
                            current.job_id)
        return False
