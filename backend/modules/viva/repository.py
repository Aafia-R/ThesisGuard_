"""
Viva persistence. Evaluation results are saved FENCED by the evaluation
job's owner token (thesis_analysis repository._ownership) inside one BEGIN
IMMEDIATE transaction: the evaluation, the mastery update and the next turn
are written together or not at all.
"""

from datetime import datetime, timezone

from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database.connection import ImmediateSessionLocal
from backend.modules.thesis_analysis.jobs import AnalysisAlreadyRunningError
from backend.modules.thesis_analysis.models import AnalysisJob
from backend.modules.thesis_analysis.repository import _ownership, locked_now
from backend.modules.viva.models import VivaSession, VivaTurn
from backend.shared.exceptions import AppException


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SessionOpenError(AppException):
    def __init__(self):
        super().__init__("VIVA_SESSION_OPEN", "A viva session is already open for this document: finish or end it first.",
                         409)


def turns_of(db: Session, session_id: int) -> list[VivaTurn]:
    return list(db.scalars(select(VivaTurn).where(VivaTurn.session_id == session_id).order_by(VivaTurn.position)))


def create_session(*, document_id: int, set_id: int, content_fingerprint: str, config: dict, mastery: dict,
                   first_turn: dict, session_factory=ImmediateSessionLocal) -> int:
    session = session_factory()
    try:
        try:
            with session.begin():
                now = locked_now(session)
                viva = VivaSession(document_id=document_id, set_id=set_id, status="active", config=config,
                                   mastery=mastery, observations={}, notices=[], turns_used=1,
                                   content_fingerprint=content_fingerprint, created_at=now, updated_at=now)
                session.add(viva)
                session.flush()
                session.add(VivaTurn(document_id=document_id, session_id=viva.id, position=0,
                                     evaluation_status="awaiting_answer", created_at=now, **first_turn))
                return viva.id
        except IntegrityError:
            raise SessionOpenError() from None
    finally:
        session.close()


def submit_answer(*, viva_id: int, turn_id: int, answer: str, session_factory=ImmediateSessionLocal) -> int:
    """Store the answer and enqueue its evaluation job, in ONE transaction. Returns the job id."""
    session = session_factory()
    try:
        try:
            with session.begin():
                now = locked_now(session)
                viva = session.get(VivaSession, viva_id)
                turn = session.get(VivaTurn, turn_id)
                last = session.scalar(select(VivaTurn).where(VivaTurn.session_id == viva_id)
                                      .order_by(VivaTurn.position.desc()).limit(1))
                if viva is None or viva.status != "active" or turn is None or turn.session_id != viva_id \
                        or last is None or last.id != turn.id or turn.evaluation_status not in ("awaiting_answer",
                                                                                                "failed"):
                    raise AppException("VIVA_TURN_NOT_OPEN", "This question is not waiting for an answer.", 409)
                job = AnalysisJob(document_id=viva.document_id, aspects=["evaluation"], kind="evaluation",
                                  status="queued", content_fingerprint=viva.content_fingerprint, created_at=now)
                session.add(job)
                session.flush()
                turn.answer_text, turn.answered_at, turn.job_id = answer, now, job.id
                turn.evaluation_status, turn.error_code = "queued", None
                viva.status, viva.updated_at = "evaluating", now
                return job.id
        except IntegrityError:
            raise AnalysisAlreadyRunningError() from None
    finally:
        session.close()


def turn_for_job(job_id: int, session_factory=ImmediateSessionLocal) -> VivaTurn | None:
    session = session_factory()
    try:
        return session.scalar(select(VivaTurn).where(VivaTurn.job_id == job_id))
    finally:
        session.close()


def start_evaluation(turn_id: int, job_id: int, token: str, session_factory=ImmediateSessionLocal) -> int | None:
    session = session_factory()
    try:
        with session.begin():
            if _ownership(session, job_id, token) != "owned":
                return None
            turn = session.get(VivaTurn, turn_id)
            if turn is None or turn.job_id != job_id or turn.evaluation_status not in ("queued", "running"):
                return None
            turn.evaluation_status, turn.attempts = "running", turn.attempts + 1
            return turn.attempts
    finally:
        session.close()


def requeue_evaluation(turn_id: int, session_factory=ImmediateSessionLocal) -> None:
    session = session_factory()
    try:
        with session.begin():
            session.execute(update(VivaTurn).where(VivaTurn.id == turn_id, VivaTurn.evaluation_status == "running")
                            .values(evaluation_status="queued"))
    finally:
        session.close()


def fail_evaluation(turn_id: int, error_code: str, job_id: int, token: str,
                    session_factory=ImmediateSessionLocal) -> bool:
    """Fenced: the turn can be answered again (the answer is kept until then)."""
    session = session_factory()
    try:
        with session.begin():
            if _ownership(session, job_id, token) != "owned":
                return False
            turn = session.get(VivaTurn, turn_id)
            viva = session.get(VivaSession, turn.session_id)
            now = locked_now(session)
            turn.evaluation_status, turn.error_code = "failed", error_code[:60]
            if viva.status == "evaluating":
                viva.status, viva.updated_at = "active", now
            return True
    finally:
        session.close()


def save_evaluation(*, turn_id: int, job_id: int, token: str, evaluation: dict | None, mastery: dict,
                    observations: dict, next_turn: dict | None, notices: list[str],
                    session_factory=ImmediateSessionLocal) -> bool:
    """
    Fenced, one transaction: the turn's evaluation (or 'skipped_invalid' when
    evaluation is None), the session's mastery and observations, and either
    the next turn or the session's completion.
    """
    session = session_factory()
    try:
        with session.begin():
            if _ownership(session, job_id, token) != "owned":
                return False
            turn = session.get(VivaTurn, turn_id)
            viva = session.get(VivaSession, turn.session_id)
            if turn.evaluation_status != "running" or viva.status != "evaluating":
                return False
            now = locked_now(session)
            if evaluation is None:
                turn.evaluation_status = "skipped_invalid"
            else:
                turn.evaluation_status, turn.evaluated_at = "evaluated", now
                for name, value in evaluation.items():
                    setattr(turn, name, value)
            viva.mastery, viva.observations = mastery, observations
            viva.notices = [*viva.notices, *[n for n in notices if n not in viva.notices]]
            viva.updated_at = now
            if next_turn is None:
                viva.status, viva.finished_at = "completed", now
            else:
                session.add(VivaTurn(document_id=viva.document_id, session_id=viva.id, position=turn.position + 1,
                                     evaluation_status="awaiting_answer", created_at=now, **next_turn))
                viva.status, viva.turns_used = "active", viva.turns_used + 1
            return True
    finally:
        session.close()


def end_session(viva_id: int, session_factory=ImmediateSessionLocal) -> None:
    """Owner request: end now (an evaluation in progress is cancelled and never saved)."""
    session = session_factory()
    try:
        with session.begin():
            now = locked_now(session)
            viva = session.get(VivaSession, viva_id)
            if viva.status not in ("active", "evaluating"):
                return
            job_ids = select(VivaTurn.job_id).where(VivaTurn.session_id == viva_id, VivaTurn.job_id.is_not(None))
            session.execute(update(AnalysisJob).where(AnalysisJob.id.in_(job_ids),
                                                      AnalysisJob.status.in_(("queued", "running")))
                            .values(status="cancelled", owner_token=None, lease_until=None, finished_at=now,
                                    error_code="cancelled_by_owner"))
            session.execute(update(VivaTurn).where(VivaTurn.session_id == viva_id,
                                                   VivaTurn.evaluation_status.in_(("queued", "running")))
                            .values(evaluation_status="failed", error_code="session_ended"))
            viva.status, viva.finished_at, viva.updated_at = "ended_by_student", now, now
    finally:
        session.close()


def delete_content(document_id: int, session_factory=ImmediateSessionLocal) -> int:
    """Owner request: cancel an active evaluation job and delete every viva session of the document."""
    session = session_factory()
    try:
        with session.begin():
            now = locked_now(session)
            session.execute(update(AnalysisJob).where(
                AnalysisJob.document_id == document_id, AnalysisJob.kind == "evaluation",
                AnalysisJob.status.in_(("queued", "running"))
            ).values(status="cancelled", owner_token=None, lease_until=None, finished_at=now,
                     error_code="cancelled_by_owner"))
            session.execute(delete(VivaTurn).where(VivaTurn.document_id == document_id))
            return session.execute(delete(VivaSession).where(VivaSession.document_id == document_id)).rowcount
    finally:
        session.close()
