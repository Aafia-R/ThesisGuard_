"""
Retention for viva questions, sessions, answers and feedback (final CP10-CP11
hardening, L4). Run by the existing maintenance system
(ai_governance/maintenance.py): each function handles ONE batch inside the
caller's BEGIN IMMEDIATE transaction (lease-checked), returns the rows it
handled, and is safe to run again and again (it only selects rows that still
need the action). Nothing is ever logged except counts.

Policy (existing timestamps only; no schema change):
  1. end_abandoned_sessions   open sessions (active/evaluating) whose
                              updated_at is older than 30 days are ended with
                              the student-ended status; a pending evaluation
                              job is cancelled and its turn marked failed.
  2. minimise_old_answers     answers older than 90 days (answered_at) are
                              replaced by ANSWER_MARKER; the AI feedback on
                              them is replaced too (it may quote the answer).
                              Outcome, addressed points and mastery stay, so
                              progress history survives.
  3. purge_finished_sessions  completed / student-ended sessions finished
                              more than 180 days ago are deleted with all
                              their turns.
  4. purge_unused_question_sets  superseded / failed question sets finished
                              more than 30 days ago that NO remaining viva
                              session uses are deleted with their candidates,
                              evidence and references. The current set
                              (succeeded) is never purged; a set used by a
                              session lives as long as the session.
The order matters: step 3 runs before step 4, and step 4's "unused" check
runs in the same transaction as its delete, so a set still used by a
retained session can never be deleted.

"Older than" is strict: a row exactly at the boundary is kept until the next run.
Existing database BACKUPS are not touched by any of this (see README).
"""

from datetime import datetime, timedelta

from sqlalchemy import delete, exists, select, update
from sqlalchemy.orm import Session

from backend.modules.thesis_analysis.models import AnalysisJob
from backend.modules.viva.models import VivaSession, VivaTurn
from backend.modules.viva_questions.models import QuestionCandidate, QuestionSet

ABANDONED_AFTER = timedelta(days=30)
ANSWER_RETENTION = timedelta(days=90)
SESSION_RETENTION = timedelta(days=180)
UNUSED_SET_RETENTION = timedelta(days=30)
ANSWER_MARKER = "[removed after 90 days]"
ABANDONED_NOTICE = "This session was ended automatically after 30 days without activity."


def end_abandoned_sessions(session: Session, now: datetime, limit: int) -> int:
    sessions = list(session.scalars(select(VivaSession).where(
        VivaSession.status.in_(("active", "evaluating")),
        VivaSession.updated_at < now - ABANDONED_AFTER).order_by(VivaSession.id).limit(limit)))
    for viva in sessions:
        pending_jobs = select(VivaTurn.job_id).where(VivaTurn.session_id == viva.id, VivaTurn.job_id.is_not(None))
        session.execute(update(AnalysisJob).where(AnalysisJob.id.in_(pending_jobs),
                                                  AnalysisJob.status.in_(("queued", "running")))
                        .values(status="cancelled", owner_token=None, lease_until=None, finished_at=now,
                                error_code="session_abandoned"))
        session.execute(update(VivaTurn).where(VivaTurn.session_id == viva.id,
                                               VivaTurn.evaluation_status.in_(("queued", "running")))
                        .values(evaluation_status="failed", error_code="session_abandoned"))
        viva.status, viva.finished_at, viva.updated_at = "ended_by_student", now, now
        if ABANDONED_NOTICE not in viva.notices:
            viva.notices = [*viva.notices, ABANDONED_NOTICE]
    return len(sessions)


def minimise_old_answers(session: Session, now: datetime, limit: int) -> int:
    ids = select(VivaTurn.id).where(
        VivaTurn.answered_at < now - ANSWER_RETENTION,
        VivaTurn.answer_text.is_not(None),
        VivaTurn.answer_text != ANSWER_MARKER,
        VivaTurn.evaluation_status.not_in(("queued", "running")),     # never under an evaluation in flight
    ).order_by(VivaTurn.id).limit(limit)
    ids = list(session.scalars(ids))
    if ids:
        session.execute(update(VivaTurn).where(VivaTurn.id.in_(ids)).values(answer_text=ANSWER_MARKER))
        session.execute(update(VivaTurn).where(VivaTurn.id.in_(ids), VivaTurn.feedback.is_not(None))
                        .values(feedback=ANSWER_MARKER))
    return len(ids)


def purge_finished_sessions(session: Session, now: datetime, limit: int) -> int:
    ids = list(session.scalars(select(VivaSession.id).where(
        VivaSession.status.in_(("completed", "ended_by_student")),
        VivaSession.finished_at < now - SESSION_RETENTION).order_by(VivaSession.id).limit(limit)))
    if ids:
        session.execute(delete(VivaTurn).where(VivaTurn.session_id.in_(ids)))
        session.execute(delete(VivaSession).where(VivaSession.id.in_(ids)))
    return len(ids)


def purge_unused_question_sets(session: Session, now: datetime, limit: int) -> int:
    used = exists().where(VivaSession.set_id == QuestionSet.id)
    ids = list(session.scalars(select(QuestionSet.id).where(
        QuestionSet.status.in_(("superseded", "failed")),
        QuestionSet.finished_at < now - UNUSED_SET_RETENTION,
        ~used).order_by(QuestionSet.id).limit(limit)))
    if ids:
        # candidates cascade to their evidence and references (composite FKs)
        session.execute(delete(QuestionCandidate).where(QuestionCandidate.set_id.in_(ids)))
        session.execute(delete(QuestionSet).where(QuestionSet.id.in_(ids)))
    return len(ids)
