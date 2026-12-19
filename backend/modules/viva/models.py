"""
Viva tables (CP11).

  viva_sessions  one adaptive viva on one question set: the versioned
                 configuration (BKT parameters, utility weights, depth, turn
                 budget), the current mastery estimate per aspect, and the
                 outcome counts. At most one open session per document.
  viva_turns     each question or follow-up asked: why Expectimax chose it
                 (decision), the student's answer (PERSONAL data), the
                 evaluation (outcome, addressed points, feedback) and the
                 mastery before/after. Answers and feedback are owner-only and
                 never logged.

A session belongs to its question set (composite FK, CASCADE): deleting the
questions or the document deletes its sessions.
"""

from datetime import datetime

from sqlalchemy import (
    JSON, CheckConstraint, Float, ForeignKey, ForeignKeyConstraint, Index, Integer, String, Text, UniqueConstraint,
    text)
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base
from backend.database.checks import is_int, lower_hex
from backend.database.types import UTCDateTime

SESSION_STATUSES = ("active", "evaluating", "completed", "ended_by_student")
TURN_KINDS = ("question", "follow_up")
EVALUATION_STATUSES = ("awaiting_answer", "queued", "running", "evaluated", "failed", "skipped_invalid")
OUTCOMES = ("strong", "partial", "weak")
MAX_ANSWER_CHARS = 4000


def _values(values) -> str:
    return "(" + ",".join(f"'{value}'" for value in values) + ")"


def _json(column: str, kind: str) -> str:
    return f"json_valid({column}) AND json_type({column}) = '{kind}'"


def _probability(column: str) -> str:
    return f"{column} IS NULL OR ({column} >= 0 AND {column} <= 1)"


class VivaSession(Base):
    __tablename__ = "viva_sessions"
    __table_args__ = (
        ForeignKeyConstraint(["document_id", "set_id"], ["question_sets.document_id", "question_sets.id"],
                             name="fk_viva_sessions_set", ondelete="CASCADE"),
        UniqueConstraint("document_id", "id", name="uq_viva_sessions_document_id_id"),
        CheckConstraint(f"status IN {_values(SESSION_STATUSES)}", name="ck_viva_sessions_status"),
        CheckConstraint(_json("config", "object"), name="ck_viva_sessions_config"),
        CheckConstraint(_json("mastery", "object"), name="ck_viva_sessions_mastery"),
        CheckConstraint(_json("observations", "object"), name="ck_viva_sessions_observations"),
        CheckConstraint(_json("notices", "array"), name="ck_viva_sessions_notices"),
        CheckConstraint(lower_hex("content_fingerprint", 64), name="ck_viva_sessions_content_fp"),
        CheckConstraint(f"{is_int('turns_used')} AND turns_used >= 0", name="ck_viva_sessions_turns"),
        CheckConstraint("(status IN ('completed','ended_by_student')) = (finished_at IS NOT NULL)",
                        name="ck_viva_sessions_finished"),
        Index("uq_viva_sessions_one_open", "document_id", unique=True,
              sqlite_where=text("status IN ('active','evaluating')")),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    set_id: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    config: Mapped[dict] = mapped_column(JSON, nullable=False)
    mastery: Mapped[dict] = mapped_column(JSON, nullable=False)
    observations: Mapped[dict] = mapped_column(JSON, nullable=False)
    notices: Mapped[list] = mapped_column(JSON, nullable=False)
    turns_used: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    content_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class VivaTurn(Base):
    __tablename__ = "viva_turns"
    __table_args__ = (
        ForeignKeyConstraint(["document_id", "session_id"], ["viva_sessions.document_id", "viva_sessions.id"],
                             name="fk_viva_turns_session", ondelete="CASCADE"),
        ForeignKeyConstraint(["document_id", "candidate_id"],
                             ["question_candidates.document_id", "question_candidates.id"],
                             name="fk_viva_turns_candidate", ondelete="CASCADE"),
        UniqueConstraint("session_id", "position", name="uq_viva_turns_session_position"),
        CheckConstraint(f"kind IN {_values(TURN_KINDS)}", name="ck_viva_turns_kind"),
        CheckConstraint("(kind = 'follow_up') = (follow_up_index IS NOT NULL)", name="ck_viva_turns_follow_up"),
        CheckConstraint(f"follow_up_index IS NULL OR ({is_int('follow_up_index')} AND follow_up_index >= 0)",
                        name="ck_viva_turns_follow_up_index"),
        CheckConstraint(f"{is_int('position')} AND position >= 0", name="ck_viva_turns_position"),
        CheckConstraint(f"evaluation_status IN {_values(EVALUATION_STATUSES)}", name="ck_viva_turns_evaluation"),
        CheckConstraint(f"outcome IS NULL OR outcome IN {_values(OUTCOMES)}", name="ck_viva_turns_outcome"),
        CheckConstraint("(evaluation_status = 'evaluated') = (outcome IS NOT NULL)", name="ck_viva_turns_evaluated"),
        CheckConstraint(f"answer_text IS NULL OR length(answer_text) BETWEEN 1 AND {MAX_ANSWER_CHARS}",
                        name="ck_viva_turns_answer"),
        CheckConstraint("evaluation_status = 'awaiting_answer' OR answer_text IS NOT NULL",
                        name="ck_viva_turns_answer_required"),
        CheckConstraint("length(prompt_text) BETWEEN 1 AND 400", name="ck_viva_turns_prompt"),
        CheckConstraint("feedback IS NULL OR length(feedback) BETWEEN 1 AND 600", name="ck_viva_turns_feedback"),
        CheckConstraint("addressed_points IS NULL OR (" + _json("addressed_points", "array") + ")",
                        name="ck_viva_turns_addressed"),
        CheckConstraint(_json("decision", "object"), name="ck_viva_turns_decision"),
        CheckConstraint("acknowledged_limitation IS NULL OR acknowledged_limitation IN (0, 1)",
                        name="ck_viva_turns_limitation"),
        CheckConstraint(_probability("mastery_before"), name="ck_viva_turns_mastery_before"),
        CheckConstraint(_probability("mastery_after"), name="ck_viva_turns_mastery_after"),
        CheckConstraint(f"{is_int('attempts')} AND attempts >= 0", name="ck_viva_turns_attempts"),
        Index("ix_viva_turns_job_id", "job_id"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    session_id: Mapped[int] = mapped_column(Integer, nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    candidate_id: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    follow_up_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    aspect: Mapped[str] = mapped_column(String(40), nullable=False)
    examiner: Mapped[str] = mapped_column(String(40), nullable=False)
    prompt_text: Mapped[str] = mapped_column(Text, nullable=False)
    decision: Mapped[dict] = mapped_column(JSON, nullable=False)
    answer_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    answered_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    job_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("analysis_jobs.id", ondelete="SET NULL"),
                                               nullable=True)
    evaluation_status: Mapped[str] = mapped_column(String(20), nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    outcome: Mapped[str | None] = mapped_column(String(10), nullable=True)
    addressed_points: Mapped[list | None] = mapped_column(JSON, nullable=True)
    feedback: Mapped[str | None] = mapped_column(Text, nullable=True)
    acknowledged_limitation: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mastery_before: Mapped[float | None] = mapped_column(Float, nullable=True)
    mastery_after: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(60), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    evaluated_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
