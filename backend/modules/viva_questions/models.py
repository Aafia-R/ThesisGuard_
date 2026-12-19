"""
Viva question tables (CP10b).

  question_sets        one generation + selection request for a document
                       (job kind 'questions'), with the versioned CSP
                       configuration, which aspects are done (resumable),
                       deterministic coverage counts, relaxations and notices.
                       The LATEST succeeded set is current; older succeeded
                       sets become 'superseded' (kept: viva sessions refer to
                       them) and are deleted with the document or by the owner.
  question_candidates  every candidate that passed grounding and the rules;
                       `selected` / `selection_rank` record the CSP's choice.
                       Text is AI-generated from confidential thesis text:
                       owner-only, never logged.
  question_evidence    the located thesis quotes of a candidate (page,
                       offsets, quote hash; the text itself is always re-sliced
                       from the CURRENT page, never stored twice).
  question_references  cited literature works: (work_document_id, work_id),
                       a composite FK to a work of the SAME document (both SET
                       NULL if the work is deleted, which invalidates the
                       candidate; a CHECK keeps work_document_id = document_id), the
                       basis, the hash of the work's metadata when cited, and
                       the hash of an abstract quote.

Composite foreign keys keep every row inside its own document; everything
is deleted with the document (ON DELETE CASCADE).
"""

from datetime import datetime

from sqlalchemy import (
    JSON, CheckConstraint, ForeignKey, ForeignKeyConstraint, Index, Integer, String, Text, UniqueConstraint, text)
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base
from backend.database.checks import is_int, lower_hex
from backend.database.types import UTCDateTime
from backend.modules.viva_questions.categories import ALL_CATEGORIES, DIFFICULTIES, EXAMINERS

SET_STATUSES = ("queued", "running", "succeeded", "superseded", "failed", "cancelled")
BASES = ("metadata", "abstract")


def _values(values) -> str:
    return "(" + ",".join(f"'{value}'" for value in values) + ")"


def _json(column: str, kind: str) -> str:
    return f"json_valid({column}) AND json_type({column}) = '{kind}'"


class QuestionSet(Base):
    __tablename__ = "question_sets"
    __table_args__ = (
        UniqueConstraint("document_id", "id", name="uq_question_sets_document_id_id"),
        CheckConstraint(f"status IN {_values(SET_STATUSES)}", name="ck_question_sets_status"),
        CheckConstraint(_json("aspects", "array") + " AND json_array_length(aspects) >= 1",
                        name="ck_question_sets_aspects"),
        CheckConstraint(_json("aspects_done", "array"), name="ck_question_sets_aspects_done"),
        CheckConstraint(_json("csp_config", "object"), name="ck_question_sets_csp_config"),
        CheckConstraint(_json("coverage", "object"), name="ck_question_sets_coverage"),
        CheckConstraint(_json("relaxed", "array"), name="ck_question_sets_relaxed"),
        CheckConstraint(_json("notices", "array"), name="ck_question_sets_notices"),
        CheckConstraint(lower_hex("content_fingerprint", 64), name="ck_question_sets_content_fp"),
        CheckConstraint("use_literature IN (0, 1)", name="ck_question_sets_use_literature"),
        CheckConstraint(f"{is_int('attempts')} AND attempts >= 0", name="ck_question_sets_attempts"),
        CheckConstraint(f"{is_int('selected_count')} AND selected_count >= 0", name="ck_question_sets_selected"),
        CheckConstraint("status != 'failed' OR error_code IS NOT NULL", name="ck_question_sets_error"),
        Index("ix_question_sets_document_id_status", "document_id", "status"),
        Index("uq_question_sets_one_current", "document_id", unique=True, sqlite_where=text("status = 'succeeded'")),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    job_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("analysis_jobs.id", ondelete="SET NULL"),
                                               nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    aspects: Mapped[list] = mapped_column(JSON, nullable=False)
    aspects_done: Mapped[list] = mapped_column(JSON, nullable=False)
    use_literature: Mapped[int] = mapped_column(Integer, nullable=False)
    content_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    csp_config: Mapped[dict] = mapped_column(JSON, nullable=False)
    coverage: Mapped[dict] = mapped_column(JSON, nullable=False)
    relaxed: Mapped[list] = mapped_column(JSON, nullable=False)
    notices: Mapped[list] = mapped_column(JSON, nullable=False)
    selected_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    error_code: Mapped[str | None] = mapped_column(String(60), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class QuestionCandidate(Base):
    __tablename__ = "question_candidates"
    __table_args__ = (
        ForeignKeyConstraint(["document_id", "set_id"], ["question_sets.document_id", "question_sets.id"],
                             name="fk_question_candidates_set", ondelete="CASCADE"),
        UniqueConstraint("document_id", "id", name="uq_question_candidates_document_id_id"),
        UniqueConstraint("set_id", "aspect", "position", name="uq_question_candidates_set_aspect_position"),
        CheckConstraint(f"category IN {_values(ALL_CATEGORIES)}", name="ck_question_candidates_category"),
        CheckConstraint(f"difficulty IN {_values(DIFFICULTIES)}", name="ck_question_candidates_difficulty"),
        CheckConstraint(f"examiner IN {_values(EXAMINERS)}", name="ck_question_candidates_examiner"),
        CheckConstraint(f"{is_int('position')} AND position >= 0", name="ck_question_candidates_position"),
        CheckConstraint("length(text) BETWEEN 20 AND 400", name="ck_question_candidates_text"),
        CheckConstraint("length(examiner_reasoning) BETWEEN 1 AND 600", name="ck_question_candidates_reasoning"),
        CheckConstraint(_json("expected_answer_points", "array"), name="ck_question_candidates_points"),
        CheckConstraint(_json("rubric", "object"), name="ck_question_candidates_rubric"),
        CheckConstraint(_json("follow_ups", "array"), name="ck_question_candidates_follow_ups"),
        CheckConstraint("selected IN (0, 1)", name="ck_question_candidates_selected"),
        CheckConstraint("(selected = 1) = (selection_rank IS NOT NULL)", name="ck_question_candidates_rank"),
        Index("ix_question_candidates_set_id", "set_id"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    set_id: Mapped[int] = mapped_column(Integer, nullable=False)
    aspect: Mapped[str] = mapped_column(String(40), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String(40), nullable=False)
    difficulty: Mapped[str] = mapped_column(String(20), nullable=False)
    examiner: Mapped[str] = mapped_column(String(40), nullable=False)
    examiner_reasoning: Mapped[str] = mapped_column(Text, nullable=False)
    literature_link: Mapped[str | None] = mapped_column(Text, nullable=True)
    expected_answer_points: Mapped[list] = mapped_column(JSON, nullable=False)
    rubric: Mapped[dict] = mapped_column(JSON, nullable=False)
    follow_ups: Mapped[list] = mapped_column(JSON, nullable=False)
    selected: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    selection_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)


class QuestionEvidence(Base):
    __tablename__ = "question_evidence"
    __table_args__ = (
        ForeignKeyConstraint(["document_id", "candidate_id"],
                             ["question_candidates.document_id", "question_candidates.id"],
                             name="fk_question_evidence_candidate", ondelete="CASCADE"),
        UniqueConstraint("candidate_id", "position", name="uq_question_evidence_candidate_position"),
        CheckConstraint(f"{is_int('page_number')} AND page_number >= 1", name="ck_question_evidence_page"),
        CheckConstraint(f"{is_int('start_offset')} AND {is_int('end_offset')} AND start_offset >= 0 "
                        "AND end_offset > start_offset", name="ck_question_evidence_offsets"),
        CheckConstraint(lower_hex("quote_sha256", 64), name="ck_question_evidence_quote_sha256"),
        CheckConstraint(f"{is_int('position')} AND position >= 0", name="ck_question_evidence_position"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    candidate_id: Mapped[int] = mapped_column(Integer, nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    quote_sha256: Mapped[str] = mapped_column(String(64), nullable=False)


class QuestionReference(Base):
    __tablename__ = "question_references"
    __table_args__ = (
        ForeignKeyConstraint(["document_id", "candidate_id"],
                             ["question_candidates.document_id", "question_candidates.id"],
                             name="fk_question_references_candidate", ondelete="CASCADE"),
        UniqueConstraint("candidate_id", "position", name="uq_question_references_candidate_position"),
        CheckConstraint(f"basis IN {_values(BASES)}", name="ck_question_references_basis"),
        CheckConstraint(lower_hex("work_metadata_sha256", 64), name="ck_question_references_metadata"),
        CheckConstraint(f"abstract_quote_sha256 IS NULL OR ({lower_hex('abstract_quote_sha256', 64)})",
                        name="ck_question_references_quote"),
        CheckConstraint("basis = 'abstract' OR abstract_quote_sha256 IS NULL", name="ck_question_references_quote_basis"),
        CheckConstraint(f"{is_int('position')} AND position >= 0", name="ck_question_references_position"),
        # L1: a cited work must belong to the SAME document. The composite FK
        # targets literature_works(document_id, id); ON DELETE SET NULL clears
        # BOTH nullable columns (never document_id), so deleting a work still
        # works and invalidates the citing question.
        ForeignKeyConstraint(["work_document_id", "work_id"], ["literature_works.document_id", "literature_works.id"],
                             name="fk_question_references_work", ondelete="SET NULL"),
        CheckConstraint("(work_id IS NULL) = (work_document_id IS NULL)", name="ck_question_references_work_pair"),
        CheckConstraint("work_document_id IS NULL OR work_document_id = document_id",
                        name="ck_question_references_work_document"),
        Index("ix_question_references_work", "work_document_id", "work_id"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    candidate_id: Mapped[int] = mapped_column(Integer, nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    work_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    work_document_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    basis: Mapped[str] = mapped_column(String(20), nullable=False)
    work_metadata_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    abstract_quote_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
