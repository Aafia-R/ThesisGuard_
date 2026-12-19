"""
Analysis tables (CP8).

  analysis_jobs      a request to analyse some aspects of one document
                     (background worker, lease + owner token, one active job
                     per document)
  analysis_runs      MINIMAL METADATA of each attempt to analyse one aspect
                     (versions, model, status, deterministic coverage counts;
                     never thesis text). Kept for reproducibility/diagnostics.
  analysis_items     the generated statements of a SUCCESSFUL run. Only the
                     latest successful run per (document, aspect) keeps
                     items; superseded/stale content is deleted (D6).
  analysis_evidence  validated evidence spans of an item.

Provenance is enforced by composite foreign keys: an item references the
exact run (and aspect) that generated it, within the SAME document; evidence
references its item within the same document. Every table is deleted with
its document (ON DELETE CASCADE). Statements and reasoning are AI-generated
from confidential thesis text: confidential, owner-only, never logged.
"""

from datetime import datetime

from sqlalchemy import (
    JSON,
    CheckConstraint,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base
from backend.database.checks import is_int, lower_hex
from backend.database.types import UTCDateTime
from backend.modules.thesis_analysis.aspects import ALL_KINDS, ALL_STATUSES, ASPECTS, CONFIDENCES


def _values(values) -> str:
    return "(" + ",".join(f"'{value}'" for value in values) + ")"


ASPECTS_SQL = _values(ASPECTS)
JOB_STATUSES = ("queued", "running", "succeeded", "partially_succeeded", "failed", "cancelled")
# What a job does (CP10a). All planned kinds are allowed from the start, so
# later checkpoints never need to rebuild this table to change the CHECK.
JOB_KINDS = ("analysis", "literature", "questions", "evaluation")
RUN_STATUSES = ("running", "succeeded", "failed", "discarded_content_changed", "superseded",
                "stale_purged", "deleted_by_owner")


class AnalysisJob(Base):
    __tablename__ = "analysis_jobs"
    __table_args__ = (
        CheckConstraint(f"status IN {_values(JOB_STATUSES)}", name="ck_analysis_jobs_status"),
        CheckConstraint("json_valid(aspects) AND json_type(aspects) = 'array' AND json_array_length(aspects) >= 1",
                        name="ck_analysis_jobs_aspects"),
        CheckConstraint(lower_hex("content_fingerprint", 64), name="ck_analysis_jobs_content_fp"),
        CheckConstraint(f"owner_token IS NULL OR ({lower_hex('owner_token', 32)})", name="ck_analysis_jobs_token"),
        CheckConstraint("(owner_token IS NULL) = (lease_until IS NULL)", name="ck_analysis_jobs_lease_pair"),
        CheckConstraint("status = 'running' OR owner_token IS NULL", name="ck_analysis_jobs_lease_only_running"),
        CheckConstraint(f"{is_int('aspects_done')} AND aspects_done >= 0", name="ck_analysis_jobs_done"),
        CheckConstraint(f"kind IN {_values(JOB_KINDS)}", name="ck_analysis_jobs_kind"),
        Index("uq_analysis_jobs_one_active", "document_id", unique=True,
              sqlite_where=text("status IN ('queued','running')")),
        Index("ix_analysis_jobs_status_id", "status", "id"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    aspects: Mapped[list] = mapped_column(JSON, nullable=False)
    kind: Mapped[str] = mapped_column(String(20), nullable=False, server_default="analysis")
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    content_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    owner_token: Mapped[str | None] = mapped_column(String(32), nullable=True)
    lease_until: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    aspects_done: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    error_code: Mapped[str | None] = mapped_column(String(60), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"
    __table_args__ = (
        UniqueConstraint("document_id", "id", "aspect", name="uq_analysis_runs_document_id_id_aspect"),
        CheckConstraint(f"aspect IN {ASPECTS_SQL}", name="ck_analysis_runs_aspect"),
        CheckConstraint(f"status IN {_values(RUN_STATUSES)}", name="ck_analysis_runs_status"),
        CheckConstraint(f"{is_int('task_version')} AND task_version >= 1", name="ck_analysis_runs_task_version"),
        CheckConstraint(lower_hex("content_fingerprint", 64), name="ck_analysis_runs_content_fp"),
        CheckConstraint(lower_hex("structure_fingerprint", 64), name="ck_analysis_runs_structure_fp"),
        CheckConstraint(f"{is_int('chunker_version')} AND chunker_version >= 1", name="ck_analysis_runs_chunker"),
        CheckConstraint(f"request_id IS NULL OR ({lower_hex('request_id', 32)})", name="ck_analysis_runs_request_id"),
        CheckConstraint("coverage IS NULL OR (json_valid(coverage) AND json_type(coverage) = 'object')",
                        name="ck_analysis_runs_coverage"),
        CheckConstraint("(status IN ('failed','discarded_content_changed')) = (error_code IS NOT NULL)",
                        name="ck_analysis_runs_error_code"),
        CheckConstraint("(status = 'running') = (finished_at IS NULL)", name="ck_analysis_runs_finished"),
        Index("uq_analysis_runs_one_succeeded", "document_id", "aspect", unique=True,
              sqlite_where=text("status = 'succeeded'")),
        Index("ix_analysis_runs_job_id", "job_id"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    job_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("analysis_jobs.id", ondelete="SET NULL"),
                                               nullable=True)
    aspect: Mapped[str] = mapped_column(String(40), nullable=False)
    task: Mapped[str] = mapped_column(String(80), nullable=False)
    task_version: Mapped[int] = mapped_column(Integer, nullable=False)
    content_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    structure_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    chunker_version: Mapped[int] = mapped_column(Integer, nullable=False)
    model_key: Mapped[str | None] = mapped_column(String(100), nullable=True)
    destination: Mapped[str | None] = mapped_column(String(60), nullable=True)
    request_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(60), nullable=True)
    coverage: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class AnalysisItem(Base):
    __tablename__ = "analysis_items"
    __table_args__ = (
        ForeignKeyConstraint(["document_id", "run_id", "aspect"],
                             ["analysis_runs.document_id", "analysis_runs.id", "analysis_runs.aspect"],
                             name="fk_analysis_items_run", ondelete="CASCADE"),
        UniqueConstraint("document_id", "id", name="uq_analysis_items_document_id_id"),
        UniqueConstraint("run_id", "position", name="uq_analysis_items_run_id_position"),
        CheckConstraint(f"aspect IN {ASPECTS_SQL}", name="ck_analysis_items_aspect"),
        CheckConstraint(f"kind IN {_values(ALL_KINDS)}", name="ck_analysis_items_kind"),
        CheckConstraint(f"status IN {_values(ALL_STATUSES)}", name="ck_analysis_items_status"),
        CheckConstraint(f"{is_int('position')} AND position >= 0", name="ck_analysis_items_position"),
        CheckConstraint("length(statement) BETWEEN 1 AND 600", name="ck_analysis_items_statement"),
        CheckConstraint("reasoning IS NULL OR length(reasoning) BETWEEN 1 AND 600", name="ck_analysis_items_reasoning"),
        CheckConstraint("status NOT IN ('inferred','contradictory','uncertain') OR reasoning IS NOT NULL",
                        name="ck_analysis_items_reasoning_required"),
        CheckConstraint(f"model_confidence IS NULL OR model_confidence IN {_values(CONFIDENCES)}",
                        name="ck_analysis_items_confidence"),
        Index("ix_analysis_items_document_id_aspect", "document_id", "aspect"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    run_id: Mapped[int] = mapped_column(Integer, nullable=False)
    aspect: Mapped[str] = mapped_column(String(40), nullable=False)
    kind: Mapped[str] = mapped_column(String(40), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    statement: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    reasoning: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_confidence: Mapped[str | None] = mapped_column(String(10), nullable=True)


class AnalysisEvidence(Base):
    __tablename__ = "analysis_evidence"
    __table_args__ = (
        ForeignKeyConstraint(["document_id", "item_id"], ["analysis_items.document_id", "analysis_items.id"],
                             name="fk_analysis_evidence_item", ondelete="CASCADE"),
        UniqueConstraint("item_id", "position", name="uq_analysis_evidence_item_id_position"),
        CheckConstraint(f"{is_int('page_number')} AND page_number >= 1", name="ck_analysis_evidence_page"),
        CheckConstraint(f"{is_int('start_offset')} AND {is_int('end_offset')} AND start_offset >= 0 "
                        "AND end_offset > start_offset", name="ck_analysis_evidence_offsets"),
        CheckConstraint(lower_hex("quote_sha256", 64), name="ck_analysis_evidence_quote_sha256"),
        CheckConstraint("match IN ('exact','whitespace')", name="ck_analysis_evidence_match"),
        CheckConstraint("role IN ('support','contradiction','context')", name="ck_analysis_evidence_role"),
        CheckConstraint("semantic_support = 'not_evaluated'", name="ck_analysis_evidence_semantic"),
        CheckConstraint(f"{is_int('position')} AND position >= 0", name="ck_analysis_evidence_position"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    item_id: Mapped[int] = mapped_column(Integer, nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    quote_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    match: Mapped[str] = mapped_column(String(12), nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    semantic_support: Mapped[str] = mapped_column(String(16), nullable=False, server_default="not_evaluated")

