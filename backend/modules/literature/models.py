"""
Literature tables (CP10a), all DOCUMENT-SCOPED and owner-only.

  literature_searches     one approved search: the exact queries the owner
                          approved, the sources, the acknowledgement, status,
                          counts. What a student searched for is private.
  literature_works        retrieved works (public metadata, possibly
                          copyrighted abstracts), de-duplicated per document,
                          with verification level, retraction flag and
                          retrieval timestamps.
  literature_search_hits  provenance: which search, which query, which
                          source and at what rank found each work.

Composite foreign keys keep hits inside one document. Everything is deleted
with its document. Retention (maintenance): works whose last retrieval is
older than RETENTION_DAYS, and finished searches older than that, are
deleted. Only a SUCCESSFUL search that returns a work again updates that
work's `last_retrieved_at`.
"""

from datetime import datetime

from sqlalchemy import (
    JSON, CheckConstraint, ForeignKey, ForeignKeyConstraint, Index, Integer, String, Text, UniqueConstraint, text)
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base
from backend.database.checks import is_int, lower_hex
from backend.database.types import UTCDateTime

RETENTION_DAYS = 180
SEARCH_STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")
SOURCE_NAMES = ("openalex", "crossref")
VERIFICATION_LEVELS = ("crossref_verified", "unverified")


def _values(values) -> str:
    return "(" + ",".join(f"'{value}'" for value in values) + ")"


class LiteratureSearch(Base):
    __tablename__ = "literature_searches"
    __table_args__ = (
        UniqueConstraint("document_id", "id", name="uq_literature_searches_document_id_id"),
        CheckConstraint(f"status IN {_values(SEARCH_STATUSES)}", name="ck_literature_searches_status"),
        CheckConstraint("json_valid(queries) AND json_type(queries) = 'array' AND json_array_length(queries) "
                        "BETWEEN 1 AND 7", name="ck_literature_searches_queries"),
        CheckConstraint("json_valid(sources) AND json_type(sources) = 'array' AND json_array_length(sources) "
                        "BETWEEN 1 AND 2", name="ck_literature_searches_sources"),
        CheckConstraint("disclosure_acknowledged = 1", name="ck_literature_searches_acknowledged"),
        CheckConstraint(lower_hex("content_fingerprint", 64), name="ck_literature_searches_content_fp"),
        CheckConstraint(f"{is_int('attempts')} AND attempts >= 0", name="ck_literature_searches_attempts"),
        CheckConstraint(f"{is_int('requests_made')} AND requests_made >= 0", name="ck_literature_searches_requests"),
        CheckConstraint(f"{is_int('works_found')} AND works_found >= 0", name="ck_literature_searches_works"),
        CheckConstraint("status != 'failed' OR error_code IS NOT NULL", name="ck_literature_searches_error"),
        Index("ix_literature_searches_document_id", "document_id"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    job_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("analysis_jobs.id", ondelete="SET NULL"),
                                               nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    queries: Mapped[list] = mapped_column(JSON, nullable=False)
    sources: Mapped[list] = mapped_column(JSON, nullable=False)
    disclosure_acknowledged: Mapped[int] = mapped_column(Integer, nullable=False)
    content_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    requests_made: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    works_found: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    error_code: Mapped[str | None] = mapped_column(String(60), nullable=True)
    approved_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class LiteratureWork(Base):
    __tablename__ = "literature_works"
    __table_args__ = (
        UniqueConstraint("document_id", "id", name="uq_literature_works_document_id_id"),
        CheckConstraint("doi IS NOT NULL OR openalex_id IS NOT NULL", name="ck_literature_works_identifier"),
        CheckConstraint("length(title) BETWEEN 1 AND 500", name="ck_literature_works_title"),
        CheckConstraint("abstract IS NULL OR length(abstract) BETWEEN 1 AND 3000", name="ck_literature_works_abstract"),
        CheckConstraint(f"abstract_source IS NULL OR abstract_source IN {_values(SOURCE_NAMES)}",
                        name="ck_literature_works_abstract_source"),
        CheckConstraint("(abstract IS NULL) = (abstract_source IS NULL)", name="ck_literature_works_abstract_pair"),
        CheckConstraint(f"verification IN {_values(VERIFICATION_LEVELS)}", name="ck_literature_works_verification"),
        CheckConstraint("retracted IN (0, 1)", name="ck_literature_works_retracted"),
        CheckConstraint(f"year IS NULL OR ({is_int('year')} AND year BETWEEN 1000 AND 2100)",
                        name="ck_literature_works_year"),
        CheckConstraint("json_valid(authors) AND json_type(authors) = 'array'", name="ck_literature_works_authors"),
        CheckConstraint("json_valid(sources) AND json_type(sources) = 'array' AND json_array_length(sources) >= 1",
                        name="ck_literature_works_sources"),
        CheckConstraint(lower_hex("metadata_sha256", 64), name="ck_literature_works_metadata_sha256"),
        Index("uq_literature_works_document_doi", "document_id", "doi", unique=True,
              sqlite_where=text("doi IS NOT NULL")),
        Index("uq_literature_works_document_openalex", "document_id", "openalex_id", unique=True,
              sqlite_where=text("openalex_id IS NOT NULL")),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    doi: Mapped[str | None] = mapped_column(String(200), nullable=True)
    openalex_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    authors: Mapped[list] = mapped_column(JSON, nullable=False)
    venue: Mapped[str | None] = mapped_column(String(300), nullable=True)
    work_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    abstract: Mapped[str | None] = mapped_column(Text, nullable=True)
    abstract_source: Mapped[str | None] = mapped_column(String(20), nullable=True)
    verification: Mapped[str] = mapped_column(String(20), nullable=False)
    retracted: Mapped[int] = mapped_column(Integer, nullable=False)
    sources: Mapped[list] = mapped_column(JSON, nullable=False)
    metadata_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    first_retrieved_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    last_retrieved_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)


class LiteratureSearchHit(Base):
    __tablename__ = "literature_search_hits"
    __table_args__ = (
        ForeignKeyConstraint(["document_id", "search_id"],
                             ["literature_searches.document_id", "literature_searches.id"],
                             name="fk_literature_search_hits_search", ondelete="CASCADE"),
        ForeignKeyConstraint(["document_id", "work_id"], ["literature_works.document_id", "literature_works.id"],
                             name="fk_literature_search_hits_work", ondelete="CASCADE"),
        UniqueConstraint("search_id", "work_id", "source", "query_index", name="uq_literature_search_hits"),
        CheckConstraint(f"source IN {_values(SOURCE_NAMES)}", name="ck_literature_search_hits_source"),
        CheckConstraint(f"{is_int('query_index')} AND query_index BETWEEN 0 AND 6",
                        name="ck_literature_search_hits_query"),
        CheckConstraint(f"{is_int('rank')} AND rank >= 1", name="ck_literature_search_hits_rank"),
        Index("ix_literature_search_hits_work", "document_id", "work_id"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    search_id: Mapped[int] = mapped_column(Integer, nullable=False)
    work_id: Mapped[int] = mapped_column(Integer, nullable=False)
    query_index: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(20), nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
