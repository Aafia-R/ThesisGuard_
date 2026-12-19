"""
Chunk tables (CP7). Spans only: chunk text is never stored, it is re-sliced
from the canonical page text and checked against text_sha256. No section ids
are stored (they are regenerated and reused by SQLite); a chunk records the
owning section's POSITION plus a snapshot of its label and type, which are
valid for the structure_fingerprint the chunk was built from.

All rows are derived thesis data (confidential) and are deleted with their
document (ON DELETE CASCADE).
"""

from datetime import datetime

from sqlalchemy import (JSON, CheckConstraint, ForeignKey, ForeignKeyConstraint, Integer, LargeBinary, String,
                        UniqueConstraint)
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base
from backend.database.checks import is_int, lower_hex
from backend.database.types import UTCDateTime

CHUNK_KINDS_SQL = "('body','abstract','front_matter','references','appendix')"


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_document_chunks_document_id_chunk_index"),
        ForeignKeyConstraint(["document_id", "start_page"], ["document_pages.document_id", "document_pages.page_number"],
                             name="fk_document_chunks_start_page", ondelete="CASCADE"),
        ForeignKeyConstraint(["document_id", "end_page"], ["document_pages.document_id", "document_pages.page_number"],
                             name="fk_document_chunks_end_page", ondelete="CASCADE"),
        CheckConstraint(f"{is_int('chunk_index')} AND chunk_index >= 0", name="ck_document_chunks_chunk_index"),
        CheckConstraint(f"{is_int('region_position')} AND region_position >= 0", name="ck_document_chunks_region"),
        CheckConstraint(f"kind IN {CHUNK_KINDS_SQL}", name="ck_document_chunks_kind"),
        CheckConstraint("json_valid(segments) AND json_type(segments) = 'array' AND json_array_length(segments) >= 1",
                        name="ck_document_chunks_segments"),
        CheckConstraint(f"{is_int('start_page')} AND {is_int('end_page')} AND start_page >= 1 "
                        "AND end_page >= start_page", name="ck_document_chunks_pages"),
        CheckConstraint(f"{is_int('char_count')} AND {is_int('eligible_char_count')} AND {is_int('ocr_char_count')} "
                        "AND eligible_char_count >= 1 AND char_count >= eligible_char_count "
                        "AND ocr_char_count >= 0 AND ocr_char_count <= eligible_char_count",
                        name="ck_document_chunks_counts"),
        CheckConstraint(lower_hex("text_sha256", 64), name="ck_document_chunks_text_sha256"),
        CheckConstraint(lower_hex("content_fingerprint", 64), name="ck_document_chunks_content_fp"),
        CheckConstraint(lower_hex("structure_fingerprint", 64), name="ck_document_chunks_structure_fp"),
        CheckConstraint(f"{is_int('chunker_version')} AND chunker_version >= 1", name="ck_document_chunks_chunker"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    region_position: Mapped[int] = mapped_column(Integer, nullable=False)
    section_label: Mapped[str | None] = mapped_column(String(300), nullable=True)
    section_type: Mapped[str | None] = mapped_column(String(40), nullable=True)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    segments: Mapped[list] = mapped_column(JSON, nullable=False)
    start_page: Mapped[int] = mapped_column(Integer, nullable=False)
    end_page: Mapped[int] = mapped_column(Integer, nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False)
    eligible_char_count: Mapped[int] = mapped_column(Integer, nullable=False)
    ocr_char_count: Mapped[int] = mapped_column(Integer, nullable=False)
    text_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    content_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    structure_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    chunker_version: Mapped[int] = mapped_column(Integer, nullable=False)


class DocumentChunkSet(Base):
    """One row per document: is the chunk set current, and was it built?"""

    __tablename__ = "document_chunk_sets"
    __table_args__ = (
        CheckConstraint("status IN ('built','failed')", name="ck_document_chunk_sets_status"),
        CheckConstraint(f"content_fingerprint IS NULL OR ({lower_hex('content_fingerprint', 64)})",
                        name="ck_document_chunk_sets_content_fp"),
        CheckConstraint(f"structure_fingerprint IS NULL OR ({lower_hex('structure_fingerprint', 64)})",
                        name="ck_document_chunk_sets_structure_fp"),
        CheckConstraint(f"{is_int('chunker_version')} AND chunker_version >= 1", name="ck_document_chunk_sets_chunker"),
        CheckConstraint(f"{is_int('chunk_count')} AND chunk_count >= 0 AND {is_int('eligible_char_count')} "
                        "AND eligible_char_count >= 0", name="ck_document_chunk_sets_counts"),
        CheckConstraint("status <> 'built' OR (content_fingerprint IS NOT NULL AND structure_fingerprint IS NOT NULL)",
                        name="ck_document_chunk_sets_built_has_versions"),
        CheckConstraint("status <> 'failed' OR chunk_count = 0", name="ck_document_chunk_sets_failed_empty"),
    )

    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             primary_key=True)
    status: Mapped[str] = mapped_column(String(10), nullable=False)
    content_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    structure_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    chunker_version: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False)
    eligible_char_count: Mapped[int] = mapped_column(Integer, nullable=False)
    built_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)


class DocumentChunkEmbedding(Base):
    """
    One stored embedding vector per chunk and model (hybrid search). Computed
    once, locally, after processing (or on the first search) and reused; a
    vector is valid only while its chunk's text_sha256 is unchanged, so a
    rebuilt or re-chunked thesis is re-embedded automatically.

    Derived thesis data (confidential): deleted with the document (CASCADE).
    The vector is 384 little-endian float32 values (1536 bytes).
    """

    __tablename__ = "document_chunk_embeddings"
    __table_args__ = (
        UniqueConstraint("document_id", "model_id", "chunk_index",
                         name="uq_document_chunk_embeddings_doc_model_chunk"),
        CheckConstraint(f"{is_int('chunk_index')} AND chunk_index >= 0", name="ck_document_chunk_embeddings_chunk"),
        CheckConstraint(lower_hex("text_sha256", 64), name="ck_document_chunk_embeddings_text_sha256"),
        CheckConstraint(f"{is_int('dimensions')} AND dimensions >= 1", name="ck_document_chunk_embeddings_dims"),
        CheckConstraint("length(vector) = dimensions * 4", name="ck_document_chunk_embeddings_vector"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("thesis_documents.id", ondelete="CASCADE"),
                                             nullable=False)
    model_id: Mapped[str] = mapped_column(String(80), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    vector: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
