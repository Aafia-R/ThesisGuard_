from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Float,
    ForeignKeyConstraint,
    Index,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base
from backend.database.types import UTCDateTime
from backend.modules.documents.page_text import canonical_text


class ThesisDocument(Base):
    __tablename__ = "thesis_documents"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )

    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    original_filename: Mapped[str] = mapped_column(
        String(255), nullable=False
    )

    stored_filename: Mapped[str] = mapped_column(
        String(255), unique=True, nullable=False
    )

    file_path: Mapped[str] = mapped_column(
        String(500), nullable=False
    )

    file_size: Mapped[int] = mapped_column(
        Integer, nullable=False
    )

    status: Mapped[str] = mapped_column(
        String(30), default="uploaded", nullable=False
    )

    processing_status: Mapped[str] = mapped_column(
        String(30), default="pending", nullable=False
    )

    processing_error: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )

    processed_at: Mapped[datetime | None] = mapped_column(
        UTCDateTime(), nullable=True
    )

    page_count: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )

    # When the current processing run claimed this document. Together with
    # processing_status="processing" it acts as a lease: a run may only save
    # its results while this value is still the one it set.
    processing_started_at: Mapped[datetime | None] = mapped_column(
        UTCDateTime(), nullable=True
    )

    processed_output_path: Mapped[str | None] = mapped_column(
        String(500), nullable=True
    )

    uploaded_at: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    # Version of the structure-detection algorithm (and section semantics)
    # that produced this document's current sections. NULL = sections have
    # never been produced for the current pages. See structure/__init__.py.
    structure_version: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # What the student SAYS about the thesis ("none" or "declared_published").
    # Informational only: it NEVER lowers the effective data class, which is
    # always CONFIDENTIAL (backend/shared/data_classification.py). Nothing in
    # backend/ai or backend/policy reads it (a test enforces this).
    availability_declaration: Mapped[str] = mapped_column(
        String(30), nullable=False, default="none", server_default="none"
    )
    # Time of the most recent CHANGE of the declaration (UTC), including a
    # change back to "none". NULL = never changed.
    availability_updated_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)

    # Identity of the current canonical page text and of the current detected
    # structure (backend/modules/documents/content_identity.py). Written in
    # the same transaction as the pages / sections they describe. NULL for
    # documents processed before CP7 until their index is rebuilt.
    content_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    structure_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Added by ALTER TABLE ... ADD COLUMN (no table rebuild); see migrations
    # f1c6b8e2a4d7 (availability) and a7c3e5d9b1f2 (fingerprints).
    __table_args__ = (
        CheckConstraint(
            "availability_declaration IN ('none','declared_published') "
            "AND (availability_declaration = 'none' OR availability_updated_at IS NOT NULL)",
            name="ck_thesis_documents_availability",
        ),
        CheckConstraint(
            "content_fingerprint IS NULL OR (length(content_fingerprint) = 64 "
            "AND content_fingerprint NOT GLOB '*[^0-9a-f]*')",
            name="ck_thesis_documents_content_fingerprint",
        ),
        CheckConstraint(
            "structure_fingerprint IS NULL OR (length(structure_fingerprint) = 64 "
            "AND structure_fingerprint NOT GLOB '*[^0-9a-f]*')",
            name="ck_thesis_documents_structure_fingerprint",
        ),
    )

    # One row per PDF page. passive_deletes=True lets the database's
    # ON DELETE CASCADE remove pages instead of SQLAlchemy loading them first.
    pages: Mapped[list["DocumentPage"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DocumentPage.page_number",
    )


class DocumentPage(Base):
    """
    One physical page of a processed thesis PDF.

    Future evidence references (sections, claims, figures, questions) should
    point to (document_id, page_number), which stays stable across
    reprocessing because the uploaded PDF never changes. Row ids do not.
    """

    __tablename__ = "document_pages"

    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "page_number",
            name="uq_document_pages_document_id_page_number",
        ),
        CheckConstraint(
            "page_number >= 1",
            name="ck_document_pages_page_number_positive",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    # No separate index: the unique constraint above starts with
    # document_id, so it already makes "pages of document X" fast.
    document_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("thesis_documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    page_number: Mapped[int] = mapped_column(Integer, nullable=False)

    page_label: Mapped[str | None] = mapped_column(String(50), nullable=True)

    native_text: Mapped[str] = mapped_column(Text, nullable=False, default="")

    ocr_text: Mapped[str] = mapped_column(Text, nullable=False, default="")

    text_source: Mapped[str] = mapped_column(String(20), nullable=False)

    ocr_status: Mapped[str] = mapped_column(String(30), nullable=False)

    is_blank: Mapped[bool] = mapped_column(Boolean, nullable=False)

    char_count: Mapped[int] = mapped_column(Integer, nullable=False)

    document: Mapped[ThesisDocument] = relationship(back_populates="pages")

    @property
    def text(self) -> str:
        """The canonical page text, rebuilt from the stored text_source."""
        return canonical_text(self.text_source, self.native_text, self.ocr_text)


class DocumentSection(Base):
    """
    One detected heading and the span of text it governs.

    Boundaries (see structure/spans.py for the full contract):
      start/end are (page_number, offset) positions; offsets are zero-based
      Python string indexes into DocumentPage.text; the end is exclusive.
    Sections are regenerated together with pages, so their offsets always
    match the current canonical page text.
    """

    __tablename__ = "document_sections"

    __table_args__ = (
        # Target for the same-document parent foreign key below.
        UniqueConstraint("document_id", "id", name="uq_document_sections_document_id_id"),
        UniqueConstraint("document_id", "position", name="uq_document_sections_document_id_position"),
        # A parent must belong to the SAME document.
        ForeignKeyConstraint(
            ["document_id", "parent_id"],
            ["document_sections.document_id", "document_sections.id"],
            name="fk_document_sections_parent_same_document",
            ondelete="CASCADE",
        ),
        # Start and end must be real stored pages of this document.
        ForeignKeyConstraint(
            ["document_id", "start_page"],
            ["document_pages.document_id", "document_pages.page_number"],
            name="fk_document_sections_start_page",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["document_id", "end_page"],
            ["document_pages.document_id", "document_pages.page_number"],
            name="fk_document_sections_end_page",
            ondelete="CASCADE",
        ),
        CheckConstraint("level >= 1", name="ck_document_sections_level"),
        CheckConstraint("position >= 1", name="ck_document_sections_position"),
        CheckConstraint("parent_id IS NULL OR parent_id <> id", name="ck_document_sections_not_own_parent"),
        CheckConstraint("start_offset >= 0 AND end_offset >= 0", name="ck_document_sections_offsets"),
        CheckConstraint(
            "end_page > start_page OR (end_page = start_page AND end_offset > start_offset)",
            name="ck_document_sections_end_after_start",
        ),
        CheckConstraint(
            "confidence_score >= 0 AND confidence_score <= 1",
            name="ck_document_sections_confidence_range",
        ),
        CheckConstraint(
            "(heading_text_source = 'native' AND detection_source IN ('native_layout', 'combined'))"
            " OR (heading_text_source = 'ocr' AND detection_source IN ('ocr_text', 'combined'))"
            " OR (heading_text_source = 'bookmark' AND detection_source = 'bookmark')",
            name="ck_document_sections_provenance",
        ),
        CheckConstraint(
            "(heading_text_source = 'bookmark') = (offset_exact = 0)",
            name="ck_document_sections_offset_exact",
        ),
        CheckConstraint(
            "detection_source <> 'ocr_text' OR confidence_score <= 0.6",
            name="ck_document_sections_ocr_confidence_cap",
        ),
        CheckConstraint(
            "review_status IN ('unreviewed', 'confirmed', 'rejected')",
            name="ck_document_sections_review_status",
        ),
        Index("ix_document_sections_document_id_start_page", "document_id", "start_page"),
        Index("ix_document_sections_document_id_parent_id", "document_id", "parent_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    document_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("thesis_documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    parent_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    level: Mapped[int] = mapped_column(Integer, nullable=False)

    numbering: Mapped[str | None] = mapped_column(String(40), nullable=True)
    numbering_style: Mapped[str | None] = mapped_column(String(20), nullable=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    section_type: Mapped[str | None] = mapped_column(String(40), nullable=True)

    start_page: Mapped[int] = mapped_column(Integer, nullable=False)
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    end_page: Mapped[int] = mapped_column(Integer, nullable=False)
    end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    offset_exact: Mapped[bool] = mapped_column(Boolean, nullable=False)

    heading_text_source: Mapped[str] = mapped_column(String(20), nullable=False)
    detection_source: Mapped[str] = mapped_column(String(20), nullable=False)
    # A relative detection score, NOT a calibrated probability.
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    evidence: Mapped[list] = mapped_column(JSON, nullable=False)

    review_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="unreviewed"
    )
