from datetime import datetime

from pydantic import BaseModel, ConfigDict, computed_field

from backend.shared.data_classification import AvailabilityDeclaration, DataClass


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    original_filename: str
    file_size: int
    status: str
    # Status of the LATEST processing attempt.
    processing_status: str
    page_count: int | None
    uploaded_at: datetime
    # When the currently stored pages were produced (last SUCCESSFUL run).
    processed_at: datetime | None
    processing_error: str | None
    # What the student says about the thesis (informational only).
    availability_declaration: AvailabilityDeclaration = AvailabilityDeclaration.NONE
    availability_updated_at: datetime | None = None

    @computed_field
    @property
    def effective_data_class(self) -> str:
        """Always "confidential": a declaration never lowers the class."""
        return DataClass.CONFIDENTIAL.label


class PageSummary(BaseModel):
    """Counts computed from the document's stored pages."""

    total_pages: int
    pages_with_text: int
    native_pages: int
    ocr_pages: int
    native_and_ocr_pages: int
    blank_pages: int
    ocr_unavailable_pages: int
    ocr_failed_pages: int
    ocr_timeout_pages: int


class StructureSummary(BaseModel):
    """Counts computed from the document's stored sections."""

    section_count: int
    top_level_count: int
    max_depth: int
    uncertain_count: int
    detection_sources: dict[str, int]
    heading_text_sources: dict[str, int]
    structure_version: int | None
    # True when sections were never produced for the current pages, or were
    # produced by an older detection algorithm: run POST .../structure.
    structure_outdated: bool


class DocumentDetailResponse(DocumentResponse):
    """Single-document view: adds page and structure summaries (null before processing)."""

    page_summary: PageSummary | None
    structure_summary: StructureSummary | None


class PageResponse(BaseModel):
    """Page metadata, without text (used for the page list)."""

    model_config = ConfigDict(from_attributes=True)

    page_number: int
    page_label: str | None
    text_source: str
    ocr_status: str
    is_blank: bool
    char_count: int


class SectionReference(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    level: int
    numbering: str | None
    title: str


class PageDetailResponse(PageResponse):
    """One page including its canonical text and both raw sources."""

    text: str
    native_text: str
    ocr_text: str
    # Sections whose span touches this page, in document order.
    sections: list[SectionReference] = []


class SectionResponse(BaseModel):
    """
    One detected section. Offsets are zero-based character positions in the
    canonical page text (DocumentPage.text); the end is exclusive.
    confidence_score is a relative detection score, not a probability.
    """

    model_config = ConfigDict(from_attributes=True)

    id: int
    parent_id: int | None
    position: int
    level: int
    numbering: str | None
    numbering_style: str | None
    title: str
    section_type: str | None
    start_page: int
    start_page_label: str | None
    start_offset: int
    end_page: int
    end_page_label: str | None
    end_offset: int
    offset_exact: bool
    heading_text_source: str
    detection_source: str
    confidence_score: float
    is_uncertain: bool
    review_status: str


class SectionDetailResponse(SectionResponse):
    evidence: list[str]
    child_ids: list[int]


class DocumentContentResponse(BaseModel):
    document_id: int
    original_filename: str
    page_count: int
    text: str


class AvailabilityUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    declaration: AvailabilityDeclaration


class AvailabilityResponse(BaseModel):
    document_id: int
    availability_declaration: AvailabilityDeclaration
    # Time of the most recent CHANGE (including back to "none"); null = never changed.
    availability_updated_at: datetime | None
    # Always "confidential" (see backend/shared/data_classification.py).
    effective_data_class: str
