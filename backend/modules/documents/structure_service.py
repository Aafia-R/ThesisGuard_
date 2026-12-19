"""
Section/structure use cases: listing, detail, summaries, re-detection, and
locating the section that owns a piece of text (for future evidence links).
"""

import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from backend.config import settings
from backend.modules.documents.models import DocumentSection, ThesisDocument
from backend.modules.documents.repository import (
    get_page_labels,
    get_pages,
    get_section,
    get_sections,
    replace_sections_if_unchanged,
)
from backend.modules.documents.schemas import (
    SectionDetailResponse,
    SectionResponse,
    StructureSummary,
)
from backend.modules.documents.structure import STRUCTURE_ALGORITHM_VERSION
from backend.modules.documents.structure.pipeline import (
    inputs_from_stored_pages,
    run_detection,
)
from backend.modules.documents.structure.spans import find_owner, section_text
from backend.modules.documents.structure.types import UNCERTAIN_BELOW
from backend.shared.exceptions import AppException


logger = logging.getLogger(__name__)


def _section_response(section: DocumentSection, labels: dict) -> dict:
    return {
        "id": section.id,
        "parent_id": section.parent_id,
        "position": section.position,
        "level": section.level,
        "numbering": section.numbering,
        "numbering_style": section.numbering_style,
        "title": section.title,
        "section_type": section.section_type,
        "start_page": section.start_page,
        "start_page_label": labels.get(section.start_page),
        "start_offset": section.start_offset,
        "end_page": section.end_page,
        "end_page_label": labels.get(section.end_page),
        "end_offset": section.end_offset,
        "offset_exact": section.offset_exact,
        "heading_text_source": section.heading_text_source,
        "detection_source": section.detection_source,
        "confidence_score": section.confidence_score,
        "is_uncertain": section.confidence_score < UNCERTAIN_BELOW,
        "review_status": section.review_status,
    }


def list_sections(db: Session, document: ThesisDocument) -> list[SectionResponse]:
    labels = get_page_labels(db, document.id)
    return [SectionResponse(**_section_response(s, labels)) for s in get_sections(db, document.id)]


def section_detail(db: Session, document: ThesisDocument, section_id: int) -> SectionDetailResponse:
    section = get_section(db, document.id, section_id)

    if section is None:
        raise AppException(
            code="SECTION_NOT_FOUND",
            message="The requested section does not exist in this document.",
            status_code=404
        )

    children = [s.id for s in get_sections(db, document.id) if s.parent_id == section.id]
    return SectionDetailResponse(
        **_section_response(section, get_page_labels(db, document.id)),
        evidence=section.evidence,
        child_ids=children,
    )


def structure_summary(db: Session, document: ThesisDocument, has_pages: bool) -> StructureSummary | None:
    if not has_pages:
        return None

    sections = get_sections(db, document.id)
    outdated = (
        document.structure_version is None
        or document.structure_version < STRUCTURE_ALGORITHM_VERSION
    )

    return StructureSummary(
        section_count=len(sections),
        top_level_count=sum(1 for s in sections if s.parent_id is None),
        max_depth=_max_depth(sections),
        uncertain_count=sum(1 for s in sections if s.confidence_score < UNCERTAIN_BELOW),
        detection_sources=dict(Counter(s.detection_source for s in sections)),
        heading_text_sources=dict(Counter(s.heading_text_source for s in sections)),
        structure_version=document.structure_version,
        structure_outdated=outdated,
    )


def _max_depth(sections: list[DocumentSection]) -> int:
    parents = {s.id: s.parent_id for s in sections}
    deepest = 0
    for section in sections:
        depth, current = 1, section.parent_id
        while current is not None:
            depth, current = depth + 1, parents.get(current)
        deepest = max(deepest, depth)
    return deepest


def owning_section(db: Session, document_id: int, page_number: int, offset: int) -> DocumentSection | None:
    """
    For future evidence references: the deepest section containing the
    character at (page_number, offset) of the canonical page text.
    """
    return find_owner(get_sections(db, document_id), page_number, offset)


def text_of_section(db: Session, section: DocumentSection) -> str:
    texts = {page.page_number: page.text for page in get_pages(db, section.document_id)}
    return section_text(
        texts, section.start_page, section.start_offset, section.end_page, section.end_offset
    )


def redetect_structure(db: Session, document: ThesisDocument) -> list[SectionResponse]:
    """
    Re-run structure detection from the stored pages and the (unchanging)
    uploaded PDF, without repeating OCR. Replaces only the sections.
    """
    pages = get_pages(db, document.id)

    if not pages:
        raise AppException(
            code="DOCUMENT_NOT_PROCESSED",
            message="Document processing has not completed.",
            status_code=409
        )

    stale_before = datetime.now(timezone.utc) - timedelta(
        minutes=settings.processing_stale_after_minutes
    )
    if document.processing_status == "processing" and (
        document.processing_started_at is not None and document.processing_started_at >= stale_before
    ):
        raise AppException(
            code="DOCUMENT_ALREADY_PROCESSING",
            message="This document is already being processed.",
            status_code=409
        )

    # Snapshot of the processing generation the pages belong to.
    snapshot = (document.stored_filename, document.processed_at, document.processed_output_path)

    from backend.modules.documents.structure.layout import extract_document_layout

    source = Path(document.file_path)
    if not source.is_file():
        raise AppException(
            code="DOCUMENT_SOURCE_MISSING",
            message="The uploaded PDF is no longer available. Please upload it again.",
            status_code=409
        )

    layout_rows, heights, bookmarks, page_count = extract_document_layout(source)

    if page_count != len(pages):
        raise AppException(
            code="DOCUMENT_CHANGED",
            message="The document changed; please process it again.",
            status_code=409
        )

    drafts = run_detection(inputs_from_stored_pages(pages, layout_rows, heights), bookmarks)
    # New structure -> new structure fingerprint and chunks, in the same
    # transaction. The content fingerprint stays the same (same pages).
    from backend.modules.retrieval.index_builder import derive_index
    derived = derive_index(document.id, pages, drafts, STRUCTURE_ALGORITHM_VERSION)

    if not replace_sections_if_unchanged(
        db, document.id, snapshot[0], snapshot[1], snapshot[2],
        drafts, STRUCTURE_ALGORITHM_VERSION, derived,
    ):
        raise AppException(
            code="DOCUMENT_CHANGED",
            message="The document was processed again while its structure was being "
                    "detected. Please try again.",
            status_code=409
        )

    logger.info("Re-detected structure of document %s: %s sections.", document.id, len(drafts))
    db.expire_all()
    return list_sections(db, document)
