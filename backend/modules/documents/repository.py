from datetime import datetime, timezone

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.orm import Session

from backend.modules.documents.models import DocumentPage, DocumentSection, ThesisDocument
from backend.modules.retrieval.models import DocumentChunk, DocumentChunkSet


def create_document(
    db: Session,
    document: ThesisDocument
) -> ThesisDocument:
    db.add(document)
    db.commit()
    db.refresh(document)
    return document


def get_documents_by_user(
    db: Session,
    user_id: int
) -> list[ThesisDocument]:
    return (
        db.query(ThesisDocument)
        .filter(ThesisDocument.user_id == user_id)
        .order_by(ThesisDocument.uploaded_at.desc())
        .all()
    )


def get_document_by_id(
    db: Session,
    document_id: int,
    user_id: int
) -> ThesisDocument | None:
    """The ownership check: a document is only found by its owner."""
    return (
        db.query(ThesisDocument)
        .filter(
            ThesisDocument.id == document_id,
            ThesisDocument.user_id == user_id
        )
        .first()
    )


def delete_document(db: Session, document: ThesisDocument) -> None:
    db.delete(document)
    db.commit()


# --- Processing lease -------------------------------------------------------
#
# These use single conditional UPDATE statements. The database applies the
# check and the change together, so two requests can never both "win".
#
# synchronize_session=False: SQLAlchemy would otherwise re-check the WHERE
# clause in Python against already-loaded objects. SQLite returns datetimes
# without timezone info, so that comparison fails. The database comparison
# itself is correct, and callers refresh their objects afterwards.
NO_SYNC = {"synchronize_session": False}


def claim_for_processing(
    db: Session,
    document_id: int,
    user_id: int,
    stored_filename: str,
    started_at: datetime,
    stale_before: datetime
) -> bool:
    """
    Mark the document as processing, unless another run holds a fresh lease.
    A lease older than stale_before belongs to an interrupted run and may be
    taken over. Returns True when this caller now holds the lease.
    """
    result = db.execute(
        update(ThesisDocument)
        .execution_options(**NO_SYNC)
        .where(
            ThesisDocument.id == document_id,
            ThesisDocument.user_id == user_id,
            ThesisDocument.stored_filename == stored_filename,
            or_(
                ThesisDocument.processing_status != "processing",
                ThesisDocument.processing_started_at.is_(None),
                ThesisDocument.processing_started_at < stale_before,
            ),
        )
        .values(
            processing_status="processing",
            processing_started_at=started_at,
        )
    )
    db.commit()
    return result.rowcount == 1


def _holds_lease(document_id: int, stored_filename: str, started_at: datetime):
    """
    True only for THIS run's own document. stored_filename (the never-reused
    upload uuid) is checked as well as the id, because SQLite can give a new
    document the id of a deleted one.
    """
    return (
        (ThesisDocument.id == document_id)
        & (ThesisDocument.stored_filename == stored_filename)
        & (ThesisDocument.processing_status == "processing")
        & (ThesisDocument.processing_started_at == started_at)
    )


def save_processing_result(
    db: Session,
    document_id: int,
    stored_filename: str,
    started_at: datetime,
    pages: list[DocumentPage],
    output_path: str,
    processed_at: datetime,
    sections: list | None = None,
    structure_version: int | None = None,
    derived=None
) -> bool:
    """
    In ONE transaction: mark the document completed, point it at the new
    output folder and replace all its pages, sections, fingerprints and
    chunks (`derived`, a retrieval.index_builder.DerivedIndex). Nothing is
    written unless this run still holds its lease. Returns False if the lease
    was lost; the previous result (pages, chunks, fingerprints) then stays.
    """
    result = db.execute(
        update(ThesisDocument)
        .execution_options(**NO_SYNC)
        .where(_holds_lease(document_id, stored_filename, started_at))
        .values(
            processing_status="completed",
            processing_started_at=None,
            processing_error=None,
            processed_at=processed_at,
            processed_output_path=output_path,
            page_count=len(pages),
            structure_version=structure_version,
            **_fingerprint_values(derived),
        )
    )

    if result.rowcount != 1:
        db.rollback()
        return False

    # Order matters: chunks and sections reference pages, so remove them
    # first, then pages; insert pages before anything that points at them.
    _delete_chunks(db, document_id)
    db.execute(delete(DocumentSection).where(DocumentSection.document_id == document_id))
    db.execute(delete(DocumentPage).where(DocumentPage.document_id == document_id))

    for page in pages:
        page.document_id = document_id
    db.add_all(pages)
    db.flush()

    _insert_sections(db, document_id, sections or [])
    _insert_chunks(db, document_id, derived)

    db.commit()
    return True


def _fingerprint_values(derived) -> dict:
    if derived is None:
        return {"content_fingerprint": None, "structure_fingerprint": None}
    return {"content_fingerprint": derived.content_fingerprint,
            "structure_fingerprint": derived.structure_fingerprint}


def _delete_chunks(db: Session, document_id: int) -> None:
    db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))
    db.execute(delete(DocumentChunkSet).where(DocumentChunkSet.document_id == document_id))


def _insert_chunks(db: Session, document_id: int, derived) -> None:
    """Write a chunk set (built or failed). Without `derived`, no chunk set exists."""
    if derived is None:
        return
    db.add(DocumentChunkSet(
        document_id=document_id, status=derived.status,
        content_fingerprint=derived.content_fingerprint,
        structure_fingerprint=derived.structure_fingerprint,
        chunker_version=derived.chunker_version, chunk_count=len(derived.chunks),
        eligible_char_count=derived.eligible_char_count, built_at=datetime.now(timezone.utc),
    ))
    db.add_all([
        DocumentChunk(
            document_id=document_id, chunk_index=chunk.chunk_index,
            region_position=chunk.region_position, section_label=chunk.section_label,
            section_type=chunk.section_type, kind=chunk.kind,
            segments=[list(segment) for segment in chunk.segments],
            start_page=chunk.start_page, end_page=chunk.end_page, char_count=chunk.char_count,
            eligible_char_count=chunk.eligible_char_count, ocr_char_count=chunk.ocr_char_count,
            text_sha256=chunk.text_sha256, content_fingerprint=derived.content_fingerprint,
            structure_fingerprint=derived.structure_fingerprint,
            chunker_version=derived.chunker_version,
        )
        for chunk in derived.chunks
    ])
    db.flush()


def replace_index(db: Session, document_id: int, derived) -> None:
    """
    Replace fingerprints and chunks only (owner-triggered rebuild). The caller
    holds a write transaction in which it read the pages and sections.
    """
    db.execute(
        update(ThesisDocument).execution_options(**NO_SYNC)
        .where(ThesisDocument.id == document_id).values(**_fingerprint_values(derived))
    )
    _delete_chunks(db, document_id)
    _insert_chunks(db, document_id, derived)


def _insert_sections(db: Session, document_id: int, drafts: list) -> None:
    """
    Insert in document order. Each row is flushed immediately so its id is
    known before any child references it (SQLite checks foreign keys at
    once, and a parent always comes before its children).
    """
    ids: list[int] = []

    for draft in drafts:
        row = DocumentSection(
            document_id=document_id,
            parent_id=ids[draft.parent_index] if draft.parent_index is not None else None,
            position=draft.position,
            level=draft.level,
            numbering=draft.numbering,
            numbering_style=draft.numbering_style,
            title=draft.title,
            section_type=draft.section_type,
            start_page=draft.start_page,
            start_offset=draft.start_offset,
            end_page=draft.end_page,
            end_offset=draft.end_offset,
            offset_exact=draft.offset_exact,
            heading_text_source=draft.heading_text_source,
            detection_source=draft.detection_source,
            confidence_score=draft.confidence_score,
            evidence=list(draft.evidence),
            review_status="unreviewed",
        )
        db.add(row)
        db.flush()
        ids.append(row.id)


def replace_sections_if_unchanged(
    db: Session,
    document_id: int,
    stored_filename: str,
    processed_at: datetime,
    processed_output_path: str,
    sections: list,
    structure_version: int,
    derived=None
) -> bool:
    """
    Re-detection: replace ONLY the sections (and the chunks/fingerprints
    derived from them, `derived`), and only if the pages are still
    exactly the ones the detection read (same successful processing run) and
    no processing run is active. Optimistic check: no lease is taken, so
    processing status and pages are never touched.
    """
    result = db.execute(
        update(ThesisDocument)
        .execution_options(**NO_SYNC)
        .where(
            ThesisDocument.id == document_id,
            ThesisDocument.stored_filename == stored_filename,
            ThesisDocument.processed_at == processed_at,
            ThesisDocument.processed_output_path == processed_output_path,
            ThesisDocument.processing_status != "processing",
        )
        .values(structure_version=structure_version, **_fingerprint_values(derived))
    )

    if result.rowcount != 1:
        db.rollback()
        return False

    _delete_chunks(db, document_id)
    db.execute(delete(DocumentSection).where(DocumentSection.document_id == document_id))
    _insert_sections(db, document_id, sections)
    _insert_chunks(db, document_id, derived)
    db.commit()
    return True


def mark_processing_failed(
    db: Session,
    document_id: int,
    stored_filename: str,
    started_at: datetime,
    message: str
) -> bool:
    """
    Record a failed attempt, only if this run still holds the lease.
    Existing pages and output are deliberately left untouched.
    """
    result = db.execute(
        update(ThesisDocument)
        .execution_options(**NO_SYNC)
        .where(_holds_lease(document_id, stored_filename, started_at))
        .values(
            processing_status="failed",
            processing_started_at=None,
            processing_error=message,
        )
    )
    db.commit()
    return result.rowcount == 1


def fail_stale_processing(
    db: Session,
    stale_before: datetime,
    message: str
) -> int:
    """Mark interrupted runs (lease older than stale_before) as failed."""
    result = db.execute(
        update(ThesisDocument)
        .execution_options(**NO_SYNC)
        .where(
            ThesisDocument.processing_status == "processing",
            or_(
                ThesisDocument.processing_started_at.is_(None),
                ThesisDocument.processing_started_at < stale_before,
            ),
        )
        .values(
            processing_status="failed",
            processing_started_at=None,
            processing_error=message,
        )
    )
    db.commit()
    return result.rowcount


def document_exists(
    db: Session,
    document_id: int,
    user_id: int,
    stored_filename: str
) -> bool:
    """Does this exact document (not merely a document with this id) still exist?"""
    return db.scalar(
        select(func.count())
        .select_from(ThesisDocument)
        .where(
            ThesisDocument.id == document_id,
            ThesisDocument.user_id == user_id,
            ThesisDocument.stored_filename == stored_filename,
        )
    ) == 1


# --- Pages ------------------------------------------------------------------


def get_pages(db: Session, document_id: int) -> list[DocumentPage]:
    return list(
        db.scalars(
            select(DocumentPage)
            .where(DocumentPage.document_id == document_id)
            .order_by(DocumentPage.page_number)
        )
    )


def get_page(
    db: Session,
    document_id: int,
    page_number: int
) -> DocumentPage | None:
    return db.scalars(
        select(DocumentPage).where(
            DocumentPage.document_id == document_id,
            DocumentPage.page_number == page_number,
        )
    ).first()


def count_pages(db: Session, document_id: int) -> int:
    return db.scalar(
        select(func.count())
        .select_from(DocumentPage)
        .where(DocumentPage.document_id == document_id)
    )


def get_sections(db: Session, document_id: int) -> list[DocumentSection]:
    return list(
        db.scalars(
            select(DocumentSection)
            .where(DocumentSection.document_id == document_id)
            .order_by(DocumentSection.position)
        )
    )


def get_section(db: Session, document_id: int, section_id: int) -> DocumentSection | None:
    return db.scalars(
        select(DocumentSection).where(
            DocumentSection.document_id == document_id,
            DocumentSection.id == section_id,
        )
    ).first()


def get_sections_for_page(db: Session, document_id: int, page_number: int) -> list[DocumentSection]:
    """Sections whose span touches this page, in document order."""
    return list(
        db.scalars(
            select(DocumentSection)
            .where(
                DocumentSection.document_id == document_id,
                DocumentSection.start_page <= page_number,
                DocumentSection.end_page >= page_number,
            )
            .order_by(DocumentSection.position)
        )
    )


def get_page_labels(db: Session, document_id: int) -> dict[int, str | None]:
    return dict(
        db.execute(
            select(DocumentPage.page_number, DocumentPage.page_label)
            .where(DocumentPage.document_id == document_id)
        ).all()
    )


def get_page_status_counts(db: Session, document_id: int) -> dict:
    """
    One grouped query: how many pages have each (text_source, ocr_status)
    combination. The page summary is computed from this, so there are no
    duplicated counter columns to keep in sync.
    """
    rows = db.execute(
        select(
            DocumentPage.text_source,
            DocumentPage.ocr_status,
            func.count(),
        )
        .where(DocumentPage.document_id == document_id)
        .group_by(DocumentPage.text_source, DocumentPage.ocr_status)
    ).all()

    return {(source, status): count for source, status, count in rows}
