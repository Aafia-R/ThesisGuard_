import logging
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import UploadFile
from sqlalchemy.orm import Session

from backend.config import settings
from backend.modules.documents.models import ThesisDocument
from backend.modules.documents import page_text
from backend.modules.documents.storage import (
    document_output_root,
    legacy_output_root,
    uploads_dir,
)
from backend.modules.retrieval import cache as retrieval_cache
from backend.modules.documents.repository import (
    count_pages,
    create_document,
    delete_document,
    get_document_by_id,
    get_documents_by_user,
    get_page,
    get_page_status_counts,
    get_pages,
    get_sections_for_page,
)
from backend.modules.documents.schemas import (
    AvailabilityResponse,
    DocumentContentResponse,
    DocumentDetailResponse,
    DocumentResponse,
    PageDetailResponse,
    PageResponse,
    PageSummary,
    SectionReference,
)
from backend.shared.data_classification import AvailabilityDeclaration, document_data_class
from backend.shared.exceptions import AppException


logger = logging.getLogger(__name__)


# The PDF standard allows the "%PDF-" header anywhere in the first 1024 bytes.
PDF_MAGIC = b"%PDF-"
PDF_HEADER_WINDOW = 1024


def _has_pdf_header(file_path: Path) -> bool:
    """True if the file really starts like a PDF (not just named .pdf)."""
    with file_path.open("rb") as handle:
        return PDF_MAGIC in handle.read(PDF_HEADER_WINDOW)


def _pdf_page_count(file_path: Path) -> int | None:
    """
    The page count of a readable, unencrypted PDF, or None if it is not one.

    PyMuPDF is told the type explicitly (filetype="pdf"), so it never guesses
    another format (e.g. an image or an XPS file renamed to .pdf). PyMuPDF does
    not run JavaScript, open links or unpack embedded files when opening a PDF.
    Imported here so the API starts without loading PyMuPDF.
    """
    try:
        import fitz

        with fitz.open(file_path, filetype="pdf") as document:
            if not document.is_pdf or document.is_encrypted or document.needs_pass:
                return None
            return document.page_count or None

    except Exception:
        return None


def clean_display_filename(name: str) -> str:
    """
    The original file name, kept ONLY as display text. Never used for any path:
    the stored file always gets a random server-generated name.

    Drops any folder part ("../../x.pdf" -> "x.pdf"), control characters and
    surrounding spaces, and caps the length (the column holds 255 characters).
    """
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    base = "".join(ch for ch in base if ch.isprintable()).strip()
    if len(base) > 255:
        base = base[:251].rstrip() + ".pdf"
    return base or "thesis.pdf"


def upload_thesis(
    db: Session,
    user_id: int,
    file: UploadFile,
) -> DocumentResponse:

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise AppException(
            code="INVALID_FILE_TYPE",
            message="Only PDF files are allowed.",
            status_code=400,
        )

    stored_filename = f"{uuid.uuid4().hex}.pdf"
    upload_dir = Path(settings.upload_directory)
    upload_dir.mkdir(parents=True, exist_ok=True)

    file_path = upload_dir / stored_filename
    max_size = settings.max_upload_size_mb * 1024 * 1024
    total_size = 0

    try:
        with file_path.open("wb") as destination:
            while True:
                chunk = file.file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > max_size:
                    raise AppException(
                        code="FILE_TOO_LARGE",
                        message="The uploaded file exceeds the maximum allowed size.",
                        status_code=413,
                    )

                destination.write(chunk)

        if total_size == 0:
            raise AppException(
                code="EMPTY_FILE",
                message="The uploaded file is empty.",
                status_code=400,
            )

        page_count = _pdf_page_count(file_path) if _has_pdf_header(file_path) else None

        if page_count is None:
            raise AppException(
                code="INVALID_PDF",
                message="The uploaded file is not a valid, readable PDF.",
                status_code=400,
            )

        if page_count > settings.max_pdf_pages:
            raise AppException(
                code="PDF_TOO_MANY_PAGES",
                message=f"The PDF has too many pages (the limit is {settings.max_pdf_pages}).",
                status_code=400,
            )

        document = ThesisDocument(
            user_id=user_id,
            original_filename=clean_display_filename(file.filename),
            stored_filename=stored_filename,
            file_path=str(file_path),
            file_size=total_size,
        )

        saved_document = create_document(db, document)

        return DocumentResponse.model_validate(saved_document)

    except Exception:
        db.rollback()
        file_path.unlink(missing_ok=True)
        raise


def list_user_documents(
    db: Session,
    user_id: int,
) -> list[DocumentResponse]:

    documents = get_documents_by_user(db, user_id)

    return [
        DocumentResponse.model_validate(document)
        for document in documents
    ]

def _get_owned_document(db: Session, document_id: int, user_id: int) -> ThesisDocument:
    """Every document operation starts here: another user's document is a 404."""
    document = get_document_by_id(db, document_id, user_id)

    if document is None:
        raise AppException(
            code="DOCUMENT_NOT_FOUND",
            message="Document not found.",
            status_code=404
        )

    return document


def _require_pages(db: Session, document: ThesisDocument) -> None:
    """
    Content is available whenever pages exist, even if the LATEST processing
    attempt failed (the previous successful result is kept).
    """
    if count_pages(db, document.id) == 0:
        raise AppException(
            code="DOCUMENT_NOT_PROCESSED",
            message="Document processing has not completed.",
            status_code=409
        )


def build_page_summary(db: Session, document_id: int) -> PageSummary | None:
    counts = get_page_status_counts(db, document_id)

    if not counts:
        return None

    def total(source=None, status=None):
        return sum(
            count
            for (row_source, row_status), count in counts.items()
            if (source is None or row_source == source)
            and (status is None or row_status == status)
        )

    return PageSummary(
        total_pages=total(),
        pages_with_text=total() - total(source=page_text.NONE),
        native_pages=total(source=page_text.NATIVE),
        ocr_pages=total(source=page_text.OCR),
        native_and_ocr_pages=total(source=page_text.NATIVE_AND_OCR),
        blank_pages=total(status="skipped_blank"),
        ocr_unavailable_pages=total(status="unavailable"),
        ocr_failed_pages=total(status="failed"),
        ocr_timeout_pages=total(status="timeout"),
    )


def build_document_detail(db: Session, document: ThesisDocument) -> DocumentDetailResponse:
    # Imported here to avoid a circular import (structure_service uses schemas
    # and repository functions shared with this module).
    from backend.modules.documents.structure_service import structure_summary

    page_summary = build_page_summary(db, document.id)
    return DocumentDetailResponse(
        **DocumentResponse.model_validate(document).model_dump(),
        page_summary=page_summary,
        structure_summary=structure_summary(db, document, has_pages=page_summary is not None),
    )


def get_owned_document_with_pages(db: Session, document_id: int, user_id: int) -> ThesisDocument:
    """Ownership check plus "has been processed" check, for structure endpoints."""
    document = _get_owned_document(db, document_id, user_id)
    _require_pages(db, document)
    return document


def get_user_document(db: Session, document_id: int, user_id: int) -> DocumentDetailResponse:
    return build_document_detail(db, _get_owned_document(db, document_id, user_id))


def delete_user_document(db: Session, document_id: int, user_id: int) -> None:
    document = _get_owned_document(db, document_id, user_id)

    # Work out every path BEFORE deleting: afterwards the object is gone.
    upload_path = uploads_dir() / document.stored_filename
    output_root = document_output_root(user_id, document_id, document.stored_filename)
    legacy_root = legacy_output_root(user_id, document.processed_output_path)

    # Pages are removed by the database (ON DELETE CASCADE).
    # Deleting is allowed even while the document is being processed: the
    # run notices its document is gone and discards its own output.
    delete_document(db, document)
    # Derived retrieval data in memory goes with it (the database rows are
    # removed by ON DELETE CASCADE).
    retrieval_cache.evict(document_id)

    # Database deletion succeeded, so the document IS deleted. File cleanup
    # is best-effort: on Windows the PDF cannot be removed while an active
    # processing run still has it open. In that case that run removes it as
    # soon as it notices the deletion, and the startup sweep is a final
    # safety net. The student still gets a successful response.
    try:
        upload_path.unlink(missing_ok=True)
    except OSError:
        logger.warning(
            "Uploaded PDF of deleted document %s is in use; "
            "it will be removed by the processing run or the startup sweep.",
            document_id
        )

    shutil.rmtree(output_root, ignore_errors=True)
    if legacy_root is not None:
        shutil.rmtree(legacy_root, ignore_errors=True)


def list_document_pages(db: Session, document_id: int, user_id: int) -> list[PageResponse]:
    document = _get_owned_document(db, document_id, user_id)
    _require_pages(db, document)

    return [PageResponse.model_validate(page) for page in get_pages(db, document.id)]


def get_document_page(
    db: Session,
    document_id: int,
    user_id: int,
    page_number: int
) -> PageDetailResponse:
    document = _get_owned_document(db, document_id, user_id)
    _require_pages(db, document)

    page = get_page(db, document.id, page_number)

    if page is None:
        raise AppException(
            code="PAGE_NOT_FOUND",
            message="The requested page does not exist in this document.",
            status_code=404
        )

    return PageDetailResponse(
        **PageResponse.model_validate(page).model_dump(),
        text=page.text,
        native_text=page.native_text,
        ocr_text=page.ocr_text,
        sections=[
            SectionReference.model_validate(section)
            for section in get_sections_for_page(db, document.id, page_number)
        ],
    )


def get_document_content(db: Session, document_id: int, user_id: int) -> DocumentContentResponse:
    document = _get_owned_document(db, document_id, user_id)
    _require_pages(db, document)

    pages = get_pages(db, document.id)

    return DocumentContentResponse(
        document_id=document.id,
        original_filename=document.original_filename,
        page_count=len(pages),
        text="\n\n".join(
            f"--- Page {page.page_number} ---\n{page.text}" for page in pages
        ),
    )


def set_availability_declaration(
    db: Session,
    document_id: int,
    user_id: int,
    declaration: AvailabilityDeclaration,
    now: datetime | None = None,
) -> AvailabilityResponse:
    """
    Record what the student says about the thesis. Only the owner may do this
    (another user's document is a 404). Sending the current value again
    changes nothing, not even the timestamp. The effective data class is
    always CONFIDENTIAL, whatever the declaration.
    """
    document = _get_owned_document(db, document_id, user_id)
    if document.availability_declaration != declaration.value:
        document.availability_declaration = declaration.value
        document.availability_updated_at = now or datetime.now(timezone.utc)
        db.commit()
        db.refresh(document)
    return AvailabilityResponse(
        document_id=document.id,
        availability_declaration=document.availability_declaration,
        availability_updated_at=document.availability_updated_at,
        effective_data_class=document_data_class(
            AvailabilityDeclaration(document.availability_declaration)
        ).label,
    )
