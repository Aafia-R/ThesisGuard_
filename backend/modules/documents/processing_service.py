"""
Runs the PDF processing pipeline and keeps the database and the filesystem
consistent with each other.

Filesystem layout, one folder per processing *generation*:

    storage/processed/<user_id>/<document_id>/<generation_id>/
        manifest.json   visual asset index + OCR diagnostics
        pages/          page renders
        images/         embedded images

How consistency is guaranteed (no renames, no half-finished states):
1. Each run writes into a brand-new generation folder.
2. ONE database transaction stores the pages AND points
   processed_output_path at that folder. Either both happen or neither.
3. Whatever folder the database points to is therefore complete and
   belongs to the same run as the stored pages.
4. Any other folder is garbage from a failed or interrupted run. It is
   removed after a successful commit, and swept when a new run starts
   (while that run holds the lease, so nobody else is writing there).
"""

import json
import logging
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from backend.config import settings
from backend.modules.retrieval.index_builder import derive_index
from backend.modules.documents.errors import NoExtractableTextError, PdfLimitError
from backend.modules.documents.models import DocumentPage
from backend.modules.documents.repository import (
    claim_for_processing,
    document_exists,
    fail_stale_processing,
    get_document_by_id,
    mark_processing_failed,
    save_processing_result,
)
from backend.modules.documents.schemas import DocumentDetailResponse
from backend.modules.documents.service import build_document_detail
from backend.modules.documents.storage import document_output_root
from backend.modules.documents.structure import STRUCTURE_ALGORITHM_VERSION
from backend.modules.documents.structure.pipeline import (
    inputs_from_page_records,
    run_detection,
)
from backend.shared.exceptions import AppException
from backend.shared.safe_logging import describe_exception


logger = logging.getLogger(__name__)

GENERIC_PROCESSING_ERROR = (
    "The thesis could not be processed. "
    "Please try again or upload a different PDF."
)

INTERRUPTED_PROCESSING_ERROR = (
    "Processing was interrupted. Please process the document again."
)


def _document_not_found() -> AppException:
    return AppException(
        code="DOCUMENT_NOT_FOUND",
        message="Document not found.",
        status_code=404
    )


class ProcessingLeaseLostError(Exception):
    """This run was taken over by a newer run; its results must be discarded."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _stale_before(now: datetime) -> datetime:
    return now - timedelta(minutes=settings.processing_stale_after_minutes)


def _remove_abandoned_generations(document_root: Path, keep: Path | None) -> None:
    """
    Delete every folder or file in the document's output root except the
    current generation. Only called while holding the processing lease.
    This also removes output written by older versions of ThesisGuard.
    """
    if not document_root.is_dir():
        return

    keep_resolved = keep.resolve() if keep else None

    for entry in document_root.iterdir():
        if keep_resolved is not None and entry.resolve() == keep_resolved:
            continue

        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
        else:
            entry.unlink(missing_ok=True)


def _write_manifest(generation_dir: Path, generation_id: str, result: dict) -> None:
    """
    The manifest describes the files in this generation folder. Page text
    and page statuses are NOT duplicated here: the database owns them.
    Only pages with an OCR problem get a diagnostic entry.
    """
    manifest = {
        "generation_id": generation_id,
        "page_count": result["page_count"],
        "render_dpi": result["render_dpi"],
        "pdf_metadata": result["metadata"],
        "ocr_available": result["ocr_available"],
        "image_count": result["image_count"],
        "visual_assets": result["visual_assets"],
        "ocr_diagnostics": [
            {
                "page_number": page["page_number"],
                "ocr_status": page["ocr_status"],
                "error": page["ocr_error"],
            }
            for page in result["pages"]
            if page["ocr_error"]
        ],
    }

    (generation_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def _page_rows(result: dict) -> list[DocumentPage]:
    return [
        DocumentPage(
            page_number=page["page_number"],
            page_label=page["page_label"],
            native_text=page["native_text"],
            ocr_text=page["ocr_text"],
            text_source=page["text_source"],
            ocr_status=page["ocr_status"],
            is_blank=page["is_blank"],
            char_count=page["char_count"],
        )
        for page in result["pages"]
    ]


def _detect_sections_safely(document_id: int, result: dict) -> tuple[list, int | None]:
    """
    Structure detection is secondary to page extraction: if it fails
    unexpectedly, the pages are still saved, the failure is logged, and
    structure_version stays NULL so the document can be re-detected later.
    """
    structure_input = result.get("structure_input") or {}

    try:
        pages = inputs_from_page_records(
            result["pages"],
            structure_input.get("layout_rows", {}),
            structure_input.get("page_heights", {}),
        )
        return run_detection(pages, structure_input.get("bookmarks", [])), STRUCTURE_ALGORITHM_VERSION
    except Exception as error:
        # No traceback (exc_info): exception messages may quote thesis text.
        logger.error(
            "Structure detection failed for document %s; pages are kept. %s",
            document_id,
            describe_exception(error)
        )
        return [], None


def process_user_document(
    db: Session,
    document_id: int,
    user_id: int
) -> DocumentDetailResponse:

    document = get_document_by_id(db, document_id, user_id)

    if document is None:
        raise _document_not_found()

    # The upload uuid identifies THIS document for the whole run, even if it
    # is deleted and SQLite later gives its id to a new document.
    stored_filename = document.stored_filename
    source_path = Path(document.file_path)
    document_root = document_output_root(user_id, document_id, stored_filename)

    # 1. Take the lease (atomic). Fails if another run holds a fresh lease.
    started_at = _now()

    if not claim_for_processing(
        db, document_id, user_id, stored_filename,
        started_at, _stale_before(started_at)
    ):
        if not document_exists(db, document_id, user_id, stored_filename):
            raise _document_not_found()

        raise AppException(
            code="DOCUMENT_ALREADY_PROCESSING",
            message="This document is already being processed.",
            status_code=409
        )

    # Re-read after claiming: another run may have finished in between.
    db.expire_all()
    document = get_document_by_id(db, document_id, user_id)

    if document is None or document.stored_filename != stored_filename:
        raise _document_not_found()

    current_output = (
        Path(document.processed_output_path)
        if document.processed_output_path else None
    )

    # A pointer that is not a generation folder inside this document's root
    # (legacy layout) cannot be "kept"; the sweep below cleans it up.
    if (
        current_output is not None
        and current_output.resolve().parent != document_root.resolve()
    ):
        current_output = None

    # 2. Sweep leftovers of earlier failed or interrupted runs.
    _remove_abandoned_generations(document_root, keep=current_output)

    generation_id = uuid.uuid4().hex
    generation_dir = document_root / generation_id

    try:
        # Import only when PDF processing is actually requested.
        from backend.modules.documents.processors.pdf_processor import process_pdf

        if not source_path.is_file():
            raise FileNotFoundError("The uploaded PDF file could not be found.")

        # 3. Produce the new generation in its own folder.
        result = process_pdf(file_path=source_path, output_dir=generation_dir)
        _write_manifest(generation_dir, generation_id, result)
        sections, structure_version = _detect_sections_safely(document_id, result)
        page_rows = _page_rows(result)
        # Fingerprints + chunks, written in the SAME transaction as the pages
        # (a chunking failure is contained; see retrieval/index_builder.py).
        derived = derive_index(document_id, page_rows, sections, structure_version)

        # 4. Commit pages + folder pointer together, if we still hold the lease.
        saved = save_processing_result(
            db,
            document_id=document_id,
            stored_filename=stored_filename,
            started_at=started_at,
            pages=page_rows,
            output_path=str(generation_dir),
            processed_at=_now(),
            sections=sections,
            structure_version=structure_version,
            derived=derived,
        )

        if not saved:
            raise ProcessingLeaseLostError()

    except Exception as error:
        db.rollback()

        # The new generation was never committed: discard it. The previous
        # generation and its pages are untouched (still the current result).
        shutil.rmtree(generation_dir, ignore_errors=True)

        # Deleted while we were working (deletion acts as cancellation)?
        # Then remove everything left in THIS document's own folder. The
        # folder name contains the upload uuid, so it can never be the
        # folder of a newer document that reused the id.
        if not document_exists(db, document_id, user_id, stored_filename):
            shutil.rmtree(document_root, ignore_errors=True)
            # The delete could not remove the PDF while we had it open
            # (Windows file locking). The PDF is closed now, so remove it.
            # Its uuid name means it can never be another document's file.
            try:
                source_path.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Could not remove the PDF of deleted document %s; "
                    "the startup sweep will retry.",
                    document_id
                )
            logger.info(
                "Document %s was deleted during processing; output discarded.",
                document_id
            )
            raise _document_not_found() from error

        if isinstance(error, ProcessingLeaseLostError):
            logger.warning(
                "Processing of document %s was superseded by a newer run.",
                document_id
            )
            raise AppException(
                code="DOCUMENT_PROCESSING_SUPERSEDED",
                message="A newer processing run replaced this one.",
                status_code=409
            ) from error

        # The PDF was readable but had no usable text. Its message is
        # written by us and safe to show the student.
        if isinstance(error, NoExtractableTextError):
            logger.info("Document %s has no extractable text.", document_id)
            safe_error = AppException(
                code="NO_EXTRACTABLE_TEXT",
                message=str(error),
                status_code=422
            )

        # A safety limit was reached (too many pages, too slow). Our own message.
        elif isinstance(error, PdfLimitError):
            logger.info("Document %s exceeded a PDF safety limit.", document_id)
            safe_error = AppException(
                code="PDF_LIMIT_EXCEEDED",
                message=str(error),
                status_code=422
            )

        # Anything else may contain technical internals. Log a privacy-safe
        # description for us (type and code locations; messages only where
        # known to be content-free); show the student a generic message.
        else:
            logger.error(
                "Processing failed for document %s. %s",
                document_id,
                describe_exception(error)
            )
            safe_error = AppException(
                code="DOCUMENT_PROCESSING_FAILED",
                message=GENERIC_PROCESSING_ERROR,
                status_code=500
            )

        mark_processing_failed(
            db, document_id, stored_filename, started_at, safe_error.message
        )

        raise safe_error from error

    # 5. Committed. The previous generation is now garbage. Only ever delete
    # a generation folder directly inside this document's root, never the
    # root itself (older ThesisGuard versions stored the root as the path).
    if (
        current_output is not None
        and current_output.resolve() != generation_dir.resolve()
        and current_output.resolve().parent == document_root.resolve()
    ):
        shutil.rmtree(current_output, ignore_errors=True)

    logger.info(
        "Processed document %s: %s pages (generation %s).",
        document_id,
        result["page_count"],
        generation_id
    )

    # Re-read: the document may have been deleted right after our commit
    # (the delete then removed the files itself).
    db.expire_all()
    document = get_document_by_id(db, document_id, user_id)

    if document is None or document.stored_filename != stored_filename:
        raise _document_not_found()

    # Embed the chunks once now (locally, best-effort) so the first search is fast.
    from backend.modules.retrieval.service import warm_index
    warm_index(db, document)

    return build_document_detail(db, document)


def recover_interrupted_processing(db: Session) -> int:
    """
    Called at application startup. Marks documents whose processing lease
    is older than PROCESSING_STALE_AFTER_MINUTES as failed. Fresh leases are
    left alone, because they may belong to a run in another process.
    Their previous pages, if any, stay available.
    """
    recovered = fail_stale_processing(
        db, _stale_before(_now()), INTERRUPTED_PROCESSING_ERROR
    )

    if recovered:
        logger.warning(
            "Marked %s interrupted processing run(s) as failed.", recovered
        )

    return recovered
