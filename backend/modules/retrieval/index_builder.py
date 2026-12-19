"""
Builds the derived index state of a document (fingerprints + chunks) from its
pages and sections. Pure computation; callers write the result in the SAME
transaction as the pages/sections it describes.

Chunking failures never fail processing or re-detection (same policy as
structure detection): the pages and sections are saved, the chunk set is
recorded as 'failed', and retrieval reports the index as unavailable until
it is rebuilt.
"""

import logging
from dataclasses import dataclass, field

from backend.modules.documents.content_identity import (
    content_fingerprint,
    structure_fingerprint,
    structure_records,
)
from backend.modules.retrieval.chunking import (
    CHUNKER_VERSION,
    ChunkDraft,
    build_chunks,
    page_text_from_row,
    section_infos,
)
from backend.shared.safe_logging import describe_exception

logger = logging.getLogger(__name__)


@dataclass
class DerivedIndex:
    content_fingerprint: str
    structure_fingerprint: str
    status: str                                   # 'built' | 'failed'
    chunks: list[ChunkDraft] = field(default_factory=list)
    eligible_char_count: int = 0
    chunker_version: int = CHUNKER_VERSION


def derive_index(document_id: int, pages, sections, structure_version: int | None) -> DerivedIndex:
    """
    `pages`: DocumentPage rows (stored or about to be stored); `sections`:
    detector drafts or stored rows. Fingerprint errors propagate (they mean
    the page sequence itself is invalid); chunking errors are contained.
    """
    # Errors here propagate; callers log them with describe_exception
    # (backend/shared/safe_logging.py), never with a raw traceback.
    page_texts = [page_text_from_row(page) for page in sorted(pages, key=lambda p: p.page_number)]
    content_fp = content_fingerprint((p.page_number, p.text) for p in page_texts)
    records = structure_records(sections)
    structure_fp = structure_fingerprint(sections, structure_version)

    try:
        chunks = build_chunks(page_texts, section_infos(records))
    except Exception as error:
        # Privacy-safe: type and code locations; a message only for our own
        # ChunkingError (chunk indexes, page numbers and counts).
        logger.error("Chunking failed for document %s; pages and sections are kept. %s",
                     document_id, describe_exception(error))
        return DerivedIndex(content_fp, structure_fp, "failed")

    return DerivedIndex(content_fp, structure_fp, "built", chunks,
                        sum(chunk.eligible_char_count for chunk in chunks))
