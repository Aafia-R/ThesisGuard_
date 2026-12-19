"""
Content identity: deterministic fingerprints of a document's page text and
of its detected structure.

Everything derived from a thesis (chunks, retrieval, AI analysis, evidence
offsets) depends on the exact canonical page text. `processed_at` changes on
every processing run even when the text is identical, so it cannot tell
"same text" from "different text". These fingerprints can:

  content_fingerprint    identical canonical text (and text policy version)
                         <=> identical fingerprint
  structure_fingerprint  identical detected sections <=> identical fingerprint
                         (without relying on section ids, which SQLite reuses)

Serialization of the content fingerprint (SHA-256, lowercase hex) is fixed
and length-delimited, so no page text can be mistaken for a separator:

    b"thesisguard-content-fingerprint\\n"
    b"format=1\\n"
    b"canonical_text_version=<int>\\n"
    b"page_count=<N>\\n"
    for each page 1..N (page numbers must be exactly 1..N):
        b"page=<number>\\n" b"bytes=<len(utf8)>\\n" <utf8 text> b"\\n"

Blank pages are included with bytes=0. No Unicode normalisation is applied:
offsets are exact Python string indexes into exactly this text. Changing this
serialization means bumping FORMAT (a golden test vector guards it).
"""

import hashlib
import json
from collections.abc import Iterable

from backend.modules.documents import page_text

FORMAT = 1
STRUCTURE_FORMAT = 1


class ContentIdentityError(ValueError):
    """The pages do not form a valid 1..N sequence."""


def content_fingerprint(pages: Iterable[tuple[int, str]],
                        canonical_text_version: int | None = None) -> str:
    """
    `pages`: (page_number, canonical_text) pairs, in any order. The policy
    version is read at call time (page_text.CANONICAL_TEXT_VERSION).
    """
    if canonical_text_version is None:
        canonical_text_version = page_text.CANONICAL_TEXT_VERSION
    ordered = sorted(pages, key=lambda pair: pair[0])
    numbers = [number for number, _ in ordered]
    if numbers != list(range(1, len(ordered) + 1)):
        raise ContentIdentityError("page numbers must be exactly 1..N")

    digest = hashlib.sha256()
    digest.update(b"thesisguard-content-fingerprint\n")
    digest.update(f"format={FORMAT}\n".encode("ascii"))
    digest.update(f"canonical_text_version={canonical_text_version}\n".encode("ascii"))
    digest.update(f"page_count={len(ordered)}\n".encode("ascii"))
    for number, text in ordered:
        data = text.encode("utf-8")
        digest.update(f"page={number}\nbytes={len(data)}\n".encode("ascii"))
        digest.update(data)
        digest.update(b"\n")
    return digest.hexdigest()


def structure_records(sections) -> list[dict]:
    """
    A canonical description of a structure, from detector drafts
    (SectionDraft, with parent_index) or stored rows (DocumentSection, with
    parent_id). Positions, never database ids.
    """
    sections = sorted(sections, key=lambda section: section.position)
    if sections and hasattr(sections[0], "parent_index"):
        by_index = {index: section.position for index, section in enumerate(sections)}

        def parent_position(section):
            return None if section.parent_index is None else by_index[section.parent_index]
    else:
        by_id = {section.id: section.position for section in sections}

        def parent_position(section):
            return None if section.parent_id is None else by_id[section.parent_id]

    return [
        {
            "position": section.position,
            "level": section.level,
            "parent_position": parent_position(section),
            "numbering": section.numbering,
            "title": section.title,
            "section_type": section.section_type,
            "start_page": section.start_page,
            "start_offset": section.start_offset,
            "end_page": section.end_page,
            "end_offset": section.end_offset,
        }
        for section in sections
    ]


def structure_fingerprint(sections, structure_version: int | None) -> str:
    """Fingerprint of a detected structure (an empty structure is valid too)."""
    payload = {
        "format": STRUCTURE_FORMAT,
        "structure_version": structure_version,
        "sections": structure_records(sections),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
