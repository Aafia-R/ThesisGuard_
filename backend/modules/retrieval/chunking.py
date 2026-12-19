"""
Section-aware chunking (pure functions, no database).

A chunk is a list of single-page SEGMENTS [(page, start, end), ...]: offsets
into the exact canonical page text, end exclusive. Chunk text is never stored;
it is re-sliced from the pages (chunk_text) and checked against text_sha256.

Coverage rules (verified on every build; a violation raises ChunkingError):
  1. Regions. Every character belongs to exactly one REGION: the text before
     the first heading, or a section's OWN text (its span minus its
     children's spans), following the existing "deepest section owns the
     character" rule (structure/spans.py).
  2. A chunk lies inside one region: chunks never cross a section boundary
     (parent, child or sibling).
  3. Eligible text = every non-whitespace character of every page. Chunk
     segments are disjoint and together contain EVERY eligible character
     exactly once. Nothing can silently disappear.
  4. Splitting: paragraphs (separated by blank lines or page breaks) are
     packed greedily towards TARGET_CHARS, never above MAX_CHARS; a longer
     paragraph is split at a sentence end, else at whitespace, else hard.
  5. No overlap is stored. Extra context is added only when reading, from
     neighbouring chunks of the same region, so coverage and term counts are
     never distorted.
  6. Every kind of region is chunked (front matter and references too);
     retrieval decides what to search.
"""

import hashlib
import re
from dataclasses import dataclass, field

from backend.modules.documents.structure.spans import find_owner

CHUNKER_VERSION = 1
TARGET_CHARS = 1200
MAX_CHARS = 2000
MIN_SPLIT_CHARS = 400

KINDS = ("body", "abstract", "front_matter", "references", "appendix")
_FRONT_MATTER_TYPES = {"table_of_contents", "list_of_figures", "list_of_tables",
                       "abbreviations", "acknowledgements"}
_PARAGRAPH_BREAK = re.compile(r"\n[^\S\n]*\n")
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*(?=\s)")


class ChunkingError(RuntimeError):
    """A coverage or containment invariant failed. Never silently ignored."""


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str
    ocr_from: int | None = None     # offset where OCR-derived text starts (None: no OCR text)


@dataclass(frozen=True)
class SectionInfo:
    position: int
    level: int
    parent_position: int | None
    label: str
    section_type: str | None
    start_page: int
    start_offset: int
    end_page: int
    end_offset: int


@dataclass
class ChunkDraft:
    chunk_index: int
    region_position: int            # owning section's position; 0 = before the first heading
    section_label: str | None
    section_type: str | None        # nearest typed section (self or ancestor)
    kind: str
    segments: list[tuple[int, int, int]]
    start_page: int = 0
    end_page: int = 0
    char_count: int = 0
    eligible_char_count: int = 0
    ocr_char_count: int = 0
    text_sha256: str = ""
    extra: dict = field(default_factory=dict)


def _eligible(text: str) -> int:
    return sum(1 for character in text if not character.isspace())


def page_text_from_row(page) -> PageText:
    """From a DocumentPage row (or anything with the same attributes)."""
    text = page.text
    if page.text_source == "ocr":
        ocr_from = 0
    elif page.text_source == "native_and_ocr":
        ocr_from = len(page.native_text.strip()) + 2
    else:
        ocr_from = None
    return PageText(page.page_number, text, ocr_from)


def section_infos(records: list[dict]) -> list[SectionInfo]:
    """From content_identity.structure_records(...)."""
    return [
        SectionInfo(
            position=r["position"], level=r["level"], parent_position=r["parent_position"],
            label=" ".join(part for part in (r["numbering"], r["title"]) if part).strip()[:300],
            section_type=r["section_type"], start_page=r["start_page"],
            start_offset=r["start_offset"], end_page=r["end_page"], end_offset=r["end_offset"],
        )
        for r in records
    ]


def chunk_text(segments, texts: dict[int, str]) -> str:
    """The chunk's text: its segments joined by a blank line."""
    return "\n\n".join(texts[page][start:end] for page, start, end in segments)


def _kind_and_topic(owner: SectionInfo | None, by_position: dict, has_sections: bool) -> tuple[str, str | None]:
    if owner is None:
        return ("front_matter" if has_sections else "body"), None
    topic, current = None, owner
    while current is not None:
        if current.section_type:
            topic = current.section_type
            break
        current = by_position.get(current.parent_position)
    if topic == "references":
        return "references", topic
    if topic == "abstract":
        return "abstract", topic
    if topic == "appendix":
        return "appendix", topic
    if topic in _FRONT_MATTER_TYPES:
        return "front_matter", topic
    return "body", topic


def _regions(pages: dict[int, PageText], sections: list[SectionInfo]):
    """Yield (owner_or_None, [segments]) in reading order."""
    last = max(pages)
    boundaries = {(1, 0), (last, len(pages[last].text))}
    for section in sections:
        boundaries.add((section.start_page, section.start_offset))
        boundaries.add((section.end_page, section.end_offset))
    ordered = sorted(boundaries)

    current_owner, current_segments = object(), []
    for (a_page, a_off), (b_page, b_off) in zip(ordered, ordered[1:]):
        segments = []
        for page in range(a_page, b_page + 1):
            start = a_off if page == a_page else 0
            end = b_off if page == b_page else len(pages[page].text)
            if start < end:
                segments.append((page, start, end))
        if not segments:
            continue
        owner = find_owner(sections, segments[0][0], segments[0][1])
        if owner is not current_owner:
            if current_segments:
                yield current_owner, current_segments
            current_owner, current_segments = owner, []
        current_segments.extend(segments)
    if current_segments:
        yield current_owner, current_segments


def _trimmed(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _paragraphs(pages: dict[int, PageText], segments):
    for page, seg_start, seg_end in segments:
        text = pages[page].text
        cursor = seg_start
        for match in _PARAGRAPH_BREAK.finditer(text, seg_start, seg_end):
            piece = _trimmed(text, cursor, match.start())
            if piece:
                yield from _split_long(text, page, *piece)
            cursor = match.end()
        piece = _trimmed(text, cursor, seg_end)
        if piece:
            yield from _split_long(text, page, *piece)


def _split_long(text: str, page: int, start: int, end: int):
    while end - start > MAX_CHARS:
        window_end = start + MAX_CHARS
        cut = None
        for match in _SENTENCE_END.finditer(text, start + MIN_SPLIT_CHARS, window_end):
            cut = match.end()
        if cut is None:
            space = max(text.rfind(" ", start + MIN_SPLIT_CHARS, window_end),
                        text.rfind("\n", start + MIN_SPLIT_CHARS, window_end))
            cut = space if space > start else window_end
        piece = _trimmed(text, start, cut)
        if piece:
            yield page, *piece
        rest = _trimmed(text, cut, end)
        if rest is None:
            return
        start, end = rest
    yield page, start, end


def build_chunks(page_list: list[PageText], sections: list[SectionInfo]) -> list[ChunkDraft]:
    if not page_list:
        return []
    pages = {page.page_number: page for page in page_list}
    by_position = {section.position: section for section in sections}
    chunks: list[ChunkDraft] = []

    for owner, segments in _regions(pages, sections):
        kind, topic = _kind_and_topic(owner, by_position, bool(sections))
        region_position = owner.position if owner else 0
        label = owner.label if owner else None

        current: list[tuple[int, int, int]] = []
        size = 0

        def flush():
            if current:
                chunks.append(_make_chunk(len(chunks), region_position, label, topic, kind, current, pages))

        for paragraph in _paragraphs(pages, segments):
            length = paragraph[2] - paragraph[1]
            if current and (size >= TARGET_CHARS or size + length > MAX_CHARS):
                flush()
                current, size = [], 0
            current.append(paragraph)
            size += length
        flush()

    verify(chunks, page_list, sections)
    return chunks


def _make_chunk(index, region_position, label, topic, kind, paragraphs, pages) -> ChunkDraft:
    merged: list[list[int]] = []
    for page, start, end in paragraphs:
        if merged and merged[-1][0] == page:
            merged[-1][2] = end
        else:
            merged.append([page, start, end])
    segments = [tuple(segment) for segment in merged]
    texts = {number: page.text for number, page in pages.items()}
    text = chunk_text(segments, texts)
    eligible = ocr = 0
    for page, start, end in segments:
        piece = texts[page][start:end]
        eligible += _eligible(piece)
        ocr_from = pages[page].ocr_from
        if ocr_from is not None:
            ocr += _eligible(texts[page][max(start, ocr_from):end]) if end > ocr_from else 0
    return ChunkDraft(
        chunk_index=index, region_position=region_position, section_label=label,
        section_type=topic, kind=kind, segments=segments,
        start_page=segments[0][0], end_page=segments[-1][0],
        char_count=sum(end - start for _, start, end in segments),
        eligible_char_count=eligible, ocr_char_count=ocr,
        text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def verify(chunks: list[ChunkDraft], page_list: list[PageText], sections: list[SectionInfo]) -> None:
    """Coverage and containment invariants (rules 1-3)."""
    texts = {page.page_number: page.text for page in page_list}
    by_page: dict[int, list[tuple[int, int]]] = {}
    by_position = {section.position: section for section in sections}

    for chunk in chunks:
        if not chunk.segments or chunk.eligible_char_count < 1:
            raise ChunkingError(f"chunk {chunk.chunk_index} is empty")
        owner = by_position.get(chunk.region_position) if chunk.region_position else None
        for page, start, end in chunk.segments:
            if page not in texts or not 0 <= start < end <= len(texts[page]):
                raise ChunkingError(f"chunk {chunk.chunk_index}: segment outside page {page}")
            for offset in (start, end - 1):
                if find_owner(sections, page, offset) is not owner:
                    raise ChunkingError(f"chunk {chunk.chunk_index} crosses a section boundary")
            by_page.setdefault(page, []).append((start, end))

    for page, text in texts.items():
        segments = sorted(by_page.get(page, []))
        for (_, previous_end), (next_start, _) in zip(segments, segments[1:]):
            if next_start < previous_end:
                raise ChunkingError(f"overlapping chunks on page {page}")
        covered = sum(_eligible(text[start:end]) for start, end in segments)
        if covered != _eligible(text):
            raise ChunkingError(f"page {page}: {_eligible(text) - covered} eligible characters not covered")
