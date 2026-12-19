"""
Section boundary semantics (the contract every stored section obeys).

Positions are (page_number, offset). Offsets are zero-based Python string
indexes into the exact canonical text of that page (DocumentPage.text).
Every span is half-open: [start, end), the end position is NOT included.

A section's span covers:
  - same page   (end_page == start_page): text[start_offset:end_offset]
  - cross page  (end_page >  start_page): start page from start_offset to
                its end, every page in between in full, end page up to
                end_offset
A section starts at its own heading and ends where the next section of the
same or a higher level (smaller or equal level number) starts. The last
such section ends at the end of the last page's text.

Normalisation: an end that falls at offset 0 of page P (P > start_page) is
stored as the end of page P-1, i.e. (P-1, len(text of P-1)). That offset is
0 when page P-1 is blank.

A section must contain at least one non-whitespace character somewhere in
its span; sections that do not are dropped by the detector.

Ownership: a position belongs to the DEEPEST section whose span contains
it. Siblings never overlap and children lie inside their parents, so the
owner is unique. Text before the first heading belongs to no section.
"""

from backend.modules.documents.structure.types import SectionDraft


def span_segments(texts: dict[int, str], start_page, start_offset, end_page, end_offset):
    """Yield (page_number, text_slice) for every page part inside a span."""
    for page_number in range(start_page, end_page + 1):
        text = texts.get(page_number, "")
        begin = start_offset if page_number == start_page else 0
        end = end_offset if page_number == end_page else len(text)
        yield page_number, text[begin:end]


def span_has_text(texts: dict[int, str], section: SectionDraft) -> bool:
    return any(
        not segment.isspace() and segment != ""
        for _, segment in span_segments(
            texts, section.start_page, section.start_offset,
            section.end_page, section.end_offset,
        )
    )


def section_text(texts: dict[int, str], start_page, start_offset, end_page, end_offset) -> str:
    """The section's text, pages joined by a blank line."""
    return "\n\n".join(
        segment for _, segment in span_segments(
            texts, start_page, start_offset, end_page, end_offset
        )
    )


def assign_boundaries(sections: list[SectionDraft], texts: dict[int, str], last_page: int) -> None:
    """Set end_page/end_offset on sections already sorted by start position."""
    for index, section in enumerate(sections):
        following = next(
            (later for later in sections[index + 1:] if later.level <= section.level),
            None,
        )

        if following is not None:
            end_page, end_offset = following.start_page, following.start_offset
        else:
            end_page, end_offset = last_page, len(texts.get(last_page, ""))

        if end_offset == 0 and end_page > section.start_page:
            end_page -= 1
            end_offset = len(texts.get(end_page, ""))

        section.end_page = end_page
        section.end_offset = end_offset


def _position(page: int, offset: int) -> tuple[int, int]:
    return (page, offset)


def find_owner(sections, page_number: int, offset: int):
    """Deepest section containing (page_number, offset), or None."""
    target = _position(page_number, offset)
    owner = None

    for section in sections:
        start = _position(section.start_page, section.start_offset)
        end = _position(section.end_page, section.end_offset)

        # (page, offset) tuples compare page first, then offset, which is
        # exactly reading order, so a half-open span test is enough.
        if start <= target < end:
            if owner is None or section.level > owner.level:
                owner = section

    return owner


def validate_sections(sections: list[SectionDraft], texts: dict[int, str]) -> None:
    """
    Enforce the rules SQL constraints cannot express. Raises ValueError.
    Called before anything is written to the database.
    """
    for index, section in enumerate(sections):
        for page, offset in [
            (section.start_page, section.start_offset),
            (section.end_page, section.end_offset),
        ]:
            if page not in texts:
                raise ValueError(f"section {index}: page {page} does not exist")
            if not 0 <= offset <= len(texts[page]):
                raise ValueError(f"section {index}: offset {offset} outside page {page}")

        start = (section.start_page, section.start_offset)
        end = (section.end_page, section.end_offset)
        if not start < end:
            raise ValueError(f"section {index}: end is not after start")
        if not span_has_text(texts, section):
            raise ValueError(f"section {index}: span contains no text")

        if section.position != index + 1:
            raise ValueError(f"section {index}: positions must be 1..n in order")

        if section.parent_index is not None:
            if not 0 <= section.parent_index < index:
                raise ValueError(f"section {index}: parent must come earlier")
            parent = sections[section.parent_index]
            if section.level <= parent.level:
                raise ValueError(f"section {index}: level must exceed parent level")
            if not (
                (parent.start_page, parent.start_offset) <= start
                and end <= (parent.end_page, parent.end_offset)
            ):
                raise ValueError(f"section {index}: span must lie inside its parent")
