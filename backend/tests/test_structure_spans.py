"""
Boundary semantics: zero-based Python string offsets into the canonical page
text, exclusive ends, end-of-previous-page normalisation, non-empty spans,
and unique ownership.
"""

import pytest

from backend.modules.documents.structure.spans import (
    assign_boundaries,
    find_owner,
    section_text,
    span_has_text,
    validate_sections,
)
from backend.modules.documents.structure.types import SectionDraft


def draft(level, page, offset, title="t"):
    return SectionDraft(
        level=level, title=title, numbering=None, numbering_style=None,
        start_page=page, start_offset=offset, heading_text_source="native",
        detection_source="native_layout", confidence_score=0.9, offset_exact=True,
    )


def finish(sections, texts):
    assign_boundaries(sections, texts, max(texts))
    stack = []
    for index, section in enumerate(sections):
        while stack and sections[stack[-1]].level >= section.level:
            stack.pop()
        section.parent_index = stack[-1] if stack else None
        section.position = index + 1
        stack.append(index)
    validate_sections(sections, texts)
    return sections


def test_multiple_sections_on_one_page_and_unicode_offsets():
    # Unicode characters count as single Python characters.
    page = "Préface ✓\nRésumé 研究 text.\n2.1 Méthodes 😀\nbody"
    texts = {1: page}
    first = draft(1, 1, 0, "Préface")
    second = draft(2, 1, page.index("2.1"), "Méthodes")

    finish([first, second], texts)

    assert (first.end_page, first.end_offset) == (1, len(page))     # parent covers child
    assert (second.start_offset, second.end_offset) == (page.index("2.1"), len(page))
    assert section_text(texts, 1, second.start_offset, 1, second.end_offset) == "2.1 Méthodes 😀\nbody"
    assert texts[1][second.start_offset:second.start_offset + 3] == "2.1"


def test_sibling_ends_exactly_where_next_starts_on_same_page():
    page = "A heading\ntext\nB heading\nmore"
    texts = {1: page}
    a, b = draft(1, 1, 0), draft(1, 1, page.index("B heading"))
    finish([a, b], texts)

    assert (a.end_page, a.end_offset) == (1, page.index("B heading"))   # exclusive end
    assert section_text(texts, 1, a.start_offset, 1, a.end_offset) == "A heading\ntext\n"


def test_end_at_start_of_page_becomes_end_of_previous_page():
    texts = {1: "1 Intro\nbody", 2: "still intro", 3: "2 Method\nbody"}
    intro, method = draft(1, 1, 0), draft(1, 3, 0)
    finish([intro, method], texts)

    assert (intro.end_page, intro.end_offset) == (2, len(texts[2]))
    assert (method.end_page, method.end_offset) == (3, len(texts[3]))   # document end


def test_previous_page_blank_gives_end_offset_zero_and_span_still_has_text():
    texts = {1: "1 Intro\nbody", 2: "", 3: "2 Method"}
    intro, method = draft(1, 1, 0), draft(1, 3, 0)
    finish([intro, method], texts)

    assert (intro.end_page, intro.end_offset) == (2, 0)   # blank page 2: its end is 0
    assert span_has_text(texts, intro)


def test_span_over_only_blank_text_is_empty():
    texts = {1: "text before   ", 2: "   ", 3: "next"}
    section = draft(1, 1, 11)
    section.end_page, section.end_offset = 2, 3
    # end_page > start_page alone does NOT mean there is text in the span.
    assert not span_has_text(texts, section)


def test_ownership_is_the_deepest_containing_section():
    texts = {1: "1 Intro\npara\n1.1 Aims\naims text", 2: "2 Next\ntext"}
    intro, aims, nxt = draft(1, 1, 0), draft(2, 1, texts[1].index("1.1")), draft(1, 2, 0)
    finish([intro, aims, nxt], texts)

    assert find_owner([intro, aims, nxt], 1, texts[1].index("para")) is intro
    assert find_owner([intro, aims, nxt], 1, texts[1].index("aims text")) is aims
    assert find_owner([intro, aims, nxt], 2, 0) is nxt


@pytest.mark.parametrize("mutate, message", [
    (lambda s: setattr(s[1], "start_offset", 999), "outside"),
    (lambda s: setattr(s[1], "level", 1) or setattr(s[1], "parent_index", 0), "level"),
    (lambda s: setattr(s[1], "position", 5), "positions"),
])
def test_validation_rejects_broken_sections(mutate, message):
    texts = {1: "1 Intro\nbody\n1.1 Aims\ntext"}
    sections = finish([draft(1, 1, 0), draft(2, 1, texts[1].index("1.1"))], texts)
    mutate(sections)
    with pytest.raises(ValueError, match=message):
        validate_sections(sections, texts)
