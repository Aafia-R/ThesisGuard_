"""CP7 stage A: deterministic content and structure fingerprints."""

import hashlib
from types import SimpleNamespace

import pytest

from backend.modules.documents.content_identity import (
    ContentIdentityError,
    content_fingerprint,
    structure_fingerprint,
)
from backend.modules.documents.page_text import CANONICAL_TEXT_VERSION

PAGES = [(1, "Title page"), (2, ""), (3, "Ünïcode — text\nline two")]
GOLDEN = "c2871685de6946882ea45d167e9e700c2e72bea889821590dad0f2e77a2ec3fa"


def test_serialization_matches_the_documented_format_and_golden_vector():
    expected = b"thesisguard-content-fingerprint\nformat=1\ncanonical_text_version=1\npage_count=3\n"
    for number, text in PAGES:
        data = text.encode("utf-8")
        expected += f"page={number}\nbytes={len(data)}\n".encode() + data + b"\n"
    assert CANONICAL_TEXT_VERSION == 1
    assert content_fingerprint(PAGES) == hashlib.sha256(expected).hexdigest() == GOLDEN


def test_order_of_input_does_not_matter_but_page_numbers_do():
    assert content_fingerprint(list(reversed(PAGES))) == GOLDEN
    for bad in ([(1, "a"), (3, "b")], [(0, "a")], [(1, "a"), (1, "b")], [(2, "a")]):
        with pytest.raises(ContentIdentityError):
            content_fingerprint(bad)


@pytest.mark.parametrize("pages", [
    [(1, "Title page"), (2, ""), (3, "Ünïcode — text\nline twO")],        # one character
    [(1, "Title page"), (2, " "), (3, "Ünïcode — text\nline two")],        # blank vs whitespace
    [(1, "Title page"), (2, "Ünïcode — text\nline two"), (3, "")],          # page order
    [(1, "Title page"), (2, "Ünïcode — text\nline two")],                    # blank page missing
    [(1, "Title page"), (2, ""), (3, "Ünïcode — text\nline two"), (4, "")],  # extra blank page
    [(1, "Title pag"), (2, "e"), (3, "Ünïcode — text\nline two")],          # same bytes, moved
    [(1, "Title page"), (2, ""), (3, "Unicode — text\nline two")],          # no normalisation
])
def test_any_change_to_text_order_or_pages_changes_the_fingerprint(pages):
    assert content_fingerprint(pages) != GOLDEN


def test_canonical_text_version_is_part_of_the_identity():
    assert content_fingerprint(PAGES, canonical_text_version=2) != GOLDEN


def section(position, parent=None, **values):
    base = dict(level=1 if parent is None else 2, numbering=str(position), title=f"S{position}",
                section_type=None, start_page=1, start_offset=position * 10, end_page=1,
                end_offset=position * 10 + 5)
    base.update(values)
    return base


def drafts(*specs):
    items = []
    for spec in specs:
        parent = spec.pop("parent", None)
        items.append(SimpleNamespace(position=spec.pop("position"), parent_index=parent, **spec))
    return items


def test_structure_fingerprint_is_the_same_for_drafts_and_stored_rows():
    d = drafts({"position": 1, **section(1)}, {"position": 2, "parent": 0, **section(2, parent=1)})
    rows = [SimpleNamespace(id=50, parent_id=None, position=1, **section(1)),
            SimpleNamespace(id=7, parent_id=50, position=2, **section(2, parent=1))]
    assert structure_fingerprint(d, 1) == structure_fingerprint(rows, 1)
    # Ids are irrelevant: different ids, same structure.
    rows2 = [SimpleNamespace(id=3, parent_id=None, position=1, **section(1)),
             SimpleNamespace(id=4, parent_id=3, position=2, **section(2, parent=1))]
    assert structure_fingerprint(rows2, 1) == structure_fingerprint(rows, 1)


def test_structure_fingerprint_changes_with_any_structural_fact():
    base = structure_fingerprint(drafts({"position": 1, **section(1)}), 1)
    assert structure_fingerprint(drafts({"position": 1, **section(1)}), 2) != base
    assert structure_fingerprint(drafts({"position": 1, **section(1, title="Other")}), 1) != base
    assert structure_fingerprint(drafts({"position": 1, **section(1, end_offset=99)}), 1) != base
    assert structure_fingerprint(drafts({"position": 1, **section(1, section_type="methodology")}), 1) != base
    assert structure_fingerprint([], 1) != base
    assert structure_fingerprint([], None) != structure_fingerprint([], 1)
