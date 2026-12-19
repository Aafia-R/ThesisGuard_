"""
Section detection on structurally different synthetic theses.

IMPORTANT: these synthetic PDFs show that the detector behaves as designed
on these constructed cases. They do NOT establish accuracy on real-world
theses, which vary far more; that needs local calibration on real documents.
"""

import time
from pathlib import Path

import pytest

from backend.modules.documents.processors import pdf_processor
from backend.modules.documents.structure.pipeline import inputs_from_page_records, run_detection
from backend.modules.documents.structure.types import ALLOWED_PROVENANCE, PageInput
from backend.tests.pdf_factory import make_structured_pdf as build

P = ("p", "Body text explains the research context in plain thesis prose here.")


@pytest.fixture(autouse=True)
def no_ocr(monkeypatch):
    monkeypatch.setattr(pdf_processor, "resolve_tesseract_cmd", lambda configured: None)


@pytest.fixture
def detect(tmp_path):
    def run(pdf: bytes):
        path = tmp_path / f"{time.perf_counter_ns()}.pdf"
        path.write_bytes(pdf)
        result = pdf_processor.process_pdf(path, tmp_path / path.stem)
        structure = result["structure_input"]
        pages = inputs_from_page_records(
            result["pages"], structure["layout_rows"], structure["page_heights"]
        )
        return run_detection(pages, structure["bookmarks"])
    return run


def outline(sections):
    """(level, numbering, title, parent position) for compact assertions."""
    return [
        (s.level, s.numbering, s.title,
         sections[s.parent_index].position if s.parent_index is not None else None)
        for s in sections
    ]


NUMBERED = [
    [("h", "1 Introduction", 18), P, P, ("h", "1.1 Background", 14), P, ("h", "1.1.1 Prior Systems", 12), P],
    [P, ("h", "1.2 Research Questions", 14), P],
    [("h", "2 Methodology", 18), P, ("h", "2.1 Sampling", 14), P],
]
NUMBERED_OUTLINE = [
    (1, "1", "Introduction", None),
    (2, "1.1", "Background", 1),
    (3, "1.1.1", "Prior Systems", 2),
    (2, "1.2", "Research Questions", 1),
    (1, "2", "Methodology", None),
    (2, "2.1", "Sampling", 5),
]


# --- Positive profiles ---------------------------------------------------------


def test_numbered_thesis_with_bookmarks_uses_combined_evidence(detect):
    toc = [[1, "1 Introduction", 1], [2, "1.1 Background", 1], [3, "1.1.1 Prior Systems", 1],
           [2, "1.2 Research Questions", 2], [1, "2 Methodology", 3], [2, "2.1 Sampling", 3]]
    sections = detect(build(NUMBERED, toc=toc))

    assert outline(sections) == NUMBERED_OUTLINE
    assert {(s.heading_text_source, s.detection_source) for s in sections} == {("native", "combined")}
    assert all("bookmark_match" in s.evidence for s in sections)


def test_same_thesis_without_bookmarks_gives_same_tree_from_layout(detect):
    sections = detect(build(NUMBERED))

    assert outline(sections) == NUMBERED_OUTLINE
    assert {s.detection_source for s in sections} == {"native_layout"}
    assert sections[0].section_type == "introduction"
    assert sections[4].section_type == "methodology"


def test_roman_chapters_split_over_two_lines_with_unnumbered_subsections(detect):
    sections = detect(build([
        [("h", "CHAPTER I", 18), ("h", "INTRODUCTION", 18), P, ("h", "Problem Statement", 13), P],
        [("h", "CHAPTER II", 18), ("h", "REVIEW OF RELATED LITERATURE", 18), P, ("h", "Foreign Studies", 13), P],
    ]))

    assert outline(sections) == [
        (1, "I", "INTRODUCTION", None),
        (2, None, "Problem Statement", 1),
        (1, "II", "REVIEW OF RELATED LITERATURE", None),
        (2, None, "Foreign Studies", 3),
    ]
    assert "multi_line_heading" in sections[0].evidence
    assert sections[2].section_type == "literature_review"


def test_unnumbered_headings_levels_come_from_this_documents_styles(detect):
    sections = detect(build([
        [("h", "Introduction", 18), P, ("h", "Methods", 18), P, ("h", "Participants", 13), P],
        [("h", "Results", 18), P, ("h", "Discussion", 18), P],
    ]))

    assert outline(sections) == [
        (1, None, "Introduction", None), (1, None, "Methods", None),
        (2, None, "Participants", 2), (1, None, "Results", None), (1, None, "Discussion", None),
    ]


def test_custom_section_names_need_no_vocabulary(detect):
    sections = detect(build([
        [("h", "Why Nobody Reads Manuals", 16), P, P],
        [("h", "Building the Prototype", 16), P, ("h", "What Users Told Us", 16), P],
    ]))

    assert [s.title for s in sections] == ["Why Nobody Reads Manuals", "Building the Prototype", "What Users Told Us"]
    assert all(s.section_type is None for s in sections)
    assert all(not any(e.startswith("vocabulary") for e in s.evidence) for s in sections)


def test_ieee_roman_with_lettered_subsections_and_appendix(detect):
    sections = detect(build([
        [("h", "I. INTRODUCTION", 14), P, ("h", "A. Motivation", 12), P, ("h", "B. Contributions", 12), P],
        [("h", "II. SYSTEM DESIGN", 14), P, ("h", "Appendix A Survey Instrument", 14), P],
    ]))

    assert outline(sections) == [
        (1, "I", "INTRODUCTION", None), (2, "A", "Motivation", 1), (2, "B", "Contributions", 1),
        (1, "II", "SYSTEM DESIGN", None), (1, "A", "Survey Instrument", None),
    ]
    assert sections[-1].numbering_style == "appendix"
    assert sections[-1].section_type == "appendix"


def test_heading_at_page_bottom_and_long_sections_span_pages(detect):
    pages = [[("h", "1 Introduction", 18)] + [P] * 40 + [("h", "2 Literature Review", 18)]]
    pages += [[P] * 10 for _ in range(8)]
    pages += [[("h", "3 Method", 18), P, ("h", "3.1 Design", 14), P, ("h", "3.2 Data", 14), P]]
    sections = detect(build(pages))

    review = sections[1]
    assert (review.start_page, review.end_page) == (1, 9)     # bottom of page 1 .. page 9
    method_children = [s for s in sections if s.parent_index == 2]
    assert [s.start_page for s in method_children] == [10, 10]   # several on one page


def test_ocr_pages_give_text_only_capped_uncertain_headings():
    def page(number, text):
        return PageInput(number, text, "ocr", "", None, None)

    sections = run_detection([
        page(1, "1 INTRODUCTION\n\nScanned body text of the introduction is here.\nIt continues."),
        page(2, "2 METHODOLOGY\n\nThe scanned method chapter text continues here."),
    ], [])

    assert [s.title for s in sections] == ["INTRODUCTION", "METHODOLOGY"]
    assert {(s.heading_text_source, s.detection_source) for s in sections} == {("ocr", "ocr_text")}
    assert all(s.confidence_score <= 0.6 and "ocr_text_only" in s.evidence for s in sections)


def test_inconsistent_numbering_still_builds_tree_with_lower_confidence(detect):
    sections = detect(build([
        [("h", "1 Introduction", 18), P, ("h", "2 Background", 18), P],
        [("h", "4 Results", 18), P, ("h", "3.1 Orphan Subsection", 14), P],
    ]))

    assert [s.numbering for s in sections] == ["1", "2", "4", "3.1"]
    assert "numbering:out_of_sequence" in sections[2].evidence
    assert "numbering:missing_parent" in sections[3].evidence


def test_bookmark_without_matching_text_is_kept_as_uncertain(detect):
    sections = detect(build(
        [[("h", "1 Introduction", 18), P], [P, P]],
        toc=[[1, "1 Introduction", 1], [1, "Appendix: Raw Data", 2]],
    ))

    appendix = sections[-1]
    assert (appendix.heading_text_source, appendix.detection_source) == ("bookmark", "bookmark")
    assert appendix.offset_exact is False and appendix.confidence_score < 0.6


def test_junk_bookmarks_are_ignored(detect):
    sections = detect(build(
        [[("h", "1 Introduction", 18), P], [("h", "2 Method", 18), P], [P]],
        toc=[[1, "Page 1", 1], [1, "Page 2", 2], [1, "Page 3", 3]],
    ))

    assert [s.title for s in sections] == ["Introduction", "Method"]
    assert {s.detection_source for s in sections} == {"native_layout"}


def test_every_section_has_permitted_provenance(detect):
    sections = detect(build(NUMBERED, toc=[[1, "1 Introduction", 1], [1, "Missing Heading", 2]]))
    assert all((s.heading_text_source, s.detection_source) in ALLOWED_PROVENANCE for s in sections)


# --- Negative cases: false headings ------------------------------------------------------


def test_no_false_headings_from_captions_headers_footers_bold_text_tables_and_references(detect):
    sections = detect(build([
        [("hr", "Table of Contents", 16),
         ("p", "1 Introduction ........ 2"), ("p", "2 Results ........ 3"), ("p", "References ........ 4")],
        [("h", "1 Introduction", 18), P,
         ("cap", "Figure 1.1: Overall system architecture"),
         ("bp", "This bold sentence is emphasis inside a normal paragraph of text."),
         ("bp", "Another bold sentence continues the emphasised paragraph here too."),
         ("bp", "And a third bold line makes this a bold paragraph style overall."),
         ("bp", "Key finding"),
         ("p", "The Introduction above explains why Methodology matters to this study."), P],
        [("h", "2 Results", 18), ("cap", "Table 2.1: Participant scores"),
         ("row", ["Group", "Mean", "SD", "N"], True),
         ("row", ["Control", "24.1", "3.2", "40"], False),
         ("row", ["Treatment", "29.5", "2.9", "40"], False), P],
        [("h", "References", 18),
         ("p", "1. Smith, J. (2020). Preparing for the viva. Journal of Theses."),
         ("p", "[2] Brown, K. et al. (2019). Examining doctoral work."),
         ("p", "Clark, L. (2018). Assessment Methods")],
    ], running_header="Adaptive Viva Preparation - PhD Thesis", page_numbers=True))

    titles = [s.title for s in sections]
    assert titles == ["Table of Contents", "Introduction", "Results", "References"]
    assert sections[0].section_type == "table_of_contents"
    # The printed contents page corroborated the real headings.
    assert "toc_match" in sections[1].evidence and "toc_match" in sections[2].evidence


def test_document_without_headings_has_no_sections(detect):
    essay = [[P] * 30 for _ in range(3)]
    assert detect(build(essay)) == []


# --- Table heuristics are evidence, not automatic rejection --------------------------------


def test_heading_with_separated_fragments_is_kept(detect):
    sections = detect(build([
        # Gaps of ~45pt and ~60pt: both wider than 3x the body font size.
        [("frag", [(72, "CHAPTER"), (205, "4"), (275, "RESULTS")], 18, True), P,
         ("frag", [(72, "4.1"), (140, "Descriptive Statistics")], 14, True), P],
    ]))

    assert [s.title for s in sections] == ["RESULTS", "Descriptive Statistics"]
    assert "table:separated_fragments" in sections[0].evidence   # recorded, yet still detected


def test_bold_table_header_row_is_not_a_heading(detect):
    sections = detect(build([
        [("h", "3 Analysis", 18), P,
         ("row", ["Variable", "Before", "After", "Change"], True),
         ("row", ["Accuracy", "0.71", "0.84", "+0.13"], False),
         ("row", ["Recall", "0.65", "0.80", "+0.15"], False), P],
    ]))

    assert [s.title for s in sections] == ["Analysis"]


# --- Performance -----------------------------------------------------------------------------


def test_three_hundred_pages_are_detected_quickly(tmp_path):
    pages = []
    for chapter in range(1, 11):
        pages.append([("h", f"{chapter} Chapter Title {chapter}", 18)] + [P] * 30)
        for section in range(1, 30):
            pages.append([("h", f"{chapter}.{section} Section {section}", 14)] + [P] * 30)
    assert len(pages) == 300

    path = tmp_path / "long.pdf"
    path.write_bytes(build(pages))
    result = pdf_processor.process_pdf(path, tmp_path / "out")
    structure = result["structure_input"]
    inputs = inputs_from_page_records(
        result["pages"], structure["layout_rows"], structure["page_heights"]
    )

    # Time the detector itself (page rendering is measured elsewhere).
    started = time.perf_counter()
    sections = run_detection(inputs, structure["bookmarks"])
    elapsed = time.perf_counter() - started

    assert len(sections) == 300
    assert elapsed < 10   # ~0.7 s measured; generous bound for slower machines
