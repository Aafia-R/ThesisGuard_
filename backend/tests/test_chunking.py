"""CP7 stage C: section-aware chunking invariants (pure functions)."""

import random

import pytest

from backend.modules.retrieval import chunking
from backend.modules.retrieval.chunking import (
    MAX_CHARS,
    ChunkingError,
    PageText,
    SectionInfo,
    build_chunks,
    chunk_text,
    verify,
)


def eligible(text):
    return sum(1 for c in text if not c.isspace())


def covered_characters(chunks, pages):
    """Set of (page, offset) of every non-whitespace character inside a chunk."""
    texts = {p.page_number: p.text for p in pages}
    seen = []
    for chunk in chunks:
        for page, start, end in chunk.segments:
            seen += [(page, i) for i in range(start, end) if not texts[page][i].isspace()]
    return seen


def all_eligible(pages):
    return [(p.page_number, i) for p in pages for i, c in enumerate(p.text) if not c.isspace()]


def assert_invariants(chunks, pages, sections):
    covered = covered_characters(chunks, pages)
    assert len(covered) == len(set(covered)), "a character is in two chunks"
    assert sorted(covered) == sorted(all_eligible(pages)), "an eligible character is missing"
    texts = {p.page_number: p.text for p in pages}
    for chunk in chunks:
        assert chunk.char_count <= MAX_CHARS * 2 + 4          # a chunk may span a page break
        assert chunk.kind in chunking.KINDS
        assert chunk.eligible_char_count == sum(eligible(texts[p][s:e]) for p, s, e in chunk.segments)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def section(position, level, start, end, parent=None, type_=None, title=None):
    return SectionInfo(position, level, parent, title or f"S{position}", type_, *start, *end)


def paragraph(rng, words):
    vocab = ["thesis", "sample", "method", "data", "élève", "naïve", "über", "研究", "result", "model"]
    return " ".join(rng.choice(vocab) for _ in range(words)) + "."


def random_page(rng, number):
    if rng.random() < 0.15:
        return PageText(number, "")                               # blank page
    paragraphs = [paragraph(rng, rng.randint(3, 120)) for _ in range(rng.randint(1, 8))]
    if rng.random() < 0.2:
        paragraphs.append(paragraph(rng, 700))                     # one very long paragraph
    separator = rng.choice(["\n\n", "\n \n", "\n\n\n"])
    return PageText(number, separator.join(paragraphs))


@pytest.mark.parametrize("seed", range(25))
def test_random_documents_without_sections_are_fully_covered(seed):
    rng = random.Random(seed)
    pages = [random_page(rng, n) for n in range(1, rng.randint(1, 6) + 1)]
    if not any(p.text for p in pages):
        pages[0] = PageText(1, "x")
    chunks = build_chunks(pages, [])
    assert_invariants(chunks, pages, [])
    assert all(c.kind == "body" and c.region_position == 0 for c in chunks)


def nested_document():
    p1 = "Title of the thesis\n\nBy someone"
    p2 = ("1 Introduction\n\nIntro text about the research problem.\n\n"
          "1.1 Aims\n\nThe aims are stated here.")
    p3 = ("2 Method\n\nOwn method text before subsections.\n\n2.1 Sampling\n\nWe sampled forty students.\n\n"
          "References\n\nSmith, J. (2020). A paper.")
    pages = [PageText(1, p1), PageText(2, p2), PageText(3, p3)]
    sections = [
        section(1, 1, (2, 0), (3, 0), title="1 Introduction"),
        section(2, 2, (2, p2.index("1.1")), (3, 0), parent=1, title="1.1 Aims"),
        section(3, 1, (3, 0), (3, p3.index("References")), type_="methodology", title="2 Method"),
        section(4, 2, (3, p3.index("2.1")), (3, p3.index("References")), parent=3, title="2.1 Sampling"),
        section(5, 1, (3, p3.index("References")), (3, len(p3)), type_="references", title="References"),
    ]
    # Section ends at (3, 0) must be normalised to the end of page 2, as the detector does.
    sections = [s if s.end_page != 3 or s.end_offset != 0 else
                SectionInfo(*[*vars(s).values()][:7], 2, len(p2)) for s in sections]
    return pages, sections


def test_chunks_respect_section_boundaries_and_inherit_types():
    pages, sections = nested_document()
    chunks = build_chunks(pages, sections)
    assert_invariants(chunks, pages, sections)
    texts = {p.page_number: p.text for p in pages}
    summary = [(c.region_position, c.kind, c.section_type, chunk_text(c.segments, texts)) for c in chunks]
    assert summary == [
        (0, "front_matter", None, "Title of the thesis\n\nBy someone"),
        (1, "body", None, "1 Introduction\n\nIntro text about the research problem."),
        (2, "body", None, "1.1 Aims\n\nThe aims are stated here."),
        (3, "body", "methodology", "2 Method\n\nOwn method text before subsections."),
        (4, "body", "methodology", "2.1 Sampling\n\nWe sampled forty students."),   # inherited type
        (5, "references", "references", "References\n\nSmith, J. (2020). A paper."),
    ]
    assert chunks[1].section_label == "1 Introduction"


def test_long_regions_split_at_paragraphs_and_long_paragraphs_at_sentences():
    rng = random.Random(7)
    sentences = " ".join(f"Sentence number {i} explains part of the method in detail." for i in range(120))
    text = "\n\n".join([paragraph(rng, 60) for _ in range(6)] + [sentences])
    pages = [PageText(1, text)]
    chunks = build_chunks(pages, [])
    assert_invariants(chunks, pages, [])
    assert all(c.char_count <= MAX_CHARS for c in chunks)
    texts = {1: text}
    long_pieces = [chunk_text(c.segments, texts) for c in chunks if "Sentence number" in chunk_text(c.segments, texts)]
    assert all(piece.endswith(".") for piece in long_pieces[:-1])       # cut after a sentence


def test_a_chunk_may_continue_across_pages_within_one_region():
    pages = [PageText(1, "Short start of a paragraph"), PageText(2, "and its continuation on the next page.")]
    chunks = build_chunks(pages, [])
    assert len(chunks) == 1 and chunks[0].segments == [(1, 0, 26), (2, 0, 38)]
    assert (chunks[0].start_page, chunks[0].end_page) == (1, 2)


def test_ocr_characters_are_counted():
    pages = [PageText(1, "native words\n\nocr words here", ocr_from=14), PageText(2, "all ocr", ocr_from=0)]
    chunks = build_chunks(pages, [])
    assert sum(c.ocr_char_count for c in chunks) == eligible("ocr words here") + eligible("all ocr")


def test_build_is_deterministic():
    pages, sections = nested_document()
    first = [(c.segments, c.text_sha256, c.kind) for c in build_chunks(pages, sections)]
    second = [(c.segments, c.text_sha256, c.kind) for c in build_chunks(pages, sections)]
    assert first == second


def test_verification_catches_missing_overlapping_or_boundary_crossing_chunks():
    pages, sections = nested_document()
    chunks = build_chunks(pages, sections)
    with pytest.raises(ChunkingError, match="not covered"):
        verify(chunks[:-1], pages, sections)
    duplicated = chunks + [chunking.ChunkDraft(**{**vars(chunks[0]), "chunk_index": 99})]
    with pytest.raises(ChunkingError, match="overlapping"):
        verify(duplicated, pages, sections)
    crossing = chunking.ChunkDraft(**{**vars(chunks[3]), "segments": [(3, 0, len(pages[2].text))]})
    with pytest.raises(ChunkingError, match="crosses a section boundary"):
        verify([*chunks[:3], crossing], pages, sections)


def test_whitespace_only_pages_and_regions_produce_no_chunks():
    pages = [PageText(1, "   \n\n  "), PageText(2, "Real text.")]
    chunks = build_chunks(pages, [])
    assert [c.segments for c in chunks] == [[(2, 0, 10)]]


def test_build_chunks_runs_its_coverage_check(monkeypatch):
    """Defence in depth: if paragraph splitting ever lost text, building must fail, not continue."""
    pages = [PageText(1, "First paragraph.\n\nSecond paragraph.")]
    original = chunking._paragraphs

    def lossy(pages_, segments):
        return list(original(pages_, segments))[:-1]

    monkeypatch.setattr(chunking, "_paragraphs", lossy)
    with pytest.raises(ChunkingError, match="not covered"):
        build_chunks(pages, [])
