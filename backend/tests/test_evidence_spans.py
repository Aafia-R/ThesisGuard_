"""CP7 stage B: deterministic evidence spans, and quotes located in page excerpts."""

import pytest

from backend.ai.evidence import SuppliedPage
from backend.ai.grounding import ground_output
from backend.ai.prompts import build_messages, collect
from backend.ai.tasks import GuardrailPolicy
from backend.modules.evidence.spans import (
    EvidenceSpan,
    SpanError,
    match_kind,
    quote_sha256,
    slice_span,
    validate_span,
)
from backend.shared.data_classification import DataClass
from backend.tests.ai_support import DraftOutput, draft_input, make_task, question

PAGE = ("3.2 Sampling\n\nWe surveyed 40 undergraduate students at one university to measure "
        "viva confidence.\n\nParticipants were recruited through a departmental mailing list.")
TEXTS = {1: "Cover", 24: PAGE}
FP = "a" * 64


def test_spans_slice_exact_text_and_reject_malformed_or_stale_spans():
    start = PAGE.index("We surveyed")
    span = EvidenceSpan(7, 24, start, start + 11)
    assert slice_span(span, TEXTS) == "We surveyed"
    assert validate_span(span, TEXTS, recorded_fingerprint=FP, current_fingerprint=FP) == "We surveyed"

    for bad in [(7, 0, 0, 1), (7, 1, -1, 2), (7, 1, 5, 5), (7, 1, 6, 5)]:
        with pytest.raises(SpanError, match="malformed_span"):
            EvidenceSpan(*bad)
    with pytest.raises(SpanError, match="page_missing"):
        slice_span(EvidenceSpan(7, 99, 0, 1), TEXTS)
    with pytest.raises(SpanError, match="offsets_out_of_range"):
        slice_span(EvidenceSpan(7, 1, 0, 50), TEXTS)
    with pytest.raises(SpanError, match="stale_content"):
        validate_span(span, TEXTS, recorded_fingerprint=FP, current_fingerprint="b" * 64)
    with pytest.raises(SpanError, match="stale_content"):
        validate_span(span, TEXTS, recorded_fingerprint=None, current_fingerprint=None)


def test_match_kind_and_hash():
    assert match_kind("a b", "a b") == "exact"
    assert match_kind("a  b", "a\nb") == "whitespace"
    with pytest.raises(SpanError):
        match_kind("a b", "a c")
    assert len(quote_sha256("x")) == 64


# --- Excerpts: quotes are located in part of a page, offsets map to the full page ----------


def excerpt(start, end, page=24):
    return SuppliedPage.excerpt(7, page, TEXTS[page], start, end)


QUOTE = "We surveyed 40 undergraduate students at one university"
TAIL = "Participants were recruited through a departmental mailing list"


def ground(pages, *items):
    collected = collect(draft_input(pages=pages))
    questions = []
    for item in items:
        item = dict(item)
        q = question(quote=item.pop("quote"))
        q["evidence"][0].update(item)            # optional start_offset / end_offset
        questions.append(q)
    output = DraftOutput(questions=questions)
    report = ground_output(output, collected, GuardrailPolicy(min_grounded_items=0))
    return output, report


def test_excerpt_is_confidential_and_labelled_in_the_prompt():
    part = excerpt(PAGE.index("We"), len(PAGE))
    assert part.data_class is DataClass.CONFIDENTIAL and part.is_excerpt
    assert part.start_offset == PAGE.index("We")
    collected = collect(draft_input(pages=[part]))
    _, user = build_messages(make_task(), draft_input(pages=[part]), collected)
    assert "page: 24 (excerpt)" in user.content and "3.2 Sampling" not in user.content
    with pytest.raises(ValueError):
        SuppliedPage.excerpt(7, 24, PAGE, 10, 5)


def test_quotes_in_excerpts_get_full_page_offsets():
    first = PAGE.index("We")
    second = PAGE.index("Participants")
    output, report = ground(
        [excerpt(first, second - 2), excerpt(second, len(PAGE))],       # two excerpts of one page
        {"quote": QUOTE}, {"quote": TAIL},
    )
    located = [(q.page_number, q.start_offset, q.end_offset) for q in report.located]
    assert located == [(24, first, first + len(QUOTE)), (24, second, second + len(TAIL))]
    assert PAGE[located[1][1]:located[1][2]] == TAIL
    assert output.questions[0].evidence[0].start_offset == first


def test_quotes_outside_the_supplied_excerpt_are_not_located():
    output, report = ground([excerpt(PAGE.index("Participants"), len(PAGE))], {"quote": QUOTE})
    assert report.items_dropped == 1 and "quote_not_found_on_page" in report.failures


def test_model_supplied_offsets_must_be_full_page_offsets_inside_an_excerpt():
    first = PAGE.index("We")
    part = excerpt(first, len(PAGE))
    good = {"quote": QUOTE, "start_offset": first, "end_offset": first + len(QUOTE)}
    relative = {"quote": QUOTE, "start_offset": 0, "end_offset": len(QUOTE)}   # excerpt-relative: wrong
    _, report = ground([part], dict(good))
    assert report.items_kept == 1
    _, report = ground([part], dict(relative))
    assert "offsets_do_not_match_quote" in report.failures


def test_whole_pages_still_work_as_before():
    _, report = ground([SuppliedPage.excerpt(7, 24, PAGE, 0, len(PAGE))], {"quote": QUOTE})
    assert report.items_kept == 1 and report.located[0].start_offset == PAGE.index("We")
