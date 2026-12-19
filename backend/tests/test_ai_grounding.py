"""
Mechanical grounding: quotes are located on SUPPLIED pages at exact offsets of
the canonical text; external works must be supplied; nothing is claimed about
semantic support.
"""

import json

import pytest

from backend.ai import errors
from backend.ai.evidence import SuppliedWork
from backend.ai.grounding import locate
from backend.ai.service import Actor
from backend.ai.tasks import GuardrailPolicy
from backend.tests.ai_support import (
    PAGE_24, QUOTE_24, confidential_page, draft_input, make_service, make_task, output_json,
    question, synthetic_text,
)

ACTOR = Actor(1)
RUN = "test_question_draft"


def run(*questions, pages=None, spec=None, works=None):
    service, fake = make_service(spec=spec)
    fake.queue(output_json(*questions))
    return service.run_task(RUN, draft_input(pages=pages, works=works), actor=ACTOR)


def test_correct_quote_without_offsets_gets_computed_offsets():
    result = run(question())
    evidence = result.output.questions[0].evidence[0]
    assert PAGE_24[evidence.start_offset:evidence.end_offset] == QUOTE_24
    located = result.grounding.located[0]
    assert (located.document_id, located.page_number) == (7, 24)
    assert result.grounding.semantic_support == "not_evaluated"


def test_whitespace_differences_are_tolerated_but_offsets_point_at_real_text():
    page = confidential_page(24, "We surveyed  40\nundergraduate students at one university here.")
    result = run(question(quote="We surveyed 40 undergraduate students at one university"), pages=[page])
    evidence = result.output.questions[0].evidence[0]
    assert page.content.text[evidence.start_offset:evidence.end_offset] == "We surveyed  40\nundergraduate students at one university"


def test_unicode_offsets_are_python_string_indexes():
    text = "Résumé ✓ — 研究: We measured confidence across forty students ☺ here."
    quote = "We measured confidence across forty students"
    result = run(question(quote=quote), pages=[confidential_page(24, text)])
    evidence = result.output.questions[0].evidence[0]
    assert text[evidence.start_offset:evidence.end_offset] == quote


def test_correct_explicit_offsets_are_accepted_and_wrong_ones_rejected():
    start = PAGE_24.index(QUOTE_24)
    good = question()
    good["evidence"][0].update(start_offset=start, end_offset=start + len(QUOTE_24))
    assert run(good).grounding.quotes_located == 1

    bad = question()
    bad["evidence"][0].update(start_offset=start + 1, end_offset=start + 1 + len(QUOTE_24))
    with pytest.raises(errors.AIGroundingFailedError):
        run(bad)


@pytest.mark.parametrize("item, reason", [
    (question(quote="We interviewed 200 professors across ten universities"), "quote_not_found_on_page"),
    (question(page=99), "page_not_supplied"),
    (question(page=26), "page_not_supplied"),        # real page of the thesis, but not supplied
    (question(source="D2"), "page_not_supplied"),    # a document that was not supplied
    (question(quote="We surveyed"), "quote_too_short"),
    (question(reasoning="Smith et al. (2020) showed small samples fail."), "citation_in_free_text"),
    (question(reasoning="See https://example.org/paper for details."), "citation_in_free_text"),
    (question(reasoning="As shown in 10.1234/abcd.5678, samples matter."), "citation_in_free_text"),
    (question(reasoning="Small samples are weak (Brown, 2019)."), "citation_in_free_text"),
])
def test_ungrounded_items_are_dropped_with_a_reason(item, reason):
    result = run(question(), item)          # one good item, one bad
    assert len(result.output.questions) == 1
    assert result.grounding.items_dropped == 1
    assert result.grounding.failures[reason] == 1


def test_all_items_ungrounded_fails():
    with pytest.raises(errors.AIGroundingFailedError):
        run(question(page=99))


def test_reject_policy_rejects_the_whole_output():
    spec = make_task(guardrails=GuardrailPolicy(on_ungrounded="reject"))
    with pytest.raises(errors.AIGroundingFailedError):
        run(question(), question(page=99), spec=spec)


def _work(abstract=True):
    return SuppliedWork(
        work_id="openalex:W123", doi="10.1000/xyz",
        title=synthetic_text("Viva preparation in higher education"),
        abstract=synthetic_text("We find that mock vivas improve confidence among doctoral students.") if abstract else None,
    )


def test_external_references_must_be_supplied_and_have_an_honest_basis():
    spec = make_task(guardrails=GuardrailPolicy(allow_external_evidence=True))
    abstract_quote = "mock vivas improve confidence among doctoral students"

    ok = run(question(external=[{"work": "W1", "basis": "abstract", "quote": abstract_quote}]),
             spec=spec, works=[_work()])
    assert ok.grounding.items_kept == 1

    cases = [
        ({"work": "W2", "basis": "metadata"}, [_work()], "work_not_supplied"),
        ({"work": "W1", "basis": "full_text"}, [_work()], "full_text_not_available_in_v1"),
        ({"work": "W1", "basis": "abstract"}, [_work(abstract=False)], "basis_not_available_for_work"),
        ({"work": "W1", "basis": "abstract", "quote": "they proved vivas are useless"}, [_work()],
         "quote_not_found_in_abstract"),
        ({"work": "W1", "basis": "metadata", "quote": abstract_quote}, [_work()], "quote_requires_abstract_basis"),
    ]
    for external, works, reason in cases:
        result = run(question(), question(external=[external]), spec=spec, works=works)
        assert result.grounding.failures[reason] == 1, reason


def test_external_evidence_is_rejected_when_the_task_does_not_allow_it():
    result = run(question(), question(external=[{"work": "W1", "basis": "metadata"}]), works=[_work()])
    assert result.grounding.failures["external_evidence_not_allowed"] == 1


def test_locate_returns_none_for_missing_text():
    assert locate("not present at all", PAGE_24) is None
    assert locate("   ", PAGE_24) is None


def test_the_minimum_items_error_names_the_reasons_items_were_dropped():
    """Content-free reason codes, so a failure can be diagnosed without seeing the model output (CP cloud Phase 1)."""
    from backend.ai.errors import AIGroundingFailedError
    from backend.ai.grounding import ground_output
    from backend.ai.prompts import collect
    from backend.ai.tasks import GuardrailPolicy
    from backend.tests.ai_support import DraftOutput, draft_input, question
    output = DraftOutput.model_validate({"questions": [question(quote="far too short"),
                                                       question(quote="this sentence does not appear anywhere")]})
    with pytest.raises(AIGroundingFailedError) as caught:
        ground_output(output, collect(draft_input()), GuardrailPolicy(min_grounded_items=1))
    detail = caught.value.detail
    assert detail.startswith("only 0 grounded item(s); 1 required; dropped: ")
    assert detail.endswith("quote_not_found_on_page,quote_too_short")
    assert "far too short" not in detail and "does not appear" not in detail
