"""
Thesis-evidence character offsets are computed by ThesisGuard, never requested
from a model (found by the live Gemini 3.5 Flash-Lite diagnostic:
`offsets_do_not_match_quote`).

The provider schema made `start_offset`/`end_offset` REQUIRED (nullable) with no
description, so a model under constrained decoding had to write something and
guessed numbers. The fields are now hidden from every model-facing schema
(SkipJsonSchema) while the model class still accepts and validates them, and
grounding.py (unchanged) still checks provider-supplied offsets exactly.
All offline: no provider, no network, no database.
"""

import json

import httpx
import pytest
from pydantic import BaseModel

from backend.ai import livecheck
from backend.ai.errors import AIGroundingFailedError
from backend.ai.evidence import ThesisEvidence
from backend.ai.grounding import ground_output
from backend.ai.prompts import build_system_prompt, collect
from backend.ai.schema_dialects import to_provider_schema
from backend.ai.selfcheck import DIAGNOSTIC_PAGE, DiagnosticInput, DiagnosticOutput, diagnostic_input, \
    diagnostic_task, mock_completion
from backend.ai.tasks import TASKS, GuardrailPolicy
from backend.tests.ai_support import synthetic_page

OFFSETS = {"start_offset", "end_offset"}
GOOD_QUOTE = "surveyed forty imaginary participants using an invented questionnaire"
GOOD_START = DIAGNOSTIC_PAGE.index(GOOD_QUOTE)
QUESTION = "How were the imaginary participants recruited for this synthetic study?"


def evidence_defs(schema: dict) -> list[dict]:
    """Every object schema that describes a ThesisEvidence (by its title)."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("title") == "ThesisEvidence":
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
    walk(schema)
    return found


def specs_with_thesis_evidence():
    specs = [spec for spec in TASKS.specs() if evidence_defs(spec.output_model.model_json_schema())]
    return [*specs, diagnostic_task()]


# --- 1. No model-facing schema asks for offsets ----------------------------------------------------


def test_the_thesis_evidence_schema_has_no_offsets():
    schema = ThesisEvidence.model_json_schema()
    assert set(schema["properties"]) == {"source", "page_number", "quote"}
    assert set(schema["required"]) == {"source", "page_number", "quote"}


def test_the_tasks_with_thesis_evidence_are_the_expected_ones():
    names = {spec.name for spec in specs_with_thesis_evidence()}
    assert sum(name.startswith("thesis_analysis.") for name in names) == 7
    assert sum(name.startswith("viva_questions.") for name in names) == 7
    assert "provider_selfcheck" in names and "viva.evaluate_answer" not in names


@pytest.mark.parametrize("spec", specs_with_thesis_evidence(), ids=lambda spec: spec.name)
@pytest.mark.parametrize("mode", ["json_schema_strict", "json_schema"])
def test_no_prompt_or_provider_schema_contains_offsets(spec, mode):
    prompt = build_system_prompt(spec)
    assert "start_offset" not in prompt and "end_offset" not in prompt
    defs = evidence_defs(to_provider_schema(spec.output_model, mode))
    assert defs
    for definition in defs:
        assert set(definition["properties"]) == {"source", "page_number", "quote"}
        assert set(definition["required"]) == {"source", "page_number", "quote"}
        assert definition["additionalProperties"] is False


def test_the_groq_strict_request_body_asks_for_no_offsets():
    transport_seen = []

    def handler(request):
        transport_seen.append(request)
        return mock_completion("groq", "m", reply(evidence(GOOD_QUOTE)))
    lines = []
    assert livecheck.run("groq", environ={"GROQ_API_KEY": "k"}, transport=httpx.MockTransport(handler),
                         out=lines.append)
    body = json.loads(transport_seen[0].content)
    assert body["response_format"]["json_schema"]["strict"] is True
    definition = evidence_defs(body["response_format"]["json_schema"]["schema"])[0]
    assert set(definition["required"]) == {"source", "page_number", "quote"}
    assert not OFFSETS & set(definition["properties"])
    assert not OFFSETS & set(json.dumps(body["messages"]).split('"'))


def test_the_versions_were_bumped_for_the_changed_model_facing_schema():
    from backend.modules.thesis_analysis.tasks import TASK_VERSION as ANALYSIS
    from backend.modules.viva.tasks import TASK_VERSION as EVALUATION
    from backend.modules.viva_questions.tasks import TASK_VERSION as QUESTIONS
    # questions: 3 (2026-11-29, labels out of text fields), 4 (2026-11-30, direct questions only),
    #            5 (2026-12-04, phrased as spoken by the examiner)
    assert (ANALYSIS, QUESTIONS, diagnostic_task().version) == (2, 5, 2)
    assert EVALUATION == 1                                                 # no thesis evidence: unchanged


# --- 2. Offsets are still validated when a provider sends them --------------------------------------


def test_offsets_sent_anyway_are_still_accepted_by_the_model_class_and_validated():
    evidence = ThesisEvidence.model_validate({"source": "D1", "page_number": 1, "quote": GOOD_QUOTE,
                                              "start_offset": 3, "end_offset": 9})
    assert (evidence.start_offset, evidence.end_offset) == (3, 9)
    with pytest.raises(ValueError):
        ThesisEvidence.model_validate({"source": "D1", "page_number": 1, "quote": GOOD_QUOTE, "start_offset": -1})


def test_existing_fake_replies_with_null_offsets_still_validate():
    evidence = ThesisEvidence.model_validate({"source": "D1", "page_number": 1, "quote": GOOD_QUOTE,
                                              "start_offset": None, "end_offset": None})
    assert evidence.start_offset is None and evidence.end_offset is None


# --- 3. Grounding (unchanged): offsets computed, quotes checked exactly ---------------------------------


def evidence(quote, **extra):
    return {"source": "D1", "page_number": 1, "quote": quote, **extra}


def reply(*items_evidence, question=QUESTION) -> str:
    return json.dumps({"items": [{"question": question, "note": None, "evidence": list(items_evidence)}]})


def ground(*items_evidence, task_input: BaseModel | None = None, question=QUESTION):
    task_input = task_input or diagnostic_input()
    output = DiagnosticOutput.model_validate_json(reply(*items_evidence, question=question))
    return output, ground_output(output, collect(task_input), GuardrailPolicy())


def reasons(*items_evidence, task_input=None) -> str:
    with pytest.raises(AIGroundingFailedError) as caught:
        ground(*items_evidence, task_input=task_input)
    return caught.value.detail.partition("; dropped: ")[2]


@pytest.mark.parametrize("extra", [{}, {"start_offset": None, "end_offset": None}])
def test_without_offsets_thesisguard_computes_the_true_position(extra):
    output, report = ground(evidence(GOOD_QUOTE, **extra))
    located = report.located[0]
    assert (located.page_number, located.start_offset, located.end_offset) == \
        (1, GOOD_START, GOOD_START + len(GOOD_QUOTE))
    stored = output.items[0].evidence[0]
    assert DIAGNOSTIC_PAGE[stored.start_offset:stored.end_offset] == GOOD_QUOTE


def test_correct_provider_offsets_still_pass():
    _, report = ground(evidence(GOOD_QUOTE, start_offset=GOOD_START, end_offset=GOOD_START + len(GOOD_QUOTE)))
    assert report.quotes_located == 1


@pytest.mark.parametrize("start, end", [
    (GOOD_START + 3, GOOD_START + 3 + len(GOOD_QUOTE)),                    # off by three
    (0, len(GOOD_QUOTE)),                                                  # counted from the quote
    (GOOD_START, None),                                                    # only one of the pair
    (None, GOOD_START + len(GOOD_QUOTE)),
])
def test_wrong_provider_offsets_are_still_rejected(start, end):
    assert "offsets_do_not_match_quote" in reasons(evidence(GOOD_QUOTE, start_offset=start, end_offset=end))


@pytest.mark.parametrize("quote, reason", [
    ("surveyed forty imaginary participants using an invented survey", "quote_not_found_on_page"),   # paraphrase
    ("surveyed 40 imaginary participants using an invented questionnaire", "quote_not_found_on_page"),
    ("forty imaginary participants", "quote_too_short"),                   # 3 words
    ("used a questionnaire", "quote_too_short"),                           # under 20 characters... and absent
    (DIAGNOSTIC_PAGE + " and then the study ended.", "quote_not_found_on_page"),   # longer than the page
])
def test_malformed_quotes_are_still_rejected(quote, reason):
    assert reason in reasons(evidence(quote))


@pytest.mark.parametrize("override", [{"page_number": 2}, {"source": "D2"}])
def test_a_wrong_source_or_page_is_still_rejected(override):
    assert "page_not_supplied" in reasons({**evidence(GOOD_QUOTE), **override})


def test_whitespace_differences_are_still_located_as_before():
    _, report = ground(evidence("surveyed  forty imaginary\nparticipants using an invented questionnaire"))
    assert report.quotes_located == 1


def two_page_input(page_two: str) -> DiagnosticInput:
    return DiagnosticInput(pages=[synthetic_page(1, DIAGNOSTIC_PAGE, document_id=0),
                                  synthetic_page(2, page_two, document_id=0)])


def test_a_quote_from_another_page_than_the_one_cited_is_rejected():
    page_two = "Page two says the imaginary panel met weekly for twelve invented sessions."
    quote_from_two = "the imaginary panel met weekly for twelve invented sessions"
    task_input = two_page_input(page_two)
    assert "quote_not_found_on_page" in reasons(evidence(quote_from_two, page_number=1), task_input=task_input)
    _, report = ground(evidence(quote_from_two, page_number=2), task_input=task_input)
    assert report.located[0].page_number == 2


def test_a_repeated_sentence_resolves_to_its_first_occurrence_deterministically():
    sentence = "The invented panel repeated this exact synthetic sentence twice."
    page = f"{sentence} Some filler words in between. {sentence}"
    task_input = DiagnosticInput(pages=[synthetic_page(1, page, document_id=0)])
    for _ in range(2):
        _, report = ground(evidence(sentence), task_input=task_input)
        assert (report.located[0].start_offset, report.located[0].end_offset) == (0, len(sentence))
