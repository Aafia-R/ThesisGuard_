"""
The literature -> question chain, offline (FakeProvider; mocked OpenAlex and
Crossref; the session network guard blocks real connections):

  search -> Crossref verification -> retraction checks -> stored works ->
  ranking -> the works in the model prompt (labels W1..Wn) -> grounding ->
  stored references -> the question view.

What these tests pin down beyond test_viva_questions.py:
  T1  a cited label resolves to EXACTLY the work shown under that label (DOI, title);
  T2  retracted and unverified works never reach the prompt (checked in the request);
  T3  abstract-based references: exact quotes are kept with their hash, paraphrases dropped;
  T4  each zero-literature cause is reported distinctly in coverage;
  T6  a question of one document never receives another document's works.
"""

import re
from types import SimpleNamespace

from sqlalchemy import select

from backend.database.connection import SessionLocal
from backend.main import app
from backend.modules.evidence.spans import quote_sha256
from backend.modules.literature.models import LiteratureWork
from backend.modules.thesis_analysis.service import get_analysis_service
from backend.modules.viva_questions.models import QuestionReference
from backend.tests.test_literature import (  # noqa: F401  (fixtures)
    analysed, approve, crossref_work, openalex_work, run_literature_jobs, sources)
from backend.tests.test_thesis_analysis import build_service, item, make_student, processed, reply, request, run_jobs
from backend.tests.test_viva_questions import (  # noqa: F401  (fixture)
    METHOD_Q, METHOD_Q2, candidate, candidates, questions_ai, run, view)
from backend.tests.thesis_fixtures import VIVA
from backend.ai.providers.fake import FakeProvider

API = "/api/v1/documents"
WORK_BLOCK = re.compile(r"^\[work: (W\d+) \|[^\n]*\]\ntitle: ([^\n]*)\ndoi: ([^\n]*)$", re.M)

# Every title shares "rehearsal" with the analysis statements, so relevance ranking would keep any
# of them: whatever is excluded from the prompt is excluded by verification or retraction.
GOOD_A = ("10.1000/good-a", "Mock viva rehearsal and candidate confidence")
GOOD_B = ("10.1000/good-b", "Viva rehearsal feedback from examiners")
RETRACTED_NOTICE = ("10.1000/retracted-notice", "Rehearsal confidence revisited")      # Crossref notice
RETRACTED_FLAG = ("10.1000/retracted-flag", "Rehearsal intensity and viva outcomes")   # OpenAlex is_retracted
RETRACTED_TITLE = ("10.1000/retracted-title", "Retracted: Rehearsal before oral exams")
MISMATCH = ("10.1000/mismatch", "Rehearsal schedules for doctoral vivas")               # Crossref title differs
NO_DOI_TITLE = "Rehearsal notes from an unindexed workshop"                             # no DOI: unverifiable


def literature(sources, works, verified=(), retracted_notices=()):                  # noqa: F811
    """OpenAlex returns `works`; Crossref verifies the DOIs in `verified` (doi, title)."""
    sources.openalex = works
    sources.crossref = []
    sources.lookups = {doi: crossref_work(doi, title) for doi, title in verified}
    sources.retracted_dois = set(retracted_notices)


def search(client, headers, document_id):
    response = approve(client, headers, document_id, sources=["openalex"])
    assert response.status_code == 202, response.text
    run_literature_jobs()


def ask(client, headers, document_id, service, fake, *items, use_literature=True):
    fake.queue(candidates(*items))
    response = client.post(f"{API}/{document_id}/questions", headers=headers,
                           json={"aspects": ["methodology"], "use_literature": use_literature})
    assert response.status_code == 202, response.text
    run(service)
    return view(client, headers, document_id, include_candidates="true")


def prompt_works(fake) -> dict[str, tuple[str, str]]:
    """label -> (doi, title) exactly as the model received them."""
    return {label: (doi, title) for label, title, doi in WORK_BLOCK.findall(fake.requests[-1].messages[-1].content)}


def stored_references(document_id):
    with SessionLocal() as db:
        return [(ref, db.get(LiteratureWork, ref.work_id)) for ref in db.scalars(
            select(QuestionReference).where(QuestionReference.document_id == document_id))]


def mixed_literature(sources):                                                        # noqa: F811
    literature(sources, [
        openalex_work("W1", GOOD_A[1], GOOD_A[0]),
        openalex_work("W2", GOOD_B[1], GOOD_B[0]),
        openalex_work("W3", RETRACTED_NOTICE[1], RETRACTED_NOTICE[0]),
        openalex_work("W4", RETRACTED_FLAG[1], RETRACTED_FLAG[0], retracted=True),
        openalex_work("W5", RETRACTED_TITLE[1], RETRACTED_TITLE[0]),
        openalex_work("W6", MISMATCH[1], MISMATCH[0]),
        openalex_work("W7", NO_DOI_TITLE),
    ], verified=[GOOD_A, GOOD_B, RETRACTED_NOTICE, RETRACTED_FLAG, RETRACTED_TITLE,
                 (MISMATCH[0], "Soil chemistry of alpine meadows")],
        retracted_notices=[RETRACTED_NOTICE[0]])


# --- T1 + T2 ---------------------------------------------------------------------------------------------


def test_t1_t2_only_verified_non_retracted_works_reach_the_prompt_and_labels_map_exactly(
        client, sources, questions_ai):                                               # noqa: F811
    headers, document_id, fake, service = questions_ai
    mixed_literature(sources)
    search(client, headers, document_id)

    # The excluded works were found and stored: the exclusion below is not just an empty search.
    stored = {w["doi"] or w["title"]: w for w in client.get(f"{API}/{document_id}/literature",
                                                            headers=headers).json()["works"]}
    assert len(stored) == 7
    for doi in (RETRACTED_NOTICE[0], RETRACTED_FLAG[0], RETRACTED_TITLE[0]):
        assert stored[doi]["retracted"] and not stored[doi]["usable_as_evidence"]
    assert stored[MISMATCH[0]]["verification"] == "unverified"
    assert stored[NO_DOI_TITLE]["verification"] == "unverified"

    result = ask(client, headers, document_id, service, fake,
                 candidate(METHOD_Q, [VIVA.facts["design"]], document_id, works=("W2",)))

    # T2: exactly the two usable works were in the request; nothing else, by DOI or by title.
    sent = fake.requests[-1].messages[-1].content
    labels = prompt_works(fake)
    assert sorted(labels) == ["W1", "W2"] and {doi for doi, _ in labels.values()} == {GOOD_A[0], GOOD_B[0]}
    for doi, title in (RETRACTED_NOTICE, RETRACTED_FLAG, RETRACTED_TITLE, MISMATCH, (None, NO_DOI_TITLE)):
        assert title not in sent and (doi is None or doi not in sent)

    # T1: the citation of W2 is stored and shown as exactly the work the model saw as W2.
    w2_doi, w2_title = labels["W2"]
    question = next(q for q in result["questions"] if q["text"] == METHOD_Q)
    assert question["valid"] and len(question["external_references"]) == 1
    reference = question["external_references"][0]
    assert (reference["doi"], reference["title"]) == (w2_doi, w2_title) != labels["W1"]
    assert reference["verification"] == "crossref_verified" and reference["retracted"] is False
    [(row, work)] = stored_references(document_id)
    assert (work.doi, work.title, work.document_id, row.work_document_id) == (w2_doi, w2_title, document_id,
                                                                              document_id)
    assert row.work_metadata_sha256 == work.metadata_sha256 and row.basis == "metadata"
    coverage = result["question_set"]["coverage"]["methodology"]
    assert (coverage["works_usable"], coverage["works_supplied"], coverage["literature_status"]) == (2, 2, "cited")


# --- T3 --------------------------------------------------------------------------------------------------


ABSTRACT = "Structured mock viva rehearsal reduced anxiety among doctoral candidates in two universities."
EXACT = "reduced anxiety among doctoral candidates"
PARAPHRASE = "lowered stress for doctoral students"


def test_t3_abstract_quotes_are_grounded_in_the_supplied_abstract_and_their_hash_is_stored(
        client, sources, questions_ai):                                               # noqa: F811
    headers, document_id, fake, service = questions_ai
    literature(sources, [openalex_work("W1", GOOD_A[1], GOOD_A[0], abstract=ABSTRACT)], verified=[GOOD_A])
    search(client, headers, document_id)
    result = ask(client, headers, document_id, service, fake,
                 candidate(METHOD_Q, [VIVA.facts["design"]], document_id, abstract_quote=("W1", EXACT)),
                 candidate(METHOD_Q2, [VIVA.facts["design"]], document_id, abstract_quote=("W1", PARAPHRASE)))

    sent = fake.requests[-1].messages[-1].content
    assert f"abstract: {ABSTRACT}" in sent                       # rebuilt from OpenAlex's inverted index
    assert [q["text"] for q in result["questions"]] == [METHOD_Q]
    coverage = result["question_set"]["coverage"]["methodology"]
    assert coverage["grounding_failures"] == {"quote_not_found_in_abstract": 1}
    assert coverage["dropped_by_grounding"] == 1 and coverage["literature_status"] == "cited"
    [(row, work)] = stored_references(document_id)
    assert row.basis == "abstract" and row.abstract_quote_sha256 == quote_sha256(EXACT)
    assert work.doi == GOOD_A[0] and work.abstract == ABSTRACT
    assert result["questions"][0]["external_references"][0]["basis"] == "abstract"


# --- T4 --------------------------------------------------------------------------------------------------


def status_after(client, headers, document_id, service, fake, *, cite=(), use_literature=True):
    result = ask(client, headers, document_id, service, fake,
                 candidate(METHOD_Q, [VIVA.facts["design"]], document_id, works=cite), use_literature=use_literature)
    return result["question_set"]["coverage"]["methodology"]


def test_t4_each_zero_literature_cause_is_reported_distinctly(client, sources, questions_ai, monkeypatch):  # noqa: F811
    headers, document_id, fake, service = questions_ai

    coverage = status_after(client, headers, document_id, service, fake, use_literature=False)
    assert coverage["literature_status"] == "not_requested" and coverage["works_supplied"] == 0

    literature(sources, [openalex_work("W1", MISMATCH[1], MISMATCH[0])],                   # found, not verified
               verified=[(MISMATCH[0], "Soil chemistry of alpine meadows")])
    search(client, headers, document_id)
    coverage = status_after(client, headers, document_id, service, fake)
    assert (coverage["works_usable"], coverage["literature_status"]) == (0, "no_usable_works")

    irrelevant = ("10.1000/alpine", "Alpine grassland nitrogen cycling")                   # verified, off-topic
    literature(sources, [openalex_work("W1", irrelevant[1], irrelevant[0], abstract="Nitrogen in alpine soils")],
               verified=[irrelevant])
    from backend.modules.literature import runner as literature_runner
    monkeypatch.setattr(literature_runner, "TOPIC_FILTER", True)
    search(client, headers, document_id)                       # the search-time topic filter drops it
    coverage = status_after(client, headers, document_id, service, fake)
    assert (coverage["works_usable"], coverage["literature_status"]) == (0, "no_usable_works")

    # With the search-time filter off, the question-time ranking still rejects it on its own.
    monkeypatch.setattr(literature_runner, "TOPIC_FILTER", False)
    search(client, headers, document_id)
    coverage = status_after(client, headers, document_id, service, fake)
    assert (coverage["works_usable"], coverage["works_ranked"], coverage["literature_status"]) == \
        (1, 0, "no_relevant_works")

    literature(sources, [openalex_work("W1", GOOD_A[1], GOOD_A[0])], verified=[GOOD_A])     # relevant + verified
    search(client, headers, document_id)
    coverage = status_after(client, headers, document_id, service, fake)                    # model cites nothing
    assert (coverage["works_ranked"], coverage["works_supplied"], coverage["with_literature"],
            coverage["literature_status"]) == (1, 1, 0, "supplied_not_cited")
    assert "[work: W1 |" in fake.requests[-1].messages[-1].content

    real_fits = service.fits_context                                    # a prompt that only fits without works
    monkeypatch.setattr(service, "fits_context", lambda task, task_input: real_fits(task, task_input)
                        if not task_input.works else SimpleNamespace(fits=False, estimated_tokens=0, limit_tokens=0))
    coverage = status_after(client, headers, document_id, service, fake)
    assert (coverage["works_ranked"], coverage["works_trimmed"], coverage["works_supplied"],
            coverage["literature_status"]) == (1, 1, 0, "all_trimmed")
    assert "[work:" not in fake.requests[-1].messages[-1].content


# --- T6 --------------------------------------------------------------------------------------------------


def second_analysed_document(client, service_to_restore):
    """Another student's processed and analysed copy of the thesis (same steps as the `analysed` fixture)."""
    headers = make_student(client)
    document_id = processed(client, headers)
    fake = FakeProvider()
    analysis_service = build_service(fake)
    app.dependency_overrides[get_analysis_service] = lambda: analysis_service
    fake.queue(reply(item("research_design", "The study uses a quasi-experimental rehearsal design.",
                          quotes=[VIVA.facts["design"]], document_id=document_id)))
    request(client, headers, document_id, ["methodology"])
    run_jobs(analysis_service)
    app.dependency_overrides[get_analysis_service] = lambda: service_to_restore
    return headers, document_id


def test_t6_a_question_never_receives_another_documents_works(client, sources, questions_ai):   # noqa: F811
    headers, document_id, fake, service = questions_ai
    literature(sources, [openalex_work("W1", GOOD_A[1], GOOD_A[0])], verified=[GOOD_A])
    search(client, headers, document_id)
    other_headers, other_id = second_analysed_document(client, service)
    literature(sources, [openalex_work("W1", GOOD_B[1], GOOD_B[0])], verified=[GOOD_B])   # only the other's
    search(client, other_headers, other_id)

    ask(client, headers, document_id, service, fake,
        candidate(METHOD_Q, [VIVA.facts["design"]], document_id, works=("W1",)))
    sent = fake.requests[-1].messages[-1].content
    assert prompt_works(fake) == {"W1": GOOD_A}
    assert GOOD_B[0] not in sent and GOOD_B[1] not in sent
    [(row, work)] = stored_references(document_id)
    assert work.document_id == row.work_document_id == document_id and work.doi == GOOD_A[0]


# --- Internal source labels never reach the student-facing text ------------------------------------------


import pytest  # noqa: E402

from backend.modules.viva_questions import rules  # noqa: E402

LABELS = {"D1", "W1", "W2"}


@pytest.mark.parametrize("text, expected, removed", [
    # the live run's question (with its narrow no-break space in "p. 6")
    ("The study's pre-test and post-test measurements were taken without a control condition (D1, p. 6). "
     "How might testing effects influence the outcomes?",
     "The study's pre-test and post-test measurements were taken without a control condition. "
     "How might testing effects influence the outcomes?", 1),
    ("Why was rehearsal chosen [W2]?", "Why was rehearsal chosen?", 1),
    ("Compare the design (see D1, pages 4-5; W1) with the cited trial.", "Compare the design with the cited trial.", 1),
    ("How does (D1, p. 3) differ from (W2)?", "How does differ from?", 2),
    ("Why measure the (D1 receptor) response?", "Why measure the (D1 receptor) response?", 0),   # not a label group
    ("Why was vitamin D3 dosed daily?", "Why was vitamin D3 dosed daily?", 0),
    ("Why cite (W9) here?", "Why cite (W9) here?", 0),                       # W9 was not a label in this call
])
def test_label_only_brackets_are_removed_and_nothing_else(text, expected, removed):
    assert rules.remove_internal_labels(text, LABELS) == (expected, removed)
    assert rules.remove_internal_labels(text, set()) == (text, 0)


def test_labels_are_removed_from_every_student_facing_field_and_counted(client, sources, questions_ai):  # noqa: F811
    headers, document_id, fake, service = questions_ai
    literature(sources, [openalex_work("W1", GOOD_A[1], GOOD_A[0])], verified=[GOOD_A])
    search(client, headers, document_id)
    labelled = candidate(METHOD_Q.replace("?", " (D1, p. 2)?"), [VIVA.facts["design"]], document_id, works=("W1",))
    labelled["follow_ups"] = ["What would a control group have changed [W1]?"]
    labelled["literature_link"] = "The supplied trial (W1) used a control group."
    result = ask(client, headers, document_id, service, fake, labelled)

    assert "never write them in the question text" in fake.requests[-1].messages[-1].content    # the prompt rule
    question = next(q for q in result["questions"])
    assert question["text"] == METHOD_Q and question["valid"]
    assert question["follow_ups"] == ["What would a control group have changed?"]
    assert question["literature_link"] == "The supplied trial used a control group."
    assert question["external_references"][0]["doi"] == GOOD_A[0]          # the evidence itself is untouched
    assert result["question_set"]["coverage"]["methodology"]["internal_labels_removed"] == 3
