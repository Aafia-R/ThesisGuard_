"""
The targeted literature -> question live test (backend/evaluation/literature_questions_live.py),
run OFFLINE: fake providers for analysis AND questions, mocked OpenAlex/Crossref, the
test suite's own database. Nothing reaches a network or the real database.
"""

import json

import httpx
import pytest

from backend.ai.providers.fake import FakeProvider
from backend.evaluation import literature_questions_live as live
from backend.main import app
from backend.modules.ai_governance.routes import get_policy
from backend.modules.literature.http import LiteratureSourceError
from backend.modules.thesis_analysis.service import get_analysis_service
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import load_catalog
from backend.tests.test_literature import crossref_work, openalex_work, sources  # noqa: F401  (fixture)
from backend.tests.test_literature_question_chain import GOOD_A, RETRACTED_FLAG, literature
from backend.tests.test_thesis_analysis import build_service, cancel_active_jobs
from backend.tests.test_viva_questions import METHOD_Q, candidate, candidates
from backend.tests.thesis_fixtures import VIVA

RELEVANT_ABSTRACT = "A pre-test and post-test design with rehearsal sessions and convenience sampling"


@pytest.fixture
def harness(client, sources):                                                     # noqa: F811
    cancel_active_jobs()
    analysis_fake, question_fake = FakeProvider(), FakeProvider()
    question_service = live.RecordingService(build_service(question_fake, profile="fyp_demo"))
    analysis_service = live.fake_analysis_service(question_service, analysis_fake)   # exactly as main() builds it
    # The live command's process runs with DATA_POLICY_PROFILE=fyp_demo; here the consent API gets it explicitly.
    app.dependency_overrides[get_policy] = lambda: PolicyEngine(catalog=load_catalog(), profile="fyp_demo")

    def install(service):
        app.dependency_overrides[get_analysis_service] = lambda: service

    yield client, sources, analysis_service, question_service, analysis_fake, question_fake, install
    app.dependency_overrides.pop(get_analysis_service, None)
    app.dependency_overrides.pop(get_policy, None)
    cancel_active_jobs()


def run(harness, **kwargs):
    client, _, analysis_service, question_service, analysis_fake, _, install = harness
    lines = []
    report = live.run_chain(client, analysis_service, question_service, analysis_fake, install=install,
                            log=lines.append, **kwargs)
    return report, lines


def test_the_chain_passes_with_a_cited_verified_work_and_reports_the_citation_separately(harness):
    client, sources, *_, question_fake, _ = harness
    literature(sources, [openalex_work("W1", GOOD_A[1], GOOD_A[0], abstract=RELEVANT_ABSTRACT),
                         openalex_work("W2", RETRACTED_FLAG[1], RETRACTED_FLAG[0], retracted=True),
                         openalex_work("W3", "Rehearsal notes without a DOI")],
               verified=[GOOD_A, RETRACTED_FLAG])
    # page_of() in candidate() needs the document id; the live run creates document ids itself, so the
    # thesis quote is written with the fixture's page number directly.
    page = next(n for n, p in enumerate(live.e2e_thesis().pages, start=1) if any(b[1] == VIVA.facts["design"]
                                                                                  for b in p))
    cited = candidate(METHOD_Q, [], 0, works=("W1",)) | {
        "thesis_evidence": [{"source": "D1", "page_number": page, "quote": VIVA.facts["design"]}]}
    question_fake.queue(candidates(cited))

    report, lines = run(harness)

    assert report["verdict"] == {"result": "PASS", "reasons": [], "model_cited": True, "literature_status": "cited"}
    # A work OpenAlex already marks as retracted is not looked up at Crossref, so it stays unverified.
    assert report["literature"]["chain"] == {"found": 3, "crossref_verified": 1, "retracted": 1, "usable": 1}
    supplied = report["questions"]["supplied_works"]
    assert [w["doi"] for w in supplied] == [GOOD_A[0]]
    assert all(w["found_in_document"] and w["verification"] == "crossref_verified" and not w["retracted"]
               for w in supplied)
    [reference] = report["questions"]["chain"]["cited"]
    assert reference["doi"] == GOOD_A[0] and reference["belongs_to_document"] and reference["question_valid"]
    assert len(question_fake.requests) == 1                                     # one question call
    assert len(report["provider_requests"]) == 1         # the fake analysis is not recorded or counted as a request
    assert [r.url.host for r in sources.requests].count("api.openalex.org") == 1  # one search request
    assert report["cleanup"]["rows_left_for_document"] == {"document_pages": 0, "analysis_items": 0,
                                                           "literature_works": 0, "question_sets": 0}
    assert not any("Bearer" in line or "password" in line.lower() for line in lines)


def test_supplied_but_not_cited_still_passes_and_says_so(harness):
    client, sources, *_, question_fake, _ = harness
    literature(sources, [openalex_work("W1", GOOD_A[1], GOOD_A[0], abstract=RELEVANT_ABSTRACT)], verified=[GOOD_A])
    page = next(n for n, p in enumerate(live.e2e_thesis().pages, start=1) if any(b[1] == VIVA.facts["design"]
                                                                                  for b in p))
    question_fake.queue(candidates(candidate(METHOD_Q, [], 0) | {
        "thesis_evidence": [{"source": "D1", "page_number": page, "quote": VIVA.facts["design"]}]}))
    report, _ = run(harness)
    assert report["verdict"] == {"result": "PASS", "reasons": [], "model_cited": False,
                                 "literature_status": "supplied_not_cited"}


def test_without_a_usable_work_no_question_request_is_made(harness):
    client, sources, *_, question_fake, _ = harness
    literature(sources, [openalex_work("W1", "Rehearsal notes without a DOI")])
    report, lines = run(harness)
    assert report["verdict"]["result"] == "INCONCLUSIVE" and report["verdict"]["reasons"] == ["no_usable_works"]
    assert question_fake.requests == [] and "questions" not in report
    assert any("[skip] questions" in line for line in lines)


@pytest.mark.parametrize("supplied, cited, reason", [
    ([{"work_id": 1, "found_in_document": False, "verification": None, "retracted": None}], [],
     "supplied_work_not_in_document"),
    ([{"work_id": 1, "found_in_document": True, "verification": "unverified", "retracted": False}], [],
     "supplied_work_unverified"),
    ([{"work_id": 1, "found_in_document": True, "verification": "crossref_verified", "retracted": True}], [],
     "supplied_work_retracted"),
    ([{"work_id": 1, "found_in_document": True, "verification": "crossref_verified", "retracted": False}],
     [{"belongs_to_document": False, "verification": "crossref_verified", "retracted": False,
       "question_valid": True}], "cited_work_not_this_documents"),
    ([{"work_id": 1, "found_in_document": True, "verification": "crossref_verified", "retracted": False}],
     [{"belongs_to_document": True, "verification": "crossref_verified", "retracted": False,
       "question_valid": False}], "citing_question_invalid"),
])
def test_any_broken_link_in_the_chain_is_a_fail(supplied, cited, reason):
    result, reasons = live.verdict({"usable": 1}, {"cited": cited, "literature_status": "cited"}, supplied,
                                   "succeeded")
    assert result == "FAIL" and reason in reasons


def test_the_host_cap_refuses_before_sending():
    sent = []
    transport = live.HostCapTransport(httpx.MockTransport(lambda r: (sent.append(r.url.host),
                                                                     httpx.Response(200, json={}))[1]),
                                      live.HOST_CAPS)
    client = httpx.Client(transport=transport)
    client.get("https://api.openalex.org/works")
    with pytest.raises(LiteratureSourceError, match="request_cap_reached"):
        client.get("https://api.openalex.org/works")                          # a second OpenAlex request
    for _ in range(20):
        client.get("https://api.crossref.org/works/10.1000/x")
    with pytest.raises(LiteratureSourceError, match="request_cap_reached"):
        client.get("https://api.crossref.org/works/10.1000/x")
    with pytest.raises(LiteratureSourceError, match="unexpected_host"):
        client.get("https://generativelanguage.googleapis.com/v1beta/models")  # e.g. Gemini: never
    assert sent.count("api.openalex.org") == 1 and sent.count("api.crossref.org") == 20 and len(sent) == 21
    assert transport.refused == 3


def test_caps_and_isolation_settings():
    assert live.HOST_CAPS == {"api.openalex.org": 1, "api.crossref.org": 20}
    assert live.LITERATURE_REQUEST_CAP == 21 and live.AI_REQUEST_CAP == 3 and live.MODEL == "groq-free/gpt-oss-120b"


def test_the_scratch_folder_is_new_and_separate(tmp_path):
    folder, database, uploads = live.scratch_paths(tmp_path, "20261126T000000Z", prefix="litq")
    assert folder.name == "litq_20261126T000000Z" and database.parent == folder and uploads.parent == folder
    env = live.scratch_settings(database, uploads)
    assert env["DATABASE_URL"] == f"sqlite:///{database.as_posix()}" and "thesisguard.db" not in env["DATABASE_URL"]
    assert (env["AI_USER_DAILY_REQUEST_LIMIT"], env["AI_GLOBAL_DAILY_REQUEST_LIMIT"]) == ("3", "3")
    assert env["LITERATURE_MAX_REQUESTS_PER_SEARCH"] == "21"
    assert (env["AI_ENABLED"], env["DATA_POLICY_PROFILE"], env["AI_DEFAULT_MODEL"]) == \
        ("true", "fyp_demo", "groq-free/gpt-oss-120b")


def test_it_refuses_without_confirm_live_or_with_settings_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "SCRATCH_ROOT", tmp_path)
    lines = []
    assert live.main([], out=lines.append) == 2 and "Nothing was created" in lines[-1]
    assert live.main(["--confirm-live"], out=lines.append) == 2 and "already loaded" in lines[-1]
    assert list(tmp_path.iterdir()) == []


def test_a_rate_limited_verification_is_inconclusive_with_its_reason_and_no_question_request(harness):
    from backend.tests.test_literature import crossref_answers
    client, sources, *_, question_fake, _ = harness
    literature(sources, [openalex_work("W1", GOOD_A[1], GOOD_A[0], abstract=RELEVANT_ABSTRACT)], verified=[GOOD_A])
    crossref_answers(sources, lambda request, n: httpx.Response(429))     # Crossref refuses at once
    report, _ = run(harness)
    assert report["literature"]["search"]["status"] == "succeeded"
    assert report["literature"]["chain"]["found"] == 1 and report["literature"]["chain"]["usable"] == 0
    assert report["verdict"]["result"] == "INCONCLUSIVE"
    assert report["verdict"]["reasons"] == ["verification_incomplete"] and question_fake.requests == []


def test_the_report_explains_dropped_candidates_and_abstract_quotes(harness):
    client, sources, *_, question_fake, _ = harness
    abstract = "Structured mock viva rehearsal reduced anxiety among doctoral candidates in two universities."
    literature(sources, [openalex_work("W1", GOOD_A[1], GOOD_A[0], abstract=abstract + " " + RELEVANT_ABSTRACT)],
               verified=[GOOD_A])
    page = next(n for n, p in enumerate(live.e2e_thesis().pages, start=1) if any(b[1] == VIVA.facts["design"]
                                                                                  for b in p))
    evidence = {"thesis_evidence": [{"source": "D1", "page_number": page, "quote": VIVA.facts["design"]}]}
    exact = candidate(METHOD_Q, [], 0, abstract_quote=("W1", "reduced anxiety among doctoral candidates")) | evidence
    paraphrase = candidate("How might maturation between the two measurements threaten your conclusion?", [], 0,
                           abstract_quote=("W1", "lowered stress for doctoral students")) | evidence
    definitional = candidate("What is a quasi-experimental design?", [], 0) | evidence
    question_fake.queue(candidates(exact, paraphrase, definitional))

    report, lines = run(harness)

    aspect = report["questions"]["chain"]["per_aspect"]["methodology"]
    assert (aspect["candidates_returned"], aspect["dropped_by_grounding"], aspect["candidates_kept"]) == (3, 1, 1)
    assert aspect["grounding_failures"] == {"quote_not_found_in_abstract": 1}
    assert aspect["dropped_by_rules"] == {"definitional": 1} and aspect["internal_labels_removed"] == 0
    [reference] = report["questions"]["references_stored"]
    supplied_id = report["questions"]["supplied_works"][0]["work_id"]
    assert {k: v for k, v in reference.items() if k != "candidate_id"} == {
        "work_id": supplied_id, "same_document": True, "basis": "abstract", "abstract_quote_located": True}
    stored = json.dumps(report)
    assert "reduced anxiety among doctoral candidates" not in stored      # the quote itself is never reported
    assert report["questions"]["questions"][0]["thesis_evidence"][0]["quote"] == VIVA.facts["design"]
    step = next(s for s in report["steps"] if s["step"] == "questions (real provider)")
    assert step["dropped_by_grounding"] == 1 and step["abstract_quotes_located"] == 1
