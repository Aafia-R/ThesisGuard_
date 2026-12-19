"""
LITERATURE_TRUST_SOURCES (the default since 2026-11-29): works found in OpenAlex or
Crossref are usable without Crossref DOI lookups; retracted works never are.
Mocked HTTP and the FakeProvider only (the session network guard blocks real connections).
The rest of the suite runs with the strict rule (conftest.py sets it to false).
"""

import pytest

from backend.ai.tasks import PROVIDER_MINUTE_WAIT_SECONDS
from backend.config import settings
from backend.modules.literature.usability import is_usable
from backend.modules.thesis_analysis.tasks import SPECS as ANALYSIS_SPECS
from backend.modules.viva.tasks import SPEC as EVALUATION_SPEC
from backend.modules.viva_questions.tasks import SPECS as QUESTION_SPECS
from backend.tests.test_literature import (  # noqa: F401  (fixtures)
    analysed, approve, openalex_work, run_literature_jobs, sources)
from backend.tests.test_literature_question_chain import ask, prompt_works, stored_references
from backend.tests.test_viva_questions import METHOD_Q, candidate, questions_ai  # noqa: F401  (fixture)
from backend.tests.thesis_fixtures import VIVA

API = "/api/v1/documents"


@pytest.fixture
def trusted(monkeypatch):
    monkeypatch.setattr(settings, "literature_trust_sources", True)


def test_the_default_setting_trusts_the_sources():
    from backend.config import Settings
    assert Settings.model_fields["literature_trust_sources"].default is True


@pytest.mark.parametrize("trust, verification, retracted, usable", [
    (True, "unverified", False, True),
    (True, "crossref_verified", False, True),
    (True, "unverified", True, False),               # retracted: never usable
    (False, "unverified", False, False),             # the strict rule
    (False, "crossref_verified", False, True),
    (False, "crossref_verified", True, False),
])
def test_one_usability_rule(monkeypatch, trust, verification, retracted, usable):
    monkeypatch.setattr(settings, "literature_trust_sources", trust)
    work = type("Work", (), {"verification": verification, "retracted": retracted})()
    assert is_usable(work) is usable


def search(client, headers, document_id):
    response = approve(client, headers, document_id, sources=["openalex"])
    assert response.status_code == 202, response.text
    run_literature_jobs()
    return client.get(f"{API}/{document_id}/literature", headers=headers).json()["works"]


def test_trusted_search_makes_no_crossref_request_and_keeps_retracted_works_unusable(
        client, sources, analysed, trusted):                                       # noqa: F811
    headers, document_id = analysed
    sources.openalex = [openalex_work("W1", "Rehearsal and viva confidence", "10.1000/abc"),
                        openalex_work("W2", "Rehearsal intensity revisited", "10.1000/ret", retracted=True),
                        openalex_work("W3", "Rehearsal notes without a DOI")]
    works = {w["title"]: w for w in search(client, headers, document_id)}
    assert [r.url.host for r in sources.requests] == ["api.openalex.org"]        # one search, nothing else
    assert works["Rehearsal and viva confidence"]["usable_as_evidence"]
    assert works["Rehearsal and viva confidence"]["verification"] == "unverified"  # stored honestly
    assert works["Rehearsal notes without a DOI"]["usable_as_evidence"]
    assert not works["Rehearsal intensity revisited"]["usable_as_evidence"]


def test_trusted_works_reach_the_questions_and_a_citation_stays_valid(
        client, sources, questions_ai, trusted):                                   # noqa: F811
    headers, document_id, fake, service = questions_ai
    sources.openalex = [openalex_work("W1", "Mock viva rehearsal and candidate confidence", "10.1000/good")]
    search(client, headers, document_id)
    result = ask(client, headers, document_id, service, fake,
                 candidate(METHOD_Q, [VIVA.facts["design"]], document_id, works=("W1",)))
    assert prompt_works(fake) == {"W1": ("10.1000/good", "Mock viva rehearsal and candidate confidence")}
    question = result["questions"][0]
    assert question["valid"] and question["external_references"][0]["doi"] == "10.1000/good"
    assert result["question_set"]["coverage"]["methodology"]["literature_status"] == "cited"
    [(row, work)] = stored_references(document_id)
    assert work.verification == "unverified" and row.work_document_id == document_id


def test_the_strict_rule_still_invalidates_an_unverified_citation(client, sources, questions_ai, monkeypatch):  # noqa: F811
    headers, document_id, fake, service = questions_ai
    monkeypatch.setattr(settings, "literature_trust_sources", True)
    sources.openalex = [openalex_work("W1", "Mock viva rehearsal and candidate confidence", "10.1000/good")]
    search(client, headers, document_id)
    ask(client, headers, document_id, service, fake, candidate(METHOD_Q, [VIVA.facts["design"]], document_id,
                                                               works=("W1",)))
    monkeypatch.setattr(settings, "literature_trust_sources", False)              # an admin switches it off
    view = client.get(f"{API}/{document_id}/questions", headers=headers, params={"include_candidates": "true"}).json()
    assert view["questions"][0]["invalid_reasons"] == ["cited_work_unverified"]


def test_background_ai_tasks_wait_for_the_providers_minute_window():
    specs = [*ANALYSIS_SPECS.values(), *QUESTION_SPECS.values(), EVALUATION_SPEC]
    assert {spec.max_retry_wait_seconds for spec in specs} == {PROVIDER_MINUTE_WAIT_SECONDS} == {65.0}
