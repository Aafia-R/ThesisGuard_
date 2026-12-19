"""
Phase 2: the synthetic end-to-end runner (backend/evaluation/e2e_synthetic.py),
run OFFLINE: the FakeProvider answers every model call, the literature sources
are mocked (httpx.MockTransport), and the database is the test suite's
temporary one. Nothing reaches a network or the real database.
"""

import json
from pathlib import Path

import pytest

from backend.ai import context_budget
from backend.ai.providers.fake import FakeProvider
from backend.evaluation import e2e_synthetic
from backend.main import app
from backend.modules.ai_governance.routes import get_policy
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import load_catalog
from backend.modules.thesis_analysis.service import get_analysis_service
from backend.tests.test_literature import openalex_work, sources  # noqa: F401  (fixture: mocked OpenAlex/Crossref)
from backend.tests.test_thesis_analysis import build_service, cancel_active_jobs, item, reply
from backend.tests.test_viva import evaluation
from backend.tests.test_viva_questions import METHOD_Q, METHOD_Q2
from backend.tests.thesis_fixtures import VIVA

GROQ_FREE_TPM = 8000          # Groq free plan, openai/gpt-oss-120b (console.groq.com/docs/rate-limits)


def page_in_fixture(quote: str) -> int:
    for number, page in enumerate(e2e_synthetic.e2e_thesis().pages, start=1):
        if any(block[1] == quote for block in page):
            return number
    raise AssertionError("quote not in the fixture")


def grounded_item(kind, statement, fact):
    return {**item(kind, statement, quotes=()), "evidence": [
        {"source": "D1", "page_number": page_in_fixture(VIVA.facts[fact]), "quote": VIVA.facts[fact]}]}


def question(text, fact, difficulty="probe", works=()):
    return {"text": text, "category": "methodology", "difficulty": difficulty, "examiner": "research_methodologist",
            "thesis_evidence": [{"source": "D1", "page_number": page_in_fixture(VIVA.facts[fact]),
                                 "quote": VIVA.facts[fact]}],
            "external_evidence": [{"work": label, "basis": "metadata"} for label in works],
            "examiner_reasoning": "The design leaves threats to validity open.",
            "literature_link": "Compare with the supplied work's design." if works else None, "expected_answer_points": ["Names the threat", "Justifies the choice"],
            "rubric": {"strong": "Names threats and mitigations.", "adequate": "Names a threat.",
                       "weak": "Restates the design."},
            "follow_ups": ["What would a control group have changed?"]}


@pytest.fixture
def offline(client, sources):                                     # noqa: F811
    cancel_active_jobs()
    fake = FakeProvider()
    service = build_service(fake, profile="fyp_demo")
    app.dependency_overrides[get_analysis_service] = lambda: service
    # The live run sets DATA_POLICY_PROFILE=fyp_demo for its scratch process, which the consent API reads.
    # This test process keeps the default profile, so the consent API gets the same fyp_demo policy here.
    app.dependency_overrides[get_policy] = lambda: PolicyEngine(catalog=load_catalog(), profile="fyp_demo")
    fake.queue(reply(grounded_item("research_design", "The study uses a pre-test and post-test design.", "design"),
                     grounded_item("data_or_sample", "Forty candidates were recruited by convenience sampling.",
                                   "sampling")))
    fake.queue(reply(grounded_item("finding", "Mean confidence rose after the rehearsal sessions.", "result")))
    # The run searches OpenAlex only, so a work is verified through a Crossref DOI lookup: of the mocked
    # works only 10.1000/def has one. Its abstract shares words with the methodology aspect, so it is
    # ranked relevant and supplied as W1, and the first question cites it (an actual citation).
    sources.openalex[1] = openalex_work("W2", "Oral examination anxiety", "10.1000/def",
                                        abstract="A pre-test and post-test design with rehearsal sessions")
    fake.queue(json.dumps({"candidates": [question(METHOD_Q, "design", "challenge", works=("W1",)),
                                          question(METHOD_Q2, "sampling")]}))
    fake.queue(evaluation("strong", points=(0, 1)))
    fake.queue(evaluation("partial", points=(0,), limitation=True))
    yield client, fake, service, sources
    app.dependency_overrides.pop(get_analysis_service, None)
    app.dependency_overrides.pop(get_policy, None)
    cancel_active_jobs()


def test_the_whole_workflow_runs_offline_and_reports_every_step(offline):
    client, fake, service, literature = offline
    sleeps, lines = [], []
    report = e2e_synthetic.run_workflow(client, service, destination="groq_free", pause=65,
                                        sleep=sleeps.append, log=lines.append)

    steps = [s["step"] for s in report["steps"]]
    assert steps == ["synthetic account created", "consents granted and policy pre-flight allowed",
                     "fictional thesis uploaded and processed", "analysis", "literature", "questions", "viva",
                     "usage records", "cleanup through the API"]
    by_step = {s["step"]: s for s in report["steps"]}
    assert by_step["consents granted and policy pre-flight allowed"]["profile"] == "fyp_demo"
    assert by_step["analysis"]["aspects_with_items"] == 2 and by_step["analysis"]["failed"] == []
    assert by_step["literature"]["status"] == "succeeded" and by_step["literature"]["works"] >= 1
    assert all(r.url.host == "api.openalex.org" or r.url.host == "api.crossref.org" for r in literature.requests)
    assert by_step["questions"]["selected"] >= 1
    assert by_step["literature"]["crossref_verified"] == 1 and by_step["literature"]["usable"] == 1

    # Literature -> question chain: the verified work was supplied as W1 and cited; the stored reference
    # is THIS document's work (same id, DOI and title), verified, not retracted, and the question is valid.
    prompt = fake.requests[2].messages[-1].content
    assert "[work: W1 |" in prompt and "doi: 10.1000/def" in prompt and "[work: W2 |" not in prompt
    chain = report["questions_literature"]
    assert chain["literature_status"] == "cited" and chain["works_supplied"] == 1
    assert chain["per_aspect"]["methodology"]["works_usable"] == 1
    assert [c["doi"] for c in chain["cited"]] == ["10.1000/def"] and chain["all_citations_consistent"]
    cited = chain["cited"][0]
    assert cited["belongs_to_document"] and cited["verification"] == "crossref_verified" and not cited["retracted"]
    document_works = {w["work_id"]: w["doi"] for w in report["literature"]["view"]["works"]}
    assert document_works[cited["work_id"]] == "10.1000/def"
    assert by_step["viva"]["evaluated"] >= 1

    # Exactly the planned model calls: 2 analysis + 1 questions + one per answered turn; paced one per minute.
    model_calls = len(fake.requests)
    assert model_calls == 3 + by_step["viva"]["turns"]
    assert sleeps == [65] * (model_calls - 1)
    assert by_step["usage records"]["ai_requests"] == model_calls
    assert model_calls <= e2e_synthetic.AI_REQUEST_CAP

    # Grounding: every analysis quote and question quote was located in the fictional thesis.
    quotes = [q for a in report["analysis"]["aspects"] for i in a["items"] for q in i["quotes"]]
    assert quotes and all(q["location_valid"] and q["quote"] for q in quotes)
    assert all(q["thesis_evidence"] for q in report["questions"]["questions"])

    # Every request fits Groq's free-plan tokens per minute (conservative estimate + reserved output).
    for request in fake.requests:
        assert context_budget.estimate_input_tokens(request.messages) + request.max_output_tokens <= GROQ_FREE_TPM

    # Cleanup: deleting the document removed every row of it; the content-free call records stay.
    assert set(report["cleanup"]["rows_left_for_document"].values()) == {0}
    assert report["cleanup"]["ai_call_records_kept"] == model_calls
    assert {row["profile"] for row in report["ai_call_records"]} == {"fyp_demo"}
    assert not any("password" in line.lower() or "Bearer" in line for line in lines)


def test_the_run_stops_after_an_analysis_with_no_result_before_any_literature_request(offline):
    client, fake, service, literature = offline
    fake._script.clear()                                 # drop the fixture's good replies
    for _ in range(4):                                   # each aspect: invalid, then an invalid repair
        fake.queue("not JSON at all")
    report = {}
    with pytest.raises(e2e_synthetic.StepFailed, match="analysis produced no result"):
        e2e_synthetic.run_workflow(client, service, destination="groq_free", pause=0,
                                   sleep=lambda s: None, log=lambda line: None, report=report)
    assert report["steps"][-1]["step"] == "analysis" and literature.requests == []


def test_a_failing_step_keeps_the_partial_report(offline):
    client, fake, service, _ = offline
    fake.requests.clear()
    report = {}
    with pytest.raises(e2e_synthetic.StepFailed):
        e2e_synthetic.run_workflow(client, service, destination="no_such_destination", pause=0,
                                   sleep=lambda s: None, log=lambda line: None, report=report)
    assert [s["step"] for s in report["steps"]] == ["synthetic account created"]
    assert fake.requests == []                                        # nothing reached a model


# --- The fictional fixture ---------------------------------------------------------------------------------


def test_the_fixture_is_clearly_fictional_and_names_no_real_people():
    thesis = e2e_synthetic.e2e_thesis()
    text = " ".join(block[1] for page in thesis.pages for block in page)
    assert "fictional" in text.lower() and "No real people" in text
    for real_looking in ("Smith", "Lee, K.", "Journal of Tests", "Higher Education Review"):
        assert real_looking not in text
    assert thesis.facts == VIVA.facts and len(thesis.pages) == len(VIVA.pages)   # same structure the tests pin
    assert thesis.pdf()[:4] == b"%PDF"


# --- Safety guards of the live command (none of these creates anything or sends anything) -------------------


def test_without_confirm_live_nothing_is_created(tmp_path, monkeypatch):
    monkeypatch.setattr(e2e_synthetic, "SCRATCH_ROOT", tmp_path)
    lines = []
    assert e2e_synthetic.main(["--provider", "groq"], out=lines.append) == 2
    assert "Nothing was created" in lines[0] and list(tmp_path.iterdir()) == []


def test_it_refuses_inside_a_process_whose_settings_are_already_loaded(tmp_path, monkeypatch):
    """In this test process backend.config is loaded (from the test environment): a live run must refuse."""
    monkeypatch.setattr(e2e_synthetic, "SCRATCH_ROOT", tmp_path)
    lines = []
    assert e2e_synthetic.main(["--provider", "groq", "--confirm-live"], out=lines.append) == 2
    assert "already loaded" in lines[0] and list(tmp_path.iterdir()) == []


def test_only_groq_is_offered_for_now():
    with pytest.raises(SystemExit):
        e2e_synthetic.main(["--provider", "gemini", "--confirm-live"])
    assert e2e_synthetic.PROVIDERS == {"groq": "groq-free/gpt-oss-120b"}


def test_the_scratch_database_can_never_be_the_real_one(tmp_path, monkeypatch):
    folder, database, uploads = e2e_synthetic.scratch_paths(tmp_path, "20261125T000000Z")
    assert database.parent == folder and uploads.parent == folder and folder.parent == tmp_path.resolve()
    assert database.resolve() != e2e_synthetic.REAL_DATABASE.resolve()
    monkeypatch.setattr(e2e_synthetic, "REAL_DATABASE", folder / "e2e.db")
    with pytest.raises(e2e_synthetic.StepFailed):
        e2e_synthetic.scratch_paths(tmp_path, "20261125T000000Z")


def test_the_scratch_environment_is_isolated_and_capped(tmp_path):
    env = e2e_synthetic.scratch_environment(tmp_path / "e2e.db", tmp_path / "uploads", "groq-free/gpt-oss-120b")
    assert env["DATABASE_URL"] == f"sqlite:///{(tmp_path / 'e2e.db').as_posix()}"
    assert "thesisguard.db" not in env["DATABASE_URL"]
    assert (env["AI_ENABLED"], env["DATA_POLICY_PROFILE"], env["AI_DEFAULT_MODEL"]) == \
        ("true", "fyp_demo", "groq-free/gpt-oss-120b")
    assert env["AI_USER_DAILY_REQUEST_LIMIT"] == env["AI_GLOBAL_DAILY_REQUEST_LIMIT"] == "20"
    assert env["LITERATURE_MAX_REQUESTS_PER_SEARCH"] == "25" and env["AI_MAINTENANCE_ENABLED"] == "false"
    assert not any("KEY" in name and name != "JWT_SECRET_KEY" for name in env)       # provider keys come from .env
    assert Path(env["UPLOAD_DIRECTORY"]).parent == tmp_path
