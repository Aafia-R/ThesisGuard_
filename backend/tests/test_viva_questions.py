"""
CP10b: AI question candidates + CSP selection, end to end with the
FakeProvider (nothing leaves the process) and mocked literature HTTP.
"""

import json
import logging
import sqlite3

import pytest
from sqlalchemy import select, text, update

from backend.ai.providers.fake import FakeProvider
from backend.database.connection import SessionLocal, engine
from backend.main import app
from backend.modules.documents.models import DocumentPage, ThesisDocument
from backend.modules.literature.models import LiteratureWork
from backend.modules.thesis_analysis import jobs
from backend.modules.thesis_analysis.models import AnalysisJob
from backend.modules.thesis_analysis.service import get_analysis_service
from backend.modules.viva_questions import runner as question_runner
from backend.modules.viva_questions.models import (
    QuestionCandidate, QuestionEvidence, QuestionReference, QuestionSet)
from backend.tests.test_literature import analysed, approve, run_literature_jobs, sources  # noqa: F401 (fixtures)
from backend.tests.test_thesis_analysis import build_service, make_student, page_of, processed
from backend.tests.thesis_fixtures import VIVA

API = "/api/v1/documents"


def candidate(question, quotes, document_id, *, difficulty="probe", examiner="research_methodologist",
              category="methodology", works=(), abstract_quote=None):
    external = [{"work": label, "basis": "metadata"} for label in works]
    if abstract_quote:
        external.append({"work": abstract_quote[0], "basis": "abstract", "quote": abstract_quote[1]})
    return {"text": question, "category": category, "difficulty": difficulty, "examiner": examiner,
            "thesis_evidence": [{"source": "D1", "page_number": page_of(document_id, q), "quote": q} for q in quotes],
            "external_evidence": external,
            "examiner_reasoning": "A quasi-experimental design invites questions about the missing control group.",
            "literature_link": "Compare with the supplied work on rehearsal." if external else None,
            "expected_answer_points": ["Names the threat", "Justifies the choice"],
            "rubric": {"strong": "Names threats and mitigations.", "adequate": "Names a threat.",
                       "weak": "Restates the design."},
            "follow_ups": ["What would a control group have changed?"]}


def candidates(*items):
    return json.dumps({"candidates": list(items)})


METHOD_Q = "Why was a quasi-experimental pre-test and post-test design chosen over a randomised design?"
METHOD_Q2 = "How might maturation between the pre-test and the post-test threaten your conclusion?"
RESULT_Q = "Why should the increase from 2.9 to 3.8 be attributed to the rehearsal sessions themselves?"


@pytest.fixture
def questions_ai(analysed):                                       # noqa: F811
    headers, document_id = analysed
    fake = FakeProvider()
    service = build_service(fake)
    app.dependency_overrides[get_analysis_service] = lambda: service
    yield headers, document_id, fake, service
    app.dependency_overrides.pop(get_analysis_service, None)


def run(service):
    while jobs.run_next_job(service):
        pass


def standard_replies(fake, document_id, works=()):
    fake.queue(candidates(
        candidate(METHOD_Q, [VIVA.facts["design"]], document_id, difficulty="challenge", works=works),
        candidate(METHOD_Q2, [VIVA.facts["design"]], document_id, difficulty="probe", category="methodology"),
    ))
    fake.queue(candidates(
        candidate(RESULT_Q, [VIVA.facts["result"]], document_id, category="results", examiner="technical_examiner"),
    ))


def generate(client, headers, document_id, fake, service, works=(), **body):
    standard_replies(fake, document_id, works)
    response = client.post(f"{API}/{document_id}/questions", headers=headers, json=body or None)
    assert response.status_code == 202, response.text
    run(service)
    return response.json()["set_id"]


def view(client, headers, document_id, **params):
    return client.get(f"{API}/{document_id}/questions", headers=headers, params=params).json()


# --- Starting -------------------------------------------------------------------------------------------


def test_questions_need_ai_and_a_current_analysis(client):
    headers = make_student(client)
    document_id = processed(client, headers)
    assert client.post(f"{API}/{document_id}/questions", headers=headers).status_code == 503   # AI off
    service = build_service(FakeProvider())
    app.dependency_overrides[get_analysis_service] = lambda: service
    try:
        refused = client.post(f"{API}/{document_id}/questions", headers=headers)
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "ANALYSIS_REQUIRED"
    finally:
        app.dependency_overrides.pop(get_analysis_service, None)


def test_end_to_end_with_verified_literature(client, sources, questions_ai):          # noqa: F811
    headers, document_id, fake, service = questions_ai
    approve(client, headers, document_id)
    run_literature_jobs()
    set_id = generate(client, headers, document_id, fake, service, works=("W1",))

    assert len(fake.requests) == 2                                        # methodology + results
    sent = fake.requests[0].messages[-1].content
    assert VIVA.facts["design"] in sent                                   # thesis excerpt
    assert "quasi-experimental rehearsal design" in sent                  # analysis statement (orientation)
    assert "Rehearsal and viva confidence" in sent or "Oral examination anxiety" in sent   # a verified work
    assert "Untraceable conference note" not in sent                      # unverified works are never supplied

    result = view(client, headers, document_id)
    assert result["question_set"]["set_id"] == set_id and result["question_set"]["status"] == "succeeded"
    assert result["question_set"]["current_content"] and result["question_set"]["csp"]["version"] == 2
    questions = result["questions"]
    assert [q["rank"] for q in questions] == list(range(1, len(questions) + 1))
    assert {q["aspect"] for q in questions} == {"methodology", "results"}
    assert all(q["valid"] and q["thesis_evidence"] and q["thesis_evidence"][0]["quote"] for q in questions)
    method = next(q for q in questions if q["text"] == METHOD_Q)
    assert method["thesis_evidence"][0]["quote"] == VIVA.facts["design"]
    assert method["external_references"][0]["verification"] == "crossref_verified"
    assert method["external_references"][0]["title"] and method["literature_link"]
    with SessionLocal() as db:
        purposes = db.execute(text("SELECT DISTINCT purpose, task FROM ai_call_records ORDER BY id DESC LIMIT 2")).all()
    assert all(p == "viva_preparation" and t.startswith("viva_questions.") for p, t in purposes)


def test_ungrounded_definitional_and_unsupplied_work_candidates_are_dropped(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    fake.queue(candidates(
        candidate(METHOD_Q, [VIVA.facts["design"]], document_id),
        candidate("Why did you interview two hundred nurses in a hospital setting?", [VIVA.facts["design"]],
                  document_id) | {"thesis_evidence": [{"source": "D1", "page_number": 1,
                                                       "quote": "We interviewed two hundred nurses in a hospital."}]},
        candidate("What is a quasi-experimental design?", [VIVA.facts["design"]], document_id),
        candidate("Why does the cited study on rehearsal contradict your chosen design?", [VIVA.facts["design"]],
                  document_id, works=("W7",)),
    ))
    client.post(f"{API}/{document_id}/questions", headers=headers, json={"aspects": ["methodology"],
                                                                         "use_literature": False})
    run(service)
    result = view(client, headers, document_id, include_candidates="true")
    assert [q["text"] for q in result["questions"]] == [METHOD_Q]
    coverage = result["question_set"]["coverage"]["methodology"]
    assert coverage["dropped_by_grounding"] == 2 and coverage["dropped_by_rules"] == {"definitional": 1}
    assert coverage["grounding_failures"]["work_not_supplied"] == 1


def test_duplicates_are_stored_but_never_both_selected(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    near_copy = METHOD_Q.replace("chosen", "selected")
    fake.queue(candidates(candidate(METHOD_Q, [VIVA.facts["design"]], document_id),
                          candidate(near_copy, [VIVA.facts["design"]], document_id)))
    client.post(f"{API}/{document_id}/questions", headers=headers, json={"aspects": ["methodology"]})
    run(service)
    everything = view(client, headers, document_id, include_candidates="true")["questions"]
    assert len(everything) == 2 and sum(q["selected"] for q in everything) == 1


# --- Staleness, reselection, retraction -----------------------------------------------------------------


def test_changed_thesis_text_invalidates_and_reselection_drops_it(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    generate(client, headers, document_id, fake, service)
    page = page_of(document_id, VIVA.facts["result"])
    with SessionLocal() as db, db.begin():
        row = db.scalar(select(DocumentPage).where(DocumentPage.document_id == document_id,
                                                   DocumentPage.page_number == page))
        row.native_text = row.native_text.replace("2.9 to 3.8", "2.1 to 3.8")
    stale = view(client, headers, document_id)["questions"]
    result_q = next(q for q in stale if q["aspect"] == "results")
    assert not result_q["valid"] and result_q["invalid_reasons"] == ["thesis_quote_changed"]
    assert result_q["thesis_evidence"][0]["quote"] is None                 # changed text is never shown as a quote
    after = client.post(f"{API}/{document_id}/questions/reselect", headers=headers).json()
    assert all(q["aspect"] != "results" for q in after["questions"]) and all(q["valid"] for q in after["questions"])
    assert any("excluded" in n for n in after["question_set"]["notices"])


def test_a_new_document_fingerprint_marks_the_whole_set_stale(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    generate(client, headers, document_id, fake, service)
    with SessionLocal() as db, db.begin():
        db.execute(update(ThesisDocument).where(ThesisDocument.id == document_id).values(content_fingerprint="e" * 64))
    result = view(client, headers, document_id)
    assert not result["question_set"]["current_content"]
    assert all("thesis_changed" in q["invalid_reasons"] for q in result["questions"])
    assert client.post(f"{API}/{document_id}/questions/reselect", headers=headers).json()["questions"] == []


def test_retracted_or_deleted_cited_works_invalidate_the_question(client, sources, questions_ai):   # noqa: F811
    headers, document_id, fake, service = questions_ai
    approve(client, headers, document_id)
    run_literature_jobs()
    generate(client, headers, document_id, fake, service, works=("W1",))
    with SessionLocal() as db:
        work_id = db.scalar(select(QuestionReference.work_id).where(QuestionReference.document_id == document_id))
    with SessionLocal() as db, db.begin():
        db.execute(update(LiteratureWork).where(LiteratureWork.id == work_id).values(retracted=1))
    cited = next(q for q in view(client, headers, document_id)["questions"] if q["text"] == METHOD_Q)
    assert cited["invalid_reasons"] == ["cited_work_retracted"]
    after = client.post(f"{API}/{document_id}/questions/reselect", headers=headers).json()["questions"]
    assert METHOD_Q not in [q["text"] for q in after]
    client.delete(f"{API}/{document_id}/literature", headers=headers)
    removed = next(q for q in view(client, headers, document_id, include_candidates="true")["questions"]
                   if q["text"] == METHOD_Q)
    assert removed["invalid_reasons"] == ["cited_work_removed"] and removed["external_references"][0]["work_id"] is None


def test_an_empty_selection_fails_and_keeps_the_previous_set(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    first = generate(client, headers, document_id, fake, service)
    fake.queue(candidates())
    fake.queue(candidates())
    second = client.post(f"{API}/{document_id}/questions", headers=headers).json()["set_id"]
    run(service)
    failed = client.get(f"{API}/{document_id}/questions/sets/{second}", headers=headers).json()
    assert (failed["status"], failed["error_code"]) == ("failed", "no_valid_question")
    assert view(client, headers, document_id)["question_set"]["set_id"] == first


def test_a_new_set_supersedes_the_previous_one(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    first = generate(client, headers, document_id, fake, service)
    second = generate(client, headers, document_id, fake, service)
    assert client.get(f"{API}/{document_id}/questions/sets/{first}", headers=headers).json()["status"] == "superseded"
    assert view(client, headers, document_id)["question_set"]["set_id"] == second


# --- Ownership, deletion, worker safety ---------------------------------------------------------------


def test_owner_only(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    set_id = generate(client, headers, document_id, fake, service)
    stranger = make_student(client)
    for method, path in (("post", ""), ("get", ""), ("get", f"/sets/{set_id}"), ("post", "/reselect"), ("delete", "")):
        assert getattr(client, method)(f"{API}/{document_id}/questions{path}", headers=stranger).status_code == 404
    assert client.get(f"{API}/{document_id}/questions").status_code == 401
    other_document = processed(client, stranger)
    assert client.get(f"{API}/{other_document}/questions/sets/{set_id}", headers=stranger).status_code == 404


def test_deleting_questions_and_the_document_removes_everything(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    generate(client, headers, document_id, fake, service)
    deleted = client.delete(f"{API}/{document_id}/questions", headers=headers).json()
    assert deleted["deleted_questions"] == 3
    with SessionLocal() as db:
        assert db.scalar(select(QuestionEvidence).where(QuestionEvidence.document_id == document_id)) is None
    generate(client, headers, document_id, fake, service)
    assert client.delete(f"{API}/{document_id}", headers=headers).status_code == 204
    with SessionLocal() as db:
        for model in (QuestionSet, QuestionCandidate, QuestionEvidence, QuestionReference):
            assert db.scalar(select(model).where(model.document_id == document_id)) is None


def test_a_stale_worker_saves_nothing(client, questions_ai, monkeypatch):
    headers, document_id, fake, service = questions_ai
    standard_replies(fake, document_id)
    client.post(f"{API}/{document_id}/questions", headers=headers)
    real = question_runner.generate_aspect

    def reclaimed(*args, **kwargs):
        result = real(*args, **kwargs)
        with engine.begin() as connection:
            connection.execute(text("UPDATE analysis_jobs SET owner_token = :t WHERE kind = 'questions' "
                                    "AND status = 'running'"), {"t": "f" * 32})
        return result

    monkeypatch.setattr(question_runner, "generate_aspect", reclaimed)
    jobs.run_next_job(service)
    with SessionLocal() as db:
        assert db.scalar(select(QuestionCandidate).where(QuestionCandidate.document_id == document_id)) is None


def test_shutdown_hands_back_and_a_resumed_job_never_resends_an_aspect(client, questions_ai, monkeypatch):
    headers, document_id, fake, service = questions_ai
    standard_replies(fake, document_id)
    set_id = client.post(f"{API}/{document_id}/questions", headers=headers).json()["set_id"]
    control = jobs.WorkerControl()
    real = question_runner.generate_aspect

    def stop_after_first(*args, **kwargs):
        result = real(*args, **kwargs)
        control.stop.set()
        return result

    monkeypatch.setattr(question_runner, "generate_aspect", stop_after_first)
    jobs.run_next_job(service, control=control)
    with SessionLocal() as db:
        question_set = db.get(QuestionSet, set_id)
        assert (question_set.status, question_set.aspects_done) == ("queued", ["methodology"])
    monkeypatch.setattr(question_runner, "generate_aspect", real)
    run(service)
    assert len(fake.requests) == 2                                        # methodology was not sent again
    assert view(client, headers, document_id)["question_set"]["set_id"] == set_id


def test_repeated_interruptions_fail_the_set(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    set_id = client.post(f"{API}/{document_id}/questions", headers=headers).json()["set_id"]
    with engine.begin() as connection:
        connection.execute(text("UPDATE question_sets SET attempts = 3 WHERE id = :s"), {"s": set_id})
    run(service)
    assert client.get(f"{API}/{document_id}/questions/sets/{set_id}", headers=headers).json()["error_code"] == \
        "repeatedly_interrupted"
    assert fake.requests == []


def test_question_text_never_reaches_the_logs(client, questions_ai, caplog):
    headers, document_id, fake, service = questions_ai
    with caplog.at_level(logging.DEBUG):
        generate(client, headers, document_id, fake, service)
        view(client, headers, document_id)
    ours = " ".join(r.getMessage() for r in caplog.records if r.name.startswith("backend"))
    assert "quasi-experimental" not in ours and "2.9 to 3.8" not in ours and "maturation" not in ours


@pytest.mark.parametrize("question, dropped", [
    ("What is a quasi-experimental design?", True),
    ("What are the threats to internal validity?", True),
    ("Define statistical power for your study.", True),
    ("What does convenience sampling mean in your context?", True),
    ("List the instruments you used?", True),
    ("Why is a quasi-experimental design defensible when randomisation was possible?", False),
    ("What is the strongest alternative explanation for the increase in confidence?", False),
    ("How would your conclusion change if the sample were drawn from one faculty", True),   # not a question
])
def test_definition_and_recall_questions_are_refused(question, dropped):
    from types import SimpleNamespace

    from backend.modules.viva_questions.rules import check

    item = SimpleNamespace(text=question, thesis_evidence=[SimpleNamespace(start_offset=0)])
    kept, _ = check([item])
    assert (kept == []) is dropped


# --- H1: selection under lease protection; the node budget ------------------------------------------------


def test_a_selection_slower_than_the_lease_still_saves(client, questions_ai, monkeypatch):
    import time
    from datetime import timedelta

    from backend.modules.viva_questions import selection

    headers, document_id, fake, service = questions_ai
    standard_replies(fake, document_id)
    set_id = client.post(f"{API}/{document_id}/questions", headers=headers).json()["set_id"]
    real_choose = selection.choose

    def slow_choose(*args, **kwargs):
        time.sleep(3.0)                                       # longer than the 2 s lease below
        return real_choose(*args, **kwargs)

    monkeypatch.setattr(selection, "choose", slow_choose)
    jobs.run_next_job(service, lease=timedelta(seconds=2), heartbeat_interval=0.3)
    saved = client.get(f"{API}/{document_id}/questions/sets/{set_id}", headers=headers).json()
    # 2 of 3: the two methodology candidates quote the same sentence with the same category (H3 duplicates)
    assert saved["status"] == "succeeded" and saved["selected_count"] == 2
    assert len(fake.requests) == 2                            # no AI call was repeated


def test_an_exhausted_selection_budget_fails_cleanly_and_keeps_the_previous_set(client, questions_ai, monkeypatch):
    from backend.modules.viva_questions import service as question_service
    from backend.modules.viva_questions.csp import CSPConfig

    headers, document_id, fake, service = questions_ai
    first = generate(client, headers, document_id, fake, service)
    monkeypatch.setattr(question_service, "CSP_DEFAULTS", CSPConfig(node_budget=1))
    second = generate(client, headers, document_id, fake, service)
    failed = client.get(f"{API}/{document_id}/questions/sets/{second}", headers=headers).json()
    assert (failed["status"], failed["error_code"]) == ("failed", "selection_budget_exceeded")
    assert failed["csp"]["node_budget"] == 1 and failed["csp"]["version"] == 2
    current = view(client, headers, document_id)
    assert current["question_set"]["set_id"] == first and all(q["valid"] for q in current["questions"])
    with SessionLocal() as db:                                # the candidates are kept: nothing was wasted silently
        assert db.scalar(select(QuestionCandidate).where(QuestionCandidate.set_id == second)) is not None


def test_a_stored_version_1_configuration_still_selects(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    generate(client, headers, document_id, fake, service)
    with SessionLocal() as db, db.begin():
        question_set = db.scalar(select(QuestionSet).where(QuestionSet.document_id == document_id,
                                                           QuestionSet.status == "succeeded"))
        old = {k: v for k, v in question_set.csp_config.items() if k != "node_budget"} | {"version": 1}
        question_set.csp_config = old
    after = client.post(f"{API}/{document_id}/questions/reselect", headers=headers).json()
    assert len(after["questions"]) == 2 and after["question_set"]["coverage"]["selection"]["status"] == "optimal"


# --- Reselection safeguards: cooldown, interactive budget, still-current check -----------------------------


def selection_flags(document_id):
    with SessionLocal() as db:
        return sorted(db.execute(select(QuestionCandidate.id, QuestionCandidate.selected,
                                        QuestionCandidate.selection_rank)
                                 .where(QuestionCandidate.document_id == document_id)).all())


def test_reselection_has_a_per_document_cooldown(client, questions_ai, monkeypatch):
    from backend.config import settings

    headers, document_id, fake, service = questions_ai
    generate(client, headers, document_id, fake, service)
    monkeypatch.setattr(settings, "questions_reselect_cooldown_seconds", 60)
    assert client.post(f"{API}/{document_id}/questions/reselect", headers=headers).status_code == 200
    refused = client.post(f"{API}/{document_id}/questions/reselect", headers=headers)
    assert refused.status_code == 429 and refused.json()["error"]["code"] == "RESELECT_COOLDOWN"
    assert "Please wait about" in refused.json()["error"]["message"]
    assert 1 <= int(refused.headers["Retry-After"]) <= 60
    monkeypatch.setattr(settings, "questions_reselect_cooldown_seconds", 0)
    assert client.post(f"{API}/{document_id}/questions/reselect", headers=headers).status_code == 200


def test_concurrent_reselection_claims_let_exactly_one_through(client, questions_ai):
    import threading

    from backend.modules.viva_questions import repository as question_repository

    headers, document_id, fake, service = questions_ai
    set_id = generate(client, headers, document_id, fake, service)
    results, barrier = [], threading.Barrier(4)

    def claim():
        barrier.wait()
        results.append(question_repository.claim_reselect(set_id, 60))

    threads = [threading.Thread(target=claim) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 4 and results.count(None) == 1
    assert all(isinstance(r, int) and r >= 1 for r in results if r is not None)


def test_an_exhausted_interactive_budget_keeps_the_current_selection(client, questions_ai, monkeypatch):
    from backend.config import settings

    headers, document_id, fake, service = questions_ai
    generate(client, headers, document_id, fake, service)
    before = selection_flags(document_id)
    monkeypatch.setattr(settings, "questions_reselect_node_budget", 1)
    refused = client.post(f"{API}/{document_id}/questions/reselect", headers=headers)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "RESELECT_TOO_COMPLEX"
    assert "kept unchanged" in refused.json()["error"]["message"]
    assert selection_flags(document_id) == before


def test_generation_keeps_the_full_budget_and_reselection_uses_the_smaller_one(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    set_id = generate(client, headers, document_id, fake, service)
    generated = client.get(f"{API}/{document_id}/questions/sets/{set_id}", headers=headers).json()
    assert generated["csp"]["node_budget"] == 200_000
    assert generated["coverage"]["selection"]["csp"]["node_budget"] == 200_000
    after = client.post(f"{API}/{document_id}/questions/reselect", headers=headers).json()
    assert after["question_set"]["coverage"]["selection"]["csp"]["node_budget"] == 20_000
    assert after["question_set"]["csp"]["node_budget"] == 200_000               # the stored config is unchanged


def test_a_set_superseded_during_reselection_is_never_written(client, questions_ai, monkeypatch):
    from backend.modules.viva_questions import selection

    headers, document_id, fake, service = questions_ai
    set_id = generate(client, headers, document_id, fake, service)
    before = selection_flags(document_id)
    real_choose = selection.choose

    def superseded_meanwhile(*args, **kwargs):
        result = real_choose(*args, **kwargs)
        with engine.begin() as connection:                       # a newer set completes concurrently
            connection.execute(text("UPDATE question_sets SET status = 'superseded' WHERE id = :s"), {"s": set_id})
        return result

    monkeypatch.setattr(selection, "choose", superseded_meanwhile)
    refused = client.post(f"{API}/{document_id}/questions/reselect", headers=headers)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "QUESTION_SET_CHANGED"
    assert selection_flags(document_id) == before


def test_pipeline_references_carry_their_own_document(client, sources, questions_ai):      # noqa: F811
    headers, document_id, fake, service = questions_ai
    approve(client, headers, document_id)
    run_literature_jobs()
    generate(client, headers, document_id, fake, service, works=("W1",))
    with SessionLocal() as db:
        rows = db.execute(select(QuestionReference.document_id, QuestionReference.work_document_id,
                                 QuestionReference.work_id).where(QuestionReference.document_id == document_id)).all()
    assert rows and all(doc == work_doc and work_id is not None for doc, work_doc, work_id in rows)
