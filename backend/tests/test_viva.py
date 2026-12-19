"""
CP11: the adaptive viva end to end, with the FakeProvider (nothing leaves the
process), mocked literature HTTP and synthetic theses. Includes the
integrated CP10a -> CP10b -> CP11 workflow.
"""

import json
import logging
import sqlite3

import pytest
from sqlalchemy import select, text

from backend.database.connection import SessionLocal, engine
from backend.main import app
from backend.modules.documents.models import DocumentPage
from backend.modules.thesis_analysis import jobs
from backend.modules.thesis_analysis.models import AnalysisJob
from backend.modules.thesis_analysis.service import get_analysis_service
from backend.modules.viva import runner as viva_runner
from backend.modules.viva.models import VivaSession, VivaTurn
from backend.tests.test_literature import analysed, approve, run_literature_jobs, sources  # noqa: F401
from backend.tests.test_thesis_analysis import build_service, make_student, page_of, processed
from backend.tests.test_viva_questions import (  # noqa: F401
    METHOD_Q, METHOD_Q2, RESULT_Q, candidate, candidates, generate, questions_ai, run, view)
from backend.tests.thesis_fixtures import VIVA

API = "/api/v1/documents"
SECRET_ANSWER = "Randomisation was impossible because the faculties scheduled vivas independently zebrafinch."


def evaluation(outcome, points=(0,), limitation=False, feedback="You named the main threat but not a mitigation."):
    return json.dumps({"outcome": outcome, "addressed_points": list(points), "feedback": feedback,
                       "acknowledged_limitation": limitation})


@pytest.fixture
def viva(client, questions_ai):                                    # noqa: F811
    headers, document_id, fake, service = questions_ai
    generate(client, headers, document_id, fake, service)
    fake.requests.clear()
    return headers, document_id, fake, service


def start(client, headers, document_id, **body):
    response = client.post(f"{API}/{document_id}/viva/sessions", headers=headers, json=body or None)
    assert response.status_code == 201, response.text
    return response.json()


def answer(client, headers, document_id, session, text="A considered answer about the design threats."):
    return client.post(f"{API}/{document_id}/viva/sessions/{session['session_id']}/answers", headers=headers,
                       json={"turn_id": session["current_turn"]["turn_id"], "answer": text})


def state(client, headers, document_id, session_id):
    return client.get(f"{API}/{document_id}/viva/sessions/{session_id}", headers=headers).json()


# --- Starting -------------------------------------------------------------------------------------------


def test_starting_needs_ai_and_questions(client, analysed):        # noqa: F811
    headers, document_id = analysed
    assert client.post(f"{API}/{document_id}/viva/sessions", headers=headers).status_code == 503
    app.dependency_overrides[get_analysis_service] = lambda: build_service(__import__(
        "backend.ai.providers.fake", fromlist=["FakeProvider"]).FakeProvider())
    try:
        refused = client.post(f"{API}/{document_id}/viva/sessions", headers=headers)
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "QUESTIONS_REQUIRED"
    finally:
        app.dependency_overrides.pop(get_analysis_service, None)


def test_the_first_question_is_chosen_by_expectimax_among_selected_questions(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    selected = {q["question_id"] for q in view(client, headers, document_id)["questions"]}
    turn = session["current_turn"]
    assert session["status"] == "active" and turn["kind"] == "question" and turn["question_id"] in selected
    assert turn["why_chosen"]["alternatives"] and turn["why_chosen"]["move"] == "ask"
    assert set(session["mastery"]) == {"methodology", "results"} and set(session["mastery"].values()) == {0.3}
    assert fake.requests == []                                             # choosing needs no AI call
    again = client.post(f"{API}/{document_id}/viva/sessions", headers=headers)
    assert again.status_code == 409 and again.json()["error"]["code"] == "VIVA_SESSION_OPEN"


# --- Answering, evaluation, BKT, Expectimax ----------------------------------------------------------------


def test_an_answer_is_evaluated_and_updates_mastery_and_the_next_move(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    aspect = session["current_turn"]["aspect"]
    accepted = answer(client, headers, document_id, session, SECRET_ANSWER)
    assert accepted.status_code == 202 and accepted.json()["status"] == "evaluating"
    fake.queue(evaluation("strong", points=(0, 1, 7)))
    run(service)

    after = state(client, headers, document_id, session["session_id"])
    first = after["turns"][0]
    assert first["evaluation_status"] == "evaluated" and first["outcome"] == "strong"
    assert first["addressed_points"] == [0, 1]                             # out-of-range index dropped
    assert first["mastery_before"] == 0.3 and first["mastery_after"] == pytest.approx(0.685)
    assert after["mastery"][aspect] == pytest.approx(0.685, abs=1e-4)
    assert after["status"] == "active" and after["current_turn"]["position"] == 1
    sent = fake.requests[0]
    assert SECRET_ANSWER in sent.messages[-1].content and VIVA.facts["design" if aspect == "methodology"
                                                                      else "result"] in sent.messages[-1].content
    with SessionLocal() as db:
        purpose, task = db.execute(text("SELECT purpose, task FROM ai_call_records ORDER BY id DESC LIMIT 1")).one()
    assert (purpose, task) == ("viva_preparation", "viva.evaluate_answer")


def test_a_vague_answer_gets_a_stored_follow_up(client, questions_ai):    # noqa: F811
    headers, document_id, fake, service = questions_ai
    fake.queue(candidates(candidate(METHOD_Q, [VIVA.facts["design"]], document_id),
                          candidate(METHOD_Q2, [VIVA.facts["sampling"]], document_id, difficulty="challenge")))
    client.post(f"{API}/{document_id}/questions", headers=headers, json={"aspects": ["methodology"]})
    run(service)
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session)
    fake.queue(evaluation("partial"))
    run(service)
    turn = state(client, headers, document_id, session["session_id"])["current_turn"]
    assert turn["kind"] == "follow_up" and turn["prompt"] == "What would a control group have changed?"
    assert turn["question_id"] == session["current_turn"]["question_id"]


def test_an_honest_limitation_is_never_scored_weak(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session, "The single university setting limits generalisation, I agree.")
    fake.queue(evaluation("weak", points=(), limitation=True))
    run(service)
    first = state(client, headers, document_id, session["session_id"])["turns"][0]
    assert (first["outcome"], first["acknowledged_limitation"]) == ("partial", True)


def test_a_session_runs_to_completion_and_reports_uncalibrated_readiness(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id, max_turns=3)
    for outcome in ("strong", "weak", "partial"):
        current = state(client, headers, document_id, session["session_id"])
        assert answer(client, headers, document_id, current).status_code == 202
        fake.queue(evaluation(outcome))
        run(service)
    done = state(client, headers, document_id, session["session_id"])
    assert done["status"] == "completed" and done["current_turn"] is None and len(done["turns"]) == 3
    report = client.get(f"{API}/{document_id}/viva/sessions/{session['session_id']}/report", headers=headers).json()
    body = report["report"]
    assert body["calibrated"] is False and "NOT calibrated" in body["calibration_notice"]
    assert 0 <= body["readiness_score"] <= 1 and body["answers_evaluated"] == 3
    assert body["aspects_total"] == 2 and body["parameters"]["bkt"]["version"] == 1
    assert all(a["band"] in ("ready", "developing", "needs_work", "not_assessed") for a in body["aspects"])
    listed = client.get(f"{API}/{document_id}/viva/sessions", headers=headers).json()
    assert listed[0]["session_id"] == session["session_id"] and listed[0]["status"] == "completed"


def test_a_failed_evaluation_keeps_the_answer_and_allows_a_retry(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session)
    fake.queue("this is not json")
    fake.queue("still not json")
    fake.queue("never json")
    run(service)
    failed = state(client, headers, document_id, session["session_id"])
    assert failed["status"] == "active" and failed["turns"][0]["evaluation_status"] == "failed"
    assert failed["turns"][0]["answer"] and failed["turns"][0]["error_code"]
    assert answer(client, headers, document_id, failed).status_code == 202
    fake.queue(evaluation("strong"))
    run(service)
    assert state(client, headers, document_id, session["session_id"])["turns"][0]["outcome"] == "strong"


# --- CP14: an evaluation prompt that does not fit the model's context --------------------------------------


def window_for(limit_tokens: int, max_output: int) -> int:
    """The context window whose input limit (context_budget.input_limit) is about `limit_tokens`."""
    return -(-(limit_tokens + max_output) * 10 // 9) + 1


def shrink_window(service, limit_tokens: int):
    import dataclasses
    from backend.modules.viva.tasks import SPEC
    model = service.catalog.models["fake/structured"]
    small = dataclasses.replace(model, context_window_tokens=window_for(limit_tokens, SPEC.max_output_tokens))
    service.catalog = dataclasses.replace(service.catalog, models={**service.catalog.models, model.key: small})


def prompt_sizes(service, turn_id: int, answer_text: str) -> tuple[int, int, int]:
    """Estimated tokens WITH all excerpts and with NONE, plus the number of excerpts (all offline)."""
    from backend.modules.viva.tasks import TASK_NAME
    prepared = viva_runner._prepare(turn_id)
    full = viva_runner.evaluation_input(prepared["candidate"], prepared["turn"], prepared["excerpts"], answer_text)
    bare = viva_runner.evaluation_input(prepared["candidate"], prepared["turn"], [], answer_text)
    return (service.fits_context(TASK_NAME, full).estimated_tokens,
            service.fits_context(TASK_NAME, bare).estimated_tokens, len(prepared["excerpts"]))


def test_an_overlong_evaluation_drops_excerpts_until_it_fits(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    long_answer = (SECRET_ANSWER + " " + "I would add a control cohort and pre-register the analysis. " * 40).strip()
    assert answer(client, headers, document_id, session, long_answer).status_code == 202
    with_all, with_none, excerpts = prompt_sizes(service, session["current_turn"]["turn_id"], long_answer)
    assert excerpts >= 1 and with_all > with_none
    shrink_window(service, (with_all + with_none) // 2)          # fits only once excerpts are dropped
    fake.queue(evaluation("strong"))
    run(service)
    turn = state(client, headers, document_id, session["session_id"])["turns"][0]
    assert turn["evaluation_status"] == "evaluated" and turn["outcome"] == "strong"
    sent = fake.requests[-1].messages[-1].content
    assert long_answer in sent                                    # the student's answer is never trimmed
    assert sent.count("[source: D") < excerpts                    # thesis context was trimmed instead


def test_an_evaluation_that_cannot_fit_fails_as_answer_too_long_without_a_model_call(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    long_answer = ("My answer explains the sampling frame and its threats in detail. " * 60).strip()
    answer(client, headers, document_id, session, long_answer)
    _, with_none, _ = prompt_sizes(service, session["current_turn"]["turn_id"], long_answer)
    shrink_window(service, with_none - 50)                       # even the bare prompt is too large
    with SessionLocal() as db:
        calls_before = db.execute(text("SELECT count(*) FROM ai_call_records")).scalar()
    run(service)
    failed = state(client, headers, document_id, session["session_id"])
    turn = failed["turns"][0]
    assert turn["evaluation_status"] == "failed" and turn["error_code"] == "answer_too_long"
    assert turn["answer"] == long_answer                          # kept, so the student can shorten it
    assert fake.requests == []
    with SessionLocal() as db:
        assert db.execute(text("SELECT count(*) FROM ai_call_records")).scalar() == calls_before
    assert answer(client, headers, document_id, failed, "A shorter answer.").status_code == 202


def test_a_question_whose_evidence_changed_is_skipped_without_an_ai_call(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    quote = VIVA.facts["design"] if session["current_turn"]["aspect"] == "methodology" else VIVA.facts["result"]
    page = page_of(document_id, quote)
    answer(client, headers, document_id, session)
    with SessionLocal() as db, db.begin():
        row = db.scalar(select(DocumentPage).where(DocumentPage.document_id == document_id,
                                                   DocumentPage.page_number == page))
        row.native_text = row.native_text.replace(quote, quote.upper())
    run(service)
    after = state(client, headers, document_id, session["session_id"])
    assert after["turns"][0]["evaluation_status"] == "skipped_invalid" and fake.requests == []
    assert any("skipped" in n for n in after["notices"])
    assert all(t["question_id"] != session["current_turn"]["question_id"] for t in after["turns"][1:])


def test_ending_a_session_cancels_its_pending_evaluation(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session)
    ended = client.post(f"{API}/{document_id}/viva/sessions/{session['session_id']}/end", headers=headers).json()
    assert ended["status"] == "ended_by_student"
    run(service)
    assert fake.requests == []
    assert answer(client, headers, document_id, session).status_code == 409


def test_answering_a_turn_that_is_not_open_is_refused(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session)
    again = answer(client, headers, document_id, session)                 # evaluation already queued
    assert again.status_code == 409 and again.json()["error"]["code"] == "VIVA_TURN_NOT_OPEN"
    assert client.post(f"{API}/{document_id}/viva/sessions/{session['session_id']}/answers", headers=headers,
                       json={"turn_id": session["current_turn"]["turn_id"], "answer": "   "}).status_code in (409, 422)


# --- Ownership, deletion, worker safety, privacy ------------------------------------------------------------


def test_owner_only(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    stranger = make_student(client)
    sid = session["session_id"]
    for method, path, body in (("post", "/viva/sessions", None), ("get", "/viva/sessions", None),
                               ("get", f"/viva/sessions/{sid}", None), ("post", f"/viva/sessions/{sid}/end", None),
                               ("get", f"/viva/sessions/{sid}/report", None), ("delete", "/viva", None),
                               ("post", f"/viva/sessions/{sid}/answers", {"turn_id": 1, "answer": "x"})):
        kwargs = {"headers": stranger, **({"json": body} if body else {})}
        assert getattr(client, method)(f"{API}/{document_id}{path}", **kwargs).status_code == 404
    other = processed(client, stranger)
    assert client.get(f"{API}/{other}/viva/sessions/{sid}", headers=stranger).status_code == 404
    assert client.get(f"{API}/{document_id}/viva/sessions/{sid}").status_code == 401


def test_deleting_viva_questions_or_the_document_removes_sessions(client, viva):
    headers, document_id, fake, service = viva
    start(client, headers, document_id)
    assert client.delete(f"{API}/{document_id}/viva", headers=headers).json()["deleted_sessions"] == 1
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session)
    client.delete(f"{API}/{document_id}/questions", headers=headers)       # sessions are built on the questions
    with SessionLocal() as db:
        assert db.scalar(select(VivaSession).where(VivaSession.document_id == document_id)) is None
        assert db.scalar(select(AnalysisJob.status).where(AnalysisJob.document_id == document_id,
                                                          AnalysisJob.kind == "evaluation")
                         .order_by(AnalysisJob.id.desc())) == "cancelled"
    assert client.delete(f"{API}/{document_id}", headers=headers).status_code == 204
    with SessionLocal() as db:
        assert db.scalar(select(VivaTurn).where(VivaTurn.document_id == document_id)) is None


def test_a_stale_worker_never_saves_an_evaluation(client, viva, monkeypatch):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session)
    fake.queue(evaluation("strong"))
    real = viva_runner.post_process

    def reclaimed(*args, **kwargs):
        with engine.begin() as connection:
            connection.execute(text("UPDATE analysis_jobs SET owner_token = :t WHERE kind = 'evaluation' "
                                    "AND status = 'running'"), {"t": "f" * 32})
        return real(*args, **kwargs)

    monkeypatch.setattr(viva_runner, "post_process", reclaimed)
    jobs.run_next_job(service)
    after = state(client, headers, document_id, session["session_id"])
    assert after["turns"][0]["outcome"] is None and len(after["turns"]) == 1 and after["mastery"] == session["mastery"]


def test_shutdown_hands_the_evaluation_back_and_it_resumes_once(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session)
    control = jobs.WorkerControl()
    control.stop.set()
    claimed = jobs.claim_next(jobs.default_lease())
    assert claimed is not None
    job_id, token = claimed
    viva_runner.run_evaluation_job(job_id=job_id, token=token, lease=jobs.default_lease(), interval=60,
                                   control=control, session_factory=jobs.ImmediateSessionLocal, service=service)
    with SessionLocal() as db:
        assert db.get(AnalysisJob, job_id).status == "queued"
        assert db.scalar(select(VivaTurn.evaluation_status).where(VivaTurn.job_id == job_id)) == "queued"
    assert fake.requests == []
    fake.queue(evaluation("strong"))
    run(service)
    assert len(fake.requests) == 1
    assert state(client, headers, document_id, session["session_id"])["turns"][0]["outcome"] == "strong"


def test_repeated_interruptions_fail_the_evaluation(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session)
    with engine.begin() as connection:
        connection.execute(text("UPDATE viva_turns SET attempts = 3 WHERE session_id = :s"),
                           {"s": session["session_id"]})
    run(service)
    turn = state(client, headers, document_id, session["session_id"])["turns"][0]
    assert (turn["evaluation_status"], turn["error_code"]) == ("failed", "repeatedly_interrupted")
    assert fake.requests == []


def test_answers_and_feedback_never_reach_the_logs(client, viva, caplog):
    headers, document_id, fake, service = viva
    with caplog.at_level(logging.DEBUG):
        session = start(client, headers, document_id)
        answer(client, headers, document_id, session, SECRET_ANSWER)
        fake.queue(evaluation("strong", feedback="Convincing pelicanword justification."))
        run(service)
        state(client, headers, document_id, session["session_id"])
    ours = " ".join(r.getMessage() for r in caplog.records if r.name.startswith("backend"))
    assert "zebrafinch" not in ours and "pelicanword" not in ours and "quasi-experimental" not in ours


# --- The integrated CP10a -> CP10b -> CP11 workflow ----------------------------------------------------------


def test_integrated_literature_questions_and_adaptive_viva(client, sources, questions_ai):   # noqa: F811
    headers, document_id, fake, service = questions_ai
    # CP10a: local plan, explicit approval, mocked OpenAlex/Crossref
    plan = client.post(f"{API}/{document_id}/literature/plan", headers=headers).json()
    assert approve(client, headers, document_id, [q["query"] for q in plan["queries"]]).status_code == 202
    run_literature_jobs()
    assert sources.requests and {r.url.host for r in sources.requests} <= {"api.openalex.org", "api.crossref.org"}
    # CP10b: candidates citing a verified work, CSP selection
    generate(client, headers, document_id, fake, service, works=("W1",))
    questions = view(client, headers, document_id)["questions"]
    assert any(q["external_references"] for q in questions) and all(q["valid"] for q in questions)
    # CP11: adaptive viva over exactly those questions
    session = start(client, headers, document_id, max_turns=2)
    asked = []
    for outcome in ("partial", "strong"):
        current = state(client, headers, document_id, session["session_id"])
        asked.append(current["current_turn"]["question_id"])
        answer(client, headers, document_id, current)
        fake.queue(evaluation(outcome))
        run(service)
    assert set(asked) <= {q["question_id"] for q in questions}
    final = state(client, headers, document_id, session["session_id"])
    assert final["status"] == "completed"
    report = client.get(f"{API}/{document_id}/viva/sessions/{session['session_id']}/report", headers=headers).json()
    assert report["report"]["calibrated"] is False and report["report"]["answers_evaluated"] == 2
    with SessionLocal() as db:
        calls = db.execute(text("SELECT task, purpose, destination FROM ai_call_records "
                                "WHERE task LIKE 'viva%' ORDER BY id DESC LIMIT 4")).all()
    assert all(purpose == "viva_preparation" and destination == "fake" for _, purpose, destination in calls)


# --- M1: deleting the analysis cancels ONLY analysis jobs -----------------------------------------------------


def job_status(document_id, kind):
    with SessionLocal() as db:
        return db.scalar(select(AnalysisJob.status).where(AnalysisJob.document_id == document_id,
                                                          AnalysisJob.kind == kind).order_by(AnalysisJob.id.desc()))


def test_deleting_the_analysis_leaves_a_literature_search_running(client, sources, analysed):   # noqa: F811
    headers, document_id = analysed
    search_id = approve(client, headers, document_id).json()["search_id"]
    assert client.delete(f"{API}/{document_id}/analysis", headers=headers).status_code == 200
    assert job_status(document_id, "literature") == "queued"
    run_literature_jobs()
    search = client.get(f"{API}/{document_id}/literature/searches/{search_id}", headers=headers).json()
    assert search["status"] == "succeeded" and job_status(document_id, "literature") == "succeeded"


def test_deleting_the_analysis_leaves_a_question_job_to_finish_not_stuck(client, questions_ai):   # noqa: F811
    headers, document_id, fake, service = questions_ai
    set_id = client.post(f"{API}/{document_id}/questions", headers=headers).json()["set_id"]
    client.delete(f"{API}/{document_id}/analysis", headers=headers)
    assert job_status(document_id, "questions") == "queued"
    run(service)
    question_set = client.get(f"{API}/{document_id}/questions/sets/{set_id}", headers=headers).json()
    # with no analysis left there is nothing to draft from: it FINISHES (failed), with no AI call, never stuck
    assert (question_set["status"], question_set["error_code"]) == ("failed", "no_valid_question")
    assert job_status(document_id, "questions") == "failed" and fake.requests == []


def test_deleting_the_analysis_leaves_a_viva_evaluation_to_complete(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session)
    client.delete(f"{API}/{document_id}/analysis", headers=headers)
    assert job_status(document_id, "evaluation") == "queued"
    fake.queue(evaluation("strong"))
    run(service)
    after = state(client, headers, document_id, session["session_id"])
    assert after["status"] == "active" and after["turns"][0]["outcome"] == "strong"
    assert job_status(document_id, "evaluation") == "succeeded"


def test_deleting_the_analysis_still_cancels_an_analysis_job(client, analysed):   # noqa: F811
    from backend.ai.providers.fake import FakeProvider

    headers, document_id = analysed
    app.dependency_overrides[get_analysis_service] = lambda: build_service(FakeProvider())
    try:
        assert client.post(f"{API}/{document_id}/analysis", headers=headers,
                           json={"aspects": ["methodology"]}).status_code == 202
    finally:
        app.dependency_overrides.pop(get_analysis_service, None)
    client.delete(f"{API}/{document_id}/analysis", headers=headers)
    assert job_status(document_id, "analysis") == "cancelled"


# --- L2: an open session uses its own question snapshot -----------------------------------------------------


def force_selection(document_id, ranked_ids):
    """Simulate a reselection outcome on the current set (the real fenced write, without the CSP)."""
    from backend.modules.viva_questions import repository as question_repository
    with SessionLocal() as db:
        set_id = question_repository.current_set(db, document_id).id
    question_repository.reselect(set_id, ranked_ids, [], [], {"status": "optimal"})
    return set_id


def all_candidate_ids(document_id):
    from backend.modules.viva_questions.models import QuestionCandidate, QuestionSet
    with SessionLocal() as db:
        return list(db.scalars(select(QuestionCandidate.id).join(QuestionSet, QuestionSet.id == QuestionCandidate.set_id)
                               .where(QuestionSet.document_id == document_id, QuestionSet.status == "succeeded")))


def test_the_snapshot_is_stored_at_creation(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    selected = [q["question_id"] for q in view(client, headers, document_id)["questions"]]
    with SessionLocal() as db:
        assert db.get(VivaSession, session["session_id"]).config["question_ids"] == selected


def test_a_question_deselected_after_it_was_asked_is_still_evaluated(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    asked = session["current_turn"]["question_id"]
    answer(client, headers, document_id, session)
    force_selection(document_id, [i for i in all_candidate_ids(document_id) if i != asked])   # asked one dropped
    fake.queue(evaluation("strong"))
    run(service)
    after = state(client, headers, document_id, session["session_id"])
    assert after["turns"][0]["evaluation_status"] == "evaluated" and after["turns"][0]["outcome"] == "strong"
    assert len(fake.requests) == 1 and not any("skipped" in n for n in after["notices"])


def test_reselection_never_changes_an_open_session_questions_or_report(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id, max_turns=3)
    with SessionLocal() as db:
        snapshot = set(db.get(VivaSession, session["session_id"]).config["question_ids"])
    answer(client, headers, document_id, session)
    fake.queue(evaluation("partial", points=()))
    run(service)
    report_url = f"{API}/{document_id}/viva/sessions/{session['session_id']}/report"
    report_before = client.get(report_url, headers=headers).json()
    outside = [i for i in all_candidate_ids(document_id) if i not in snapshot]
    assert outside                                                # the fixture has an unselected duplicate
    force_selection(document_id, outside)                         # now ONLY non-snapshot questions are selected
    assert client.get(report_url, headers=headers).json() == report_before
    for outcome in ("strong", "weak"):
        current = state(client, headers, document_id, session["session_id"])
        if current["status"] != "active":
            break
        answer(client, headers, document_id, current)
        fake.queue(evaluation(outcome))
        run(service)
    asked = {t["question_id"] for t in state(client, headers, document_id, session["session_id"])["turns"]}
    assert asked <= snapshot                                      # never a question outside the snapshot


def test_a_snapshot_never_makes_an_invalid_question_valid_again(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    asked_aspect = session["current_turn"]["aspect"]
    other_aspect = "results" if asked_aspect == "methodology" else "methodology"
    other = VIVA.facts["result"] if other_aspect == "results" else VIVA.facts["design"]
    page = page_of(document_id, other)
    with SessionLocal() as db, db.begin():                        # invalidate the OTHER snapshot question
        row = db.scalar(select(DocumentPage).where(DocumentPage.document_id == document_id,
                                                   DocumentPage.page_number == page))
        row.native_text = row.native_text.replace(other, other.upper())
    answer(client, headers, document_id, session)
    fake.queue(evaluation("strong"))
    run(service)
    after = state(client, headers, document_id, session["session_id"])
    assert all(t["aspect"] != other_aspect for t in after["turns"])          # the invalid one is never asked
    assert any("can no longer be asked" in n for n in after["notices"])


def test_a_session_on_a_superseded_set_keeps_working(client, viva):
    from backend.tests.test_viva_questions import generate as generate_questions

    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    old_set = session["set_id"]
    new_set = generate_questions(client, headers, document_id, fake, service)
    assert new_set != old_set
    assert client.get(f"{API}/{document_id}/questions/sets/{old_set}", headers=headers).json()["status"] == "superseded"
    fake.requests.clear()
    answer(client, headers, document_id, session)
    fake.queue(evaluation("strong"))
    run(service)
    after = state(client, headers, document_id, session["session_id"])
    assert after["turns"][0]["outcome"] == "strong" and after["set_id"] == old_set
    report = client.get(f"{API}/{document_id}/viva/sessions/{session['session_id']}/report", headers=headers).json()
    assert report["report"]["answers_evaluated"] == 1
