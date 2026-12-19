"""
L4: retention for viva questions, sessions, answers and feedback
(backend/modules/viva/retention.py, run by ai_governance/maintenance.py).

Every policy is tested at its EXACT boundary: a row whose timestamp is
exactly `retention` old is kept ("older than" is strict); one second later it
is handled. Steps run in their own BEGIN IMMEDIATE transaction like the
maintenance runner's batches, and a second run changes nothing (idempotent).
"""

from datetime import timedelta

from sqlalchemy import select, text

from backend.database.connection import ImmediateSessionLocal, SessionLocal
from backend.modules.ai_governance import maintenance
from backend.modules.thesis_analysis.models import AnalysisJob
from backend.modules.viva import retention
from backend.modules.viva.models import VivaSession, VivaTurn
from backend.modules.viva_questions.models import (
    QuestionCandidate, QuestionEvidence, QuestionReference, QuestionSet)
from backend.tests.test_literature import analysed, sources  # noqa: F401
from backend.tests.test_viva import API, answer, evaluation, run, start, state, viva  # noqa: F401
from backend.tests.test_viva_questions import candidates, generate, questions_ai  # noqa: F401

SECOND = timedelta(seconds=1)
SECRET = "I would replicate with a crossover design, said marmosetword."


def step(function, now):
    session = ImmediateSessionLocal()
    try:
        with session.begin():
            return function(session, now, 500)
    finally:
        session.close()


def get(model, row_id):
    with SessionLocal() as db:
        return db.get(model, row_id)


def turns_of(session_id):
    with SessionLocal() as db:
        return list(db.scalars(select(VivaTurn).where(VivaTurn.session_id == session_id).order_by(VivaTurn.position)))


# --- 1. Abandoned open sessions ------------------------------------------------------------------------------


def test_an_open_session_is_ended_exactly_after_30_days_without_activity(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session)                       # evaluating, job queued
    sid = session["session_id"]
    idle_since = get(VivaSession, sid).updated_at

    step(retention.end_abandoned_sessions, idle_since + retention.ABANDONED_AFTER)
    assert get(VivaSession, sid).status == "evaluating"                 # exactly 30 days: kept

    now = idle_since + retention.ABANDONED_AFTER + SECOND
    step(retention.end_abandoned_sessions, now)
    ended = get(VivaSession, sid)
    assert (ended.status, ended.finished_at, ended.notices[-1]) == ("ended_by_student", now, retention.ABANDONED_NOTICE)
    turn = turns_of(sid)[0]
    assert (turn.evaluation_status, turn.error_code) == ("failed", "session_abandoned")
    with SessionLocal() as db:
        assert db.get(AnalysisJob, turn.job_id).status == "cancelled"
    assert step(retention.end_abandoned_sessions, now) == 0              # idempotent
    assert get(VivaSession, sid).notices.count(retention.ABANDONED_NOTICE) == 1
    run(service)
    assert fake.requests == []                                           # the cancelled evaluation never runs


def test_a_recently_active_session_is_not_ended(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    created = get(VivaSession, session["session_id"]).updated_at
    answer(client, headers, document_id, session)
    fake.queue(evaluation("strong"))
    run(service)
    active_since = get(VivaSession, session["session_id"]).updated_at
    assert active_since >= created
    step(retention.end_abandoned_sessions, active_since + retention.ABANDONED_AFTER)
    assert get(VivaSession, session["session_id"]).status == "active"


# --- 2. Answer minimisation ------------------------------------------------------------------------------------


def test_answers_and_their_feedback_are_minimised_after_90_days(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session, SECRET)
    fake.queue(evaluation("partial", points=(1,), feedback="You said marmosetword but missed the control group."))
    run(service)
    turn = turns_of(session["session_id"])[0]
    answered = turn.answered_at

    step(retention.minimise_old_answers, answered + retention.ANSWER_RETENTION)
    assert turns_of(session["session_id"])[0].answer_text == SECRET      # exactly 90 days: kept

    now = answered + retention.ANSWER_RETENTION + SECOND
    step(retention.minimise_old_answers, now)
    minimised = turns_of(session["session_id"])[0]
    assert minimised.answer_text == retention.ANSWER_MARKER == "[removed after 90 days]"
    assert minimised.feedback == retention.ANSWER_MARKER                  # feedback may quote the answer
    assert (minimised.outcome, minimised.addressed_points, minimised.mastery_after) == \
        (turn.outcome, turn.addressed_points, turn.mastery_after)         # progress history kept
    assert step(retention.minimise_old_answers, now) == 0                 # idempotent

    # the original words survive NOWHERE in the database
    with SessionLocal() as db:
        for table in ("viva_turns", "viva_sessions", "ai_call_records", "analysis_jobs", "question_candidates"):
            columns = [row[1] for row in db.execute(text(f"PRAGMA table_info({table})"))]
            for column in columns:
                found = db.execute(text(f"SELECT COUNT(*) FROM {table} WHERE CAST({column} AS TEXT) LIKE :w"),
                                   {"w": "%marmosetword%"}).scalar()
                assert found == 0, (table, column)
    shown = state(client, headers, document_id, session["session_id"])["turns"][0]
    assert (shown["answer"], shown["feedback"]) == (retention.ANSWER_MARKER, retention.ANSWER_MARKER)
    report = client.get(f"{API}/{document_id}/viva/sessions/{session['session_id']}/report", headers=headers)
    assert report.status_code == 200 and report.json()["report"]["answers_evaluated"] == 1


def test_an_answer_under_evaluation_is_never_minimised_until_its_session_ends(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session, SECRET)                 # queued, never evaluated
    turn = turns_of(session["session_id"])[0]
    later = turn.answered_at + timedelta(days=200)
    step(retention.minimise_old_answers, later)
    assert turns_of(session["session_id"])[0].answer_text == SECRET       # an evaluation is pending: untouched
    step(retention.end_abandoned_sessions, later)                         # the maintenance ORDER ends it first...
    step(retention.minimise_old_answers, later)
    assert turns_of(session["session_id"])[0].answer_text == retention.ANSWER_MARKER   # ...then it is minimised


# --- 3. Finished sessions ------------------------------------------------------------------------------------


def test_finished_sessions_are_purged_after_180_days_with_their_turns(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    answer(client, headers, document_id, session)
    fake.queue(evaluation("strong"))
    run(service)
    client.post(f"{API}/{document_id}/viva/sessions/{session['session_id']}/end", headers=headers)
    finished = get(VivaSession, session["session_id"]).finished_at

    step(retention.purge_finished_sessions, finished + retention.SESSION_RETENTION)
    assert get(VivaSession, session["session_id"]) is not None            # exactly 180 days: kept

    now = finished + retention.SESSION_RETENTION + SECOND
    step(retention.purge_finished_sessions, now)
    assert get(VivaSession, session["session_id"]) is None and turns_of(session["session_id"]) == []
    assert client.get(f"{API}/{document_id}/viva/sessions/{session['session_id']}",
                      headers=headers).status_code == 404
    assert step(retention.purge_finished_sessions, now) == 0              # idempotent
    with SessionLocal() as db:                                            # the current question set is kept
        assert db.get(QuestionSet, session["set_id"]).status == "succeeded"


def test_open_sessions_are_never_purged(client, viva):
    headers, document_id, fake, service = viva
    session = start(client, headers, document_id)
    created = get(VivaSession, session["session_id"]).created_at
    step(retention.purge_finished_sessions, created + timedelta(days=1000))
    assert get(VivaSession, session["session_id"]) is not None


# --- 4. Question sets --------------------------------------------------------------------------------------------


def test_unused_old_sets_are_purged_but_sets_used_by_sessions_live_as_long_as_them(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    used = generate(client, headers, document_id, fake, service)
    session = start(client, headers, document_id)
    client.post(f"{API}/{document_id}/viva/sessions/{session['session_id']}/end", headers=headers)
    unused = generate(client, headers, document_id, fake, service)        # supersedes `used`
    current = generate(client, headers, document_id, fake, service)       # supersedes `unused`
    with SessionLocal() as db:
        assert (db.get(QuestionSet, used).status, db.get(QuestionSet, unused).status) == ("superseded", "superseded")
        unused_candidates = list(db.scalars(select(QuestionCandidate.id).where(QuestionCandidate.set_id == unused)))
    unused_finished = get(QuestionSet, unused).finished_at

    step(retention.purge_unused_question_sets, unused_finished + retention.UNUSED_SET_RETENTION)
    assert get(QuestionSet, unused) is not None                           # exactly 30 days: kept

    now = unused_finished + retention.UNUSED_SET_RETENTION + SECOND
    step(retention.purge_unused_question_sets, now)
    assert get(QuestionSet, unused) is None                               # unused: gone, with everything below it
    with SessionLocal() as db:
        for model, column in ((QuestionCandidate, QuestionCandidate.set_id),):
            assert db.scalar(select(model).where(column == unused)) is None
        assert db.scalar(select(QuestionEvidence).where(QuestionEvidence.candidate_id.in_(unused_candidates))) is None
        assert db.scalar(select(QuestionReference).where(QuestionReference.candidate_id.in_(unused_candidates))) is None
    assert get(QuestionSet, used) is not None                             # used by a retained session: kept
    assert get(QuestionSet, current) is not None                          # the current set: never purged

    # once the session itself expires, the next run frees its set too (sessions are purged FIRST)
    far = get(VivaSession, session["session_id"]).finished_at + retention.SESSION_RETENTION + SECOND
    step(retention.purge_finished_sessions, far)
    step(retention.purge_unused_question_sets, far)
    assert get(QuestionSet, used) is None and get(QuestionSet, current) is not None
    assert step(retention.purge_unused_question_sets, far) == 0           # idempotent


def test_failed_sets_are_purged_after_30_days_and_the_current_set_never_is(client, questions_ai):
    headers, document_id, fake, service = questions_ai
    current = generate(client, headers, document_id, fake, service)
    fake.queue(candidates())
    fake.queue(candidates())
    failed = client.post(f"{API}/{document_id}/questions", headers=headers).json()["set_id"]
    run(service)
    assert get(QuestionSet, failed).status == "failed"
    finished = get(QuestionSet, failed).finished_at
    step(retention.purge_unused_question_sets, finished + retention.UNUSED_SET_RETENTION)
    assert get(QuestionSet, failed) is not None
    step(retention.purge_unused_question_sets, finished + retention.UNUSED_SET_RETENTION + SECOND)
    assert get(QuestionSet, failed) is None
    step(retention.purge_unused_question_sets, finished + timedelta(days=5000))
    assert get(QuestionSet, current).status == "succeeded"


# --- The maintenance wiring -------------------------------------------------------------------------------------


def test_the_viva_steps_run_last_and_in_the_safe_order():
    names = [name for name, _ in maintenance._steps(None, lambda: None, None)]
    assert names[-4:] == ["end_abandoned_viva_sessions", "minimise_old_viva_answers",
                          "purge_finished_viva_sessions", "purge_unused_question_sets"]
    assert names.index("purge_expired_literature") < names.index("purge_unused_question_sets")
