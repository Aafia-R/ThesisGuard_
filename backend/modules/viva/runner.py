"""
The evaluation job (kind 'evaluation') on the shared worker: same claim,
lease, heartbeat, owner-token fencing, shutdown hand-back and reclaim limit.

  1. the turn's question is re-checked (validity.py); an invalid question
     is skipped (no AI call, no mastery change)
  2. fit_evaluation (CP14): thesis excerpts are dropped from the end until the
     exact prompt fits the model's context; the answer itself is never cut.
     If even no excerpt fits, the turn fails as 'answer_too_long' with no
     model call, and the student can shorten the answer and resubmit. Then
     AIService.run_task('viva.evaluate_answer')  (purpose viva_preparation)
  3. deterministic post-processing: addressed-point indices checked; an
     honestly acknowledged limitation never makes the outcome 'weak'
  4. BKT update of the turn's aspect
  5. Expectimax chooses the next move among the valid CSP-selected
     questions and stored follow-ups (or the session completes)
  6. 3-5 saved together, fenced, in one transaction
A failed evaluation keeps the answer and lets the student submit again.
Only ids and codes are logged; never questions, answers or feedback.
"""

import logging

from sqlalchemy import select

from backend.ai.errors import AIError
from backend.ai.service import Actor
from backend.database.connection import SessionLocal
from backend.modules.documents.models import ThesisDocument
from backend.modules.thesis_analysis import jobs
from backend.modules.viva import bkt, planner, repository
from backend.modules.viva.non_answers import NON_ANSWER_FEEDBACK, is_non_answer
from backend.modules.viva.models import VivaSession
from backend.modules.viva.tasks import TASK_NAME, EvaluationInput
from backend.modules.viva_questions import context as question_context
from backend.modules.viva_questions import selection, validity
from backend.modules.viva_questions.models import QuestionCandidate, QuestionEvidence, QuestionReference, QuestionSet
from backend.shared.data_classification import ClassifiedText

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3


class Stop(Exception):
    pass


class AnswerTooLong(Exception):
    """Even without any thesis excerpt the evaluation prompt does not fit the model's context."""


def heartbeat_budget(service):
    """Worst case of ONE evaluation, from the evaluation task's own timeout and (possibly overridden) model."""
    return jobs.task_budget(service, [TASK_NAME])


def fit_evaluation(service, candidate, turn, excerpts, answer: str) -> tuple[EvaluationInput | None, int]:
    """
    CP14: drop thesis excerpts from the END until the exact prompt fits
    (AIService.fits_context: the same conservative estimate as the
    pre-request guard; offline, nothing sent or recorded). The excerpts are
    context only. The question, expected points, rubric and the student's
    answer are NEVER trimmed: assessing a shortened answer would be unfair.
    Returns (input, excerpts dropped), or (None, ...) if even no excerpt fits.
    """
    kept = list(excerpts)
    while True:
        task_input = evaluation_input(candidate, turn, kept, answer)
        if service.fits_context(TASK_NAME, task_input).fits:
            return task_input, len(excerpts) - len(kept)
        if not kept:
            return None, len(excerpts)
        kept.pop()


def _prepare(turn_id: int):
    """Everything the evaluation needs, read in one session (no AI)."""
    from backend.modules.viva.models import VivaTurn
    with SessionLocal() as db:
        turn = db.get(VivaTurn, turn_id)
        viva = db.get(VivaSession, turn.session_id) if turn else None
        if turn is None or viva is None:
            return None
        document = db.get(ThesisDocument, viva.document_id)
        question_set = db.get(QuestionSet, viva.set_id)
        options = planner.options_now(db, question_set, document, planner.snapshot_of(viva.config))
        # The question ASKED in this turn, loaded directly: a later reselection or
        # supersession of the set never prevents evaluating an answer to it.
        candidate = db.get(QuestionCandidate, turn.candidate_id)
        if candidate is not None and candidate.set_id != viva.set_id:
            candidate = None
        evidence = list(db.scalars(select(QuestionEvidence).where(QuestionEvidence.candidate_id == turn.candidate_id)
                                   .order_by(QuestionEvidence.position)))
        references = list(db.scalars(select(QuestionReference).where(
            QuestionReference.candidate_id == turn.candidate_id)))
        texts = selection.page_texts(db, document.id)
        works = selection.works_by_id(db, document.id)
        problems = validity.problems(evidence, references, texts, works,
                                     question_set.content_fingerprint == document.content_fingerprint)
        excerpts, _ = question_context.evidence_excerpts(document.id, texts, evidence)
        turns = repository.turns_of(db, viva.id)
        db.expunge_all()
        return {"turn": turn, "viva": viva, "document": document, "options": options, "candidate": candidate,
                "problems": problems, "excerpts": excerpts, "turns": turns}


def evaluation_input(candidate, turn, excerpts, answer: str) -> EvaluationInput:
    origin = f"question:{candidate.id}"
    question = candidate.text if turn.kind == "question" else \
        f"{candidate.text}\nFollow-up: {turn.prompt_text}"
    rubric = (f"strong: {candidate.rubric['strong']}\nadequate: {candidate.rubric['adequate']}\n"
              f"weak: {candidate.rubric['weak']}")
    return EvaluationInput(
        question=ClassifiedText.confidential(question, origin + "/text"),
        expected_points=[ClassifiedText.confidential(point, f"{origin}/point:{i}")
                         for i, point in enumerate(candidate.expected_answer_points)],
        rubric=ClassifiedText.confidential(rubric, origin + "/rubric"),
        excerpts=excerpts,
        answer=ClassifiedText.personal(answer, f"viva_turn:{turn.id}/answer"))


def post_process(output, points: int) -> dict:
    outcome = output.outcome
    if output.acknowledged_limitation and outcome == "weak":      # honesty is recognised, never penalised
        outcome = "partial"
    addressed = sorted({i for i in output.addressed_points if 0 <= i < points})
    return {"outcome": outcome, "addressed_points": addressed, "feedback": output.feedback.strip()[:600],
            "acknowledged_limitation": 1 if output.acknowledged_limitation else 0}


def conclude(prepared: dict, evaluation: dict | None, *, learn: bool = True) -> tuple[dict, dict, dict | None, list[str]]:
    """BKT update + Expectimax: (mastery, observations, next turn or None, notices)."""
    viva, turn, options = prepared["viva"], prepared["turn"], prepared["options"]
    params, _ = planner.params_of(viva.config)
    mastery = dict(viva.mastery)
    observations = {aspect: dict(counts) for aspect, counts in viva.observations.items()}
    p_before = mastery.get(turn.aspect, params.p_init)
    if evaluation is not None:
        p_after = bkt.update(p_before, evaluation["outcome"], params, learn=learn)
        evaluation.update(mastery_before=p_before, mastery_after=p_after)
        mastery[turn.aspect] = p_after
        counts = observations.setdefault(turn.aspect, {o: 0 for o in bkt.OUTCOMES})
        counts[evaluation["outcome"]] += 1
    turns = prepared["turns"]
    for t in turns:                                                # this turn as the planner will see it
        if t.id == turn.id:
            t.evaluation_status = "evaluated" if evaluation is not None else "skipped_invalid"
            t.outcome = evaluation["outcome"] if evaluation is not None else None
    decision = planner.next_move(viva.config, mastery, observations, turns, options.options)
    notices = []
    if options.invalid:
        notices.append(f"{options.invalid} selected question(s) can no longer be asked: their evidence changed or "
                       "a cited work is no longer usable.")
    if evaluation is None:
        notices.append("A question was skipped because its thesis evidence or cited work changed.")
    next_turn = planner.turn_fields(decision, options.candidates, turns) if decision.move else None
    return mastery, observations, next_turn, notices


def run_evaluation_job(*, job_id: int, token: str, lease, interval: float, control, session_factory,
                       service=None) -> bool:
    turn = repository.turn_for_job(job_id, session_factory)
    if turn is None:
        jobs.finish(job_id, token, "failed", 0, "turn_missing", session_factory)
        return True
    attempts = repository.start_evaluation(turn.id, job_id, token, session_factory)
    if attempts is None:
        return True
    if attempts > MAX_ATTEMPTS or service is None:
        code = "repeatedly_interrupted" if attempts > MAX_ATTEMPTS else "ai_unavailable"
        repository.fail_evaluation(turn.id, code, job_id, token, session_factory)
        jobs.finish(job_id, token, "failed", 0, code, session_factory)
        return True

    prepared = _prepare(turn.id)
    if prepared is None:
        jobs.finish(job_id, token, "failed", 0, "turn_missing", session_factory)
        return True
    evaluation = None
    learn = True
    if not prepared["problems"] and prepared["candidate"] is not None and is_non_answer(prepared["turn"].answer_text):
        # "I don't know", a blank or a two-word reply: weak, decided here without a model call.
        evaluation = {"outcome": "weak", "addressed_points": [], "feedback": NON_ANSWER_FEEDBACK,
                      "acknowledged_limitation": 0}
        learn = False
        logger.info("Evaluation job %s: non-answer, assessed without a model call.", job_id)
    elif not prepared["problems"] and prepared["candidate"] is not None:
        try:
            task_input, dropped = fit_evaluation(service, prepared["candidate"], prepared["turn"],
                                                 prepared["excerpts"], prepared["turn"].answer_text)
            if task_input is None:
                raise AnswerTooLong()
            if dropped:
                logger.info("Evaluation job %s: %s thesis excerpt(s) left out to fit the model's context.",
                            job_id, dropped)
            with jobs.Heartbeat(job_id, token, lease, interval, heartbeat_budget(service),
                                session_factory) as heartbeat:
                control.set_heartbeat(heartbeat)
                if control.stopping():
                    raise Stop()
                if not heartbeat.still_owner():
                    control.set_heartbeat(None)
                    return True
                result = service.run_task(TASK_NAME, task_input, actor=Actor(prepared["document"].user_id))
            control.set_heartbeat(None)
            if heartbeat.lost.is_set():
                return True
        except Stop:
            control.set_heartbeat(None)
            repository.requeue_evaluation(turn.id, session_factory)
            jobs.release(job_id, token, session_factory)
            return True
        except AnswerTooLong:
            # Refused before any model call or usage record; the answer is kept for the student to shorten.
            repository.fail_evaluation(turn.id, "answer_too_long", job_id, token, session_factory)
            jobs.finish(job_id, token, "failed", 0, "answer_too_long", session_factory)
            logger.info("Evaluation job %s failed: answer_too_long (no model call).", job_id)
            return True
        except AIError as error:
            control.set_heartbeat(None)
            code = getattr(error, "code", "ai_error").lower()
            repository.fail_evaluation(turn.id, code, job_id, token, session_factory)
            jobs.finish(job_id, token, "failed", 0, code, session_factory)
            logger.info("Evaluation job %s failed: %s.", job_id, code)
            return True
        evaluation = post_process(result.output, len(prepared["candidate"].expected_answer_points))

    mastery, observations, next_turn, notices = conclude(prepared, evaluation, learn=learn)
    if not repository.save_evaluation(turn_id=turn.id, job_id=job_id, token=token, evaluation=evaluation,
                                      mastery=mastery, observations=observations, next_turn=next_turn,
                                      notices=notices, session_factory=session_factory):
        logger.info("Evaluation job %s: result discarded (cancelled or ownership lost).", job_id)
        return True
    jobs.finish(job_id, token, "succeeded", 1, None, session_factory)
    logger.info("Evaluation job %s: turn %s %s; session %s.", job_id, turn.id,
                "evaluated" if evaluation else "skipped", "continues" if next_turn else "completed")
    return True


jobs.register_kind("evaluation", run_evaluation_job)
