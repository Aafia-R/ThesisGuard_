"""
Owner-only viva operations (routes resolve ownership first).

Starting and answering need AI enabled and pass a policy pre-check for
purpose 'viva_preparation'; T1 checks again before every model attempt.
The first move is chosen by Expectimax from the prior mastery; every later
move after each evaluated answer (runner.py).
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.ai.errors import AIDisabledError
from backend.ai.usage_gate import raise_for_decision
from backend.modules.documents.models import ThesisDocument
from backend.modules.viva import planner, report, repository, runner  # noqa: F401  (registers the job kind)
from backend.modules.viva.models import VivaSession, VivaTurn
from backend.modules.viva.schemas import ReportView, SessionSummary, SessionView, TurnView
from backend.modules.viva.tasks import TASK_NAME
from backend.modules.viva_questions import repository as question_repository
from backend.modules.viva_questions.models import QuestionCandidate, QuestionSet
from backend.shared.data_classification import DataClass
from backend.shared.exceptions import AppException


def _precheck(ai_service, document: ThesisDocument) -> None:
    if not ai_service.config.enabled:
        raise AIDisabledError()
    destination = ai_service.resolve_model(TASK_NAME).destination
    raise_for_decision(ai_service.policy.authorize(destination=destination, data_class=DataClass.CONFIDENTIAL,
                                                   purpose="viva_preparation", user_id=document.user_id))


def start_session(db: Session, document: ThesisDocument, max_turns: int, ai_service) -> int:
    _precheck(ai_service, document)
    question_set = question_repository.current_set(db, document.id)
    if question_set is None:
        raise AppException("QUESTIONS_REQUIRED", "Generate viva questions first.", 409)
    options = planner.options_now(db, question_set, document)
    if not options.options:
        raise AppException("NO_VALID_QUESTIONS", "None of the selected questions is valid for the current thesis: "
                           "reselect or generate new questions.", 409)
    selected = [c.id for c in sorted(options.candidates.values(), key=lambda c: c.selection_rank)]
    config = planner.default_config(max_turns, question_ids=selected)          # the session's snapshot
    params, _ = planner.params_of(config)
    mastery = {option.aspect: params.p_init for option in options.options}
    decision = planner.next_move(config, mastery, {}, [], options.options)
    first = planner.turn_fields(decision, options.candidates, [])
    return repository.create_session(document_id=document.id, set_id=question_set.id,
                                     content_fingerprint=document.content_fingerprint, config=config,
                                     mastery=mastery, first_turn=first)


def _owned(db: Session, document: ThesisDocument, session_id: int) -> VivaSession:
    viva = db.scalar(select(VivaSession).where(VivaSession.id == session_id, VivaSession.document_id == document.id))
    if viva is None:
        raise AppException("VIVA_SESSION_NOT_FOUND", "Viva session not found.", 404)
    return viva


def _turn_view(turn: VivaTurn) -> TurnView:
    return TurnView(
        turn_id=turn.id, position=turn.position, kind=turn.kind, question_id=turn.candidate_id, aspect=turn.aspect,
        examiner=turn.examiner, prompt=turn.prompt_text, why_chosen=dict(turn.decision), answer=turn.answer_text,
        evaluation_status=turn.evaluation_status, outcome=turn.outcome,
        addressed_points=list(turn.addressed_points) if turn.addressed_points is not None else None,
        feedback=turn.feedback,
        acknowledged_limitation=bool(turn.acknowledged_limitation) if turn.acknowledged_limitation is not None
        else None,
        mastery_before=turn.mastery_before, mastery_after=turn.mastery_after, error_code=turn.error_code)


def session_view(db: Session, document: ThesisDocument, session_id: int) -> SessionView:
    viva = _owned(db, document, session_id)
    turns = [_turn_view(t) for t in repository.turns_of(db, viva.id)]
    open_turn = turns[-1] if turns and viva.status in ("active", "evaluating") else None
    return SessionView(session_id=viva.id, set_id=viva.set_id, status=viva.status, current_turn=open_turn,
                       turns=turns, mastery={k: round(v, 4) for k, v in viva.mastery.items()},
                       turns_used=viva.turns_used, max_turns=viva.config["max_turns"], notices=list(viva.notices),
                       created_at=viva.created_at, finished_at=viva.finished_at)


def list_sessions(db: Session, document: ThesisDocument) -> list[SessionSummary]:
    return [SessionSummary(session_id=v.id, status=v.status, turns_used=v.turns_used, created_at=v.created_at,
                           finished_at=v.finished_at)
            for v in db.scalars(select(VivaSession).where(VivaSession.document_id == document.id)
                                .order_by(VivaSession.id.desc()))]


def answer(db: Session, document: ThesisDocument, session_id: int, turn_id: int, text: str, ai_service) -> None:
    viva = _owned(db, document, session_id)
    _precheck(ai_service, document)
    cleaned = text.strip()
    if not cleaned:
        raise AppException("VIVA_ANSWER_EMPTY", "The answer is empty.", 422)
    repository.submit_answer(viva_id=viva.id, turn_id=turn_id, answer=cleaned)


def end_session(db: Session, document: ThesisDocument, session_id: int) -> None:
    repository.end_session(_owned(db, document, session_id).id)


def report_view(db: Session, document: ThesisDocument, session_id: int) -> ReportView:
    viva = _owned(db, document, session_id)
    turns = repository.turns_of(db, viva.id)
    question_set = db.get(QuestionSet, viva.set_id)
    snapshot = planner.snapshot_of(viva.config)
    query = select(QuestionCandidate).where(QuestionCandidate.set_id == question_set.id)
    query = query.where(QuestionCandidate.selected == 1) if snapshot is None else \
        query.where(QuestionCandidate.id.in_(snapshot or [-1]))
    selected = list(db.scalars(query))                    # the session's own questions, never today's flags
    aspects = sorted({c.aspect for c in selected} | set(viva.mastery))
    points = {c.id: list(c.expected_answer_points) for c in selected}
    return ReportView(session_id=viva.id, status=viva.status,
                      report=report.build(viva.config, viva.mastery, viva.observations, aspects, turns, points))


def delete_all(document: ThesisDocument) -> int:
    return repository.delete_content(document.id)
