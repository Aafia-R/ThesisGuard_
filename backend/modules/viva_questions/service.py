"""
Owner-only viva question operations (routes resolve ownership first).

Starting a set requires AI to be enabled, a current analysis, and a policy
pre-check for purpose 'viva_preparation' (consent, profile, destination);
T1 checks again before every model attempt. Reading re-checks every quote
and cited work against the current thesis and literature.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.ai.errors import AIDisabledError
from backend.ai.usage_gate import raise_for_decision
from backend.modules.documents.models import ThesisDocument
from backend.modules.thesis_analysis import repository as analysis_repository
from backend.modules.thesis_analysis.aspects import NOT_ASSESSED
from backend.modules.viva_questions import repository, runner, selection, validity  # noqa: F401 (registers kind)
from backend.modules.viva_questions.csp import CSPConfig
from backend.modules.viva_questions.models import QuestionSet
from backend.modules.viva_questions.schemas import (
    ExternalReference, QuestionSetView, QuestionsView, QuestionView, ThesisQuote)
from backend.modules.viva_questions.tasks import SPECS
from backend.shared.data_classification import DataClass
from backend.shared.exceptions import AppException

CSP_DEFAULTS = CSPConfig()


def analysed_aspects(db: Session, document: ThesisDocument) -> list[str]:
    if not document.content_fingerprint:
        return []
    runs = analysis_repository.current_runs(db, document)
    items = analysis_repository.items_for_runs(db, [run.id for run in runs])
    return sorted({item.aspect for item in items if item.status not in ("missing", NOT_ASSESSED)})


def start_questions(db: Session, document: ThesisDocument, aspects: list[str] | None, use_literature: bool,
                    ai_service) -> int:
    if not ai_service.config.enabled:
        raise AIDisabledError()
    available = analysed_aspects(db, document)
    selected = [a for a in dict.fromkeys(aspects or SPECS) if a in available]
    if not selected:
        raise AppException("ANALYSIS_REQUIRED",
                           "Analyse the thesis first: questions are drafted from the current analysis.", 409)
    destinations = {ai_service.resolve_model(SPECS[a].name).destination for a in selected}
    for destination in sorted(destinations):
        raise_for_decision(ai_service.policy.authorize(
            destination=destination, data_class=DataClass.CONFIDENTIAL, purpose="viva_preparation",
            user_id=document.user_id))
    set_id, _ = repository.create_set(document_id=document.id, aspects=selected, use_literature=use_literature,
                                      content_fingerprint=document.content_fingerprint,
                                      csp_config=CSP_DEFAULTS.as_dict())
    return set_id


def _set_view(question_set: QuestionSet, document: ThesisDocument) -> QuestionSetView:
    return QuestionSetView(
        set_id=question_set.id, job_id=question_set.job_id, status=question_set.status,
        aspects=list(question_set.aspects), aspects_done=list(question_set.aspects_done),
        use_literature=bool(question_set.use_literature),
        current_content=question_set.content_fingerprint == document.content_fingerprint,
        csp=dict(question_set.csp_config), relaxed=list(question_set.relaxed), notices=list(question_set.notices),
        coverage=dict(question_set.coverage), selected_count=question_set.selected_count,
        attempts=question_set.attempts, error_code=question_set.error_code, created_at=question_set.created_at,
        finished_at=question_set.finished_at)


def _owned_set(db: Session, document: ThesisDocument, set_id: int) -> QuestionSet:
    question_set = db.scalar(select(QuestionSet).where(QuestionSet.id == set_id,
                                                       QuestionSet.document_id == document.id))
    if question_set is None:
        raise AppException("QUESTION_SET_NOT_FOUND", "Question set not found.", 404)
    return question_set


def set_view(db: Session, document: ThesisDocument, set_id: int) -> QuestionSetView:
    return _set_view(_owned_set(db, document, set_id), document)


def question_views(db: Session, document: ThesisDocument, question_set: QuestionSet,
                   include_candidates: bool) -> list[QuestionView]:
    texts, works = selection.page_texts(db, document.id), selection.works_by_id(db, document.id)
    current = question_set.content_fingerprint == document.content_fingerprint
    views = []
    for entry in repository.load_candidates(db, question_set.id, only_selected=not include_candidates):
        c = entry.candidate
        found = validity.problems(entry.evidence, entry.references, texts, works, current)
        quotes = []
        for ev in entry.evidence:
            text = texts.get(ev.page_number)
            ok = "thesis_quote_changed" not in found and text is not None
            quotes.append(ThesisQuote(page_number=ev.page_number,
                                      quote=text[ev.start_offset:ev.end_offset] if ok else None))
        references = []
        for ref in entry.references:
            work = works.get(ref.work_id) if ref.work_id is not None else None
            references.append(ExternalReference(
                work_id=ref.work_id, title=work.title if work else None, doi=work.doi if work else None,
                basis=ref.basis, verification=work.verification if work else None,
                retracted=bool(work.retracted) if work else None))
        views.append(QuestionView(
            question_id=c.id, rank=c.selection_rank, selected=bool(c.selected), aspect=c.aspect,
            category=c.category, difficulty=c.difficulty, examiner=c.examiner, text=c.text,
            thesis_evidence=quotes, external_references=references, examiner_reasoning=c.examiner_reasoning,
            literature_link=c.literature_link, expected_answer_points=list(c.expected_answer_points),
            rubric=dict(c.rubric), follow_ups=list(c.follow_ups), valid=not found, invalid_reasons=found))
    views.sort(key=lambda v: (v.rank is None, v.rank or 0, v.aspect, v.question_id))
    return views


def questions_view(db: Session, document: ThesisDocument, include_candidates: bool = False) -> QuestionsView:
    question_set = repository.current_set(db, document.id)
    if question_set is None:
        return QuestionsView(question_set=None, questions=[])
    return QuestionsView(question_set=_set_view(question_set, document),
                         questions=question_views(db, document, question_set, include_candidates))


SET_CHANGED = AppException(
    "QUESTION_SET_CHANGED", "A new question set was created while your questions were being re-checked, so nothing "
    "was changed. Please review the new set.", 409)


def reselect(db: Session, document: ThesisDocument) -> QuestionsView:
    """
    Re-run the CSP over the current set's stored candidates (no AI): drops
    questions that became invalid. Safeguards:
      * a per-document cooldown, claimed before the search (429);
      * a smaller node budget than question generation; if it is reached the
        current selection is KEPT, never replaced by an unproven one (409);
      * the write re-checks that the set is still current (409);
      * open viva sessions are unaffected: they use their own question
        snapshot (viva/planner.py).
    """
    from backend.config import settings
    question_set = repository.current_set(db, document.id)
    if question_set is None:
        raise AppException("QUESTION_SET_NOT_FOUND", "There is no current question set.", 404)
    try:
        wait = repository.claim_reselect(question_set.id, settings.questions_reselect_cooldown_seconds)
    except repository.SetNoLongerCurrent:
        raise SET_CHANGED from None
    if wait is not None:
        raise AppException("RESELECT_COOLDOWN", f"Your questions were re-checked a moment ago. Please wait about "
                           f"{wait} seconds and try again.", 429, details={"retry_after_seconds": wait},
                           headers={"Retry-After": str(wait)})
    choice = selection.choose(db, question_set, document, node_budget=settings.questions_reselect_node_budget)
    if choice.objective.get("status") in ("budget_reached", "budget_exhausted"):
        raise AppException("RESELECT_TOO_COMPLEX", "Your questions could not be re-checked quickly, so your current "
                           "selection was kept unchanged. Generating a new question set re-selects from scratch.", 409)
    try:
        repository.reselect(question_set.id, choice.ranked_ids, choice.relaxed, choice.notices, choice.objective)
    except repository.SetNoLongerCurrent:
        raise SET_CHANGED from None
    db.expire_all()
    return questions_view(db, document)


def delete_questions(document: ThesisDocument) -> int:
    return repository.delete_content(document.id)
