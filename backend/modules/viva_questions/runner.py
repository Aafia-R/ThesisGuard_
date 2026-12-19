"""
The questions job (kind 'questions') on the shared worker: same claim, lease,
heartbeat, owner-token fencing, cooperative shutdown and reclaim limit.

  for each aspect not yet done (a resumed job never sends an aspect twice):
    stop?  -> hand the job back       lease lost? -> stop, save nothing
    context (current analysis items, their re-checked thesis excerpts,
             ranked verified literature), shrunk until the exact prompt fits
    AIService.run_task('viva_questions.<aspect>')   (policy, consent, T1,
             usage, envelope, context guard, grounding)
    rules (no definition questions, '?' required, a located thesis quote)
    save_aspect (fenced)
  then: CSP selection over the stored candidates (validity re-checked; the
  lease is renewed and kept alive by a heartbeat meanwhile) and complete_set
  (fenced).
Only codes and counts are logged.
"""

import logging
from datetime import timedelta

from sqlalchemy import select

from backend.ai.errors import AIError
from backend.ai.service import Actor
from backend.database.connection import SessionLocal
from backend.modules.documents.models import ThesisDocument
from backend.modules.evidence.spans import quote_sha256
from backend.modules.literature.models import LiteratureWork
from backend.modules.thesis_analysis import jobs
from backend.modules.thesis_analysis import repository as analysis_repository
from backend.modules.viva_questions import context as question_context
from backend.modules.viva_questions import repository, rules, selection
from backend.modules.viva_questions.repository import PreparedCandidate
from backend.modules.viva_questions.tasks import SPECS, QuestionInput

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
SELECTION_CAP = timedelta(minutes=10)    # heartbeat cap for the selection step (the CSP is node-budgeted)
SELECTION_ERRORS = {"budget_exhausted": "selection_budget_exceeded"}


def heartbeat_budget(service):
    """Worst case of ONE aspect of question generation, from the question tasks' own timeouts and models."""
    return jobs.task_budget(service, [spec.name for spec in SPECS.values()])


def _input(ctx) -> QuestionInput:
    return QuestionInput(findings=ctx.findings, excerpts=ctx.excerpts, works=ctx.works)


def fit(service, task_name: str, ctx) -> tuple[bool, dict]:
    """Drop the lowest-ranked works, then the last excerpts, until the exact prompt fits."""
    trimmed = {"works_trimmed": 0, "excerpts_trimmed": 0}
    while True:
        result = service.fits_context(task_name, _input(ctx))
        if result.fits:
            return True, {**trimmed, "context_estimate_tokens": result.estimated_tokens,
                          "context_limit_tokens": result.limit_tokens}
        if ctx.works:
            ctx.works.pop()
            trimmed["works_trimmed"] += 1
        elif len(ctx.excerpts) > 1:
            ctx.excerpts.pop()
            trimmed["excerpts_trimmed"] += 1
        else:
            return False, trimmed


def _load(document_id: int, aspect: str, use_literature: bool):
    with SessionLocal() as db:
        document = db.get(ThesisDocument, document_id)
        if document is None:
            return None, None, None
        runs = [r for r in analysis_repository.current_runs(db, document) if r.aspect == aspect]
        items = analysis_repository.items_for_runs(db, [r.id for r in runs])
        evidence: dict[int, list] = {}
        for row in analysis_repository.evidence_for_items(db, [i.id for i in items]):
            evidence.setdefault(row.item_id, []).append(row)
        texts = selection.page_texts(db, document_id)
        works = list(db.scalars(select(LiteratureWork).where(LiteratureWork.document_id == document_id)
                                .order_by(LiteratureWork.id))) if use_literature else []
        ctx = question_context.build(document_id, aspect, items, evidence, texts, works, use_literature)
        return document, ctx, texts


def prepare(output_candidates, texts: dict[int, str], document_labels: dict, work_labels: dict, ctx,
            document_id: int, counts: dict | None = None) -> list[PreparedCandidate]:
    label_to_work = {label: work_id for work_id, label in work_labels.items()}
    own_label = document_labels.get(document_id)
    labels = set(document_labels.values()) | set(work_labels.values())     # the labels used in THIS call
    removed_labels = [0]
    prepared = []
    for candidate in output_candidates:
        evidence = []
        for ev in candidate.thesis_evidence:
            text = texts.get(ev.page_number)
            if ev.source != own_label or text is None or ev.end_offset is None or ev.end_offset > len(text):
                evidence = []
                break
            evidence.append((ev.page_number, ev.start_offset, ev.end_offset,
                             quote_sha256(text[ev.start_offset:ev.end_offset])))
        if not evidence:
            continue
        references = []
        for ref in candidate.external_evidence:
            row = ctx.work_rows.get(label_to_work.get(ref.work, ""))
            if row is None:
                references = None
                break
            references.append((row.id, ref.basis, row.metadata_sha256,
                                quote_sha256(ref.quote) if ref.quote else None))
        if references is None:
            continue

        def clean(value: str) -> str:
            """Student-facing text without the prompt's internal source labels (rules.remove_internal_labels)."""
            cleaned, removed = rules.remove_internal_labels(value, labels)
            removed_labels[0] += removed
            return cleaned

        link = candidate.literature_link if references else None
        prepared.append(PreparedCandidate(
            text=clean(candidate.text.strip()), category=candidate.category, difficulty=candidate.difficulty,
            examiner=candidate.examiner, examiner_reasoning=clean(candidate.examiner_reasoning),
            literature_link=clean(link) if link else None,
            expected_answer_points=[clean(point) for point in candidate.expected_answer_points],
            rubric={level: clean(text) for level, text in candidate.rubric.model_dump().items()},
            follow_ups=[text for _, text in rules.askable_follow_ups(clean(f) for f in candidate.follow_ups)],
            evidence=evidence,
            references=references))
    if counts is not None:
        counts["internal_labels_removed"] = removed_labels[0]
    return prepared


def literature_status(use_literature: bool, coverage: dict) -> str:
    """
    Why a question set has (or lacks) literature, for reports only; it changes nothing.
    Supplying works and the model citing one are deliberately separate facts: the task
    never requires a citation, so 'supplied_not_cited' is a model choice, not a failure.
    """
    if not use_literature:
        return "not_requested"
    if not coverage.get("works_usable"):
        return "no_usable_works"                 # nothing verified and non-retracted for this document
    if not coverage.get("works_ranked"):
        return "no_relevant_works"               # usable works, none relevant to this aspect
    if not coverage.get("works_supplied"):
        return "all_trimmed"                     # relevant works, all removed to fit the prompt
    return "cited" if coverage.get("with_literature") else "supplied_not_cited"


def generate_aspect(service, document_id: int, aspect: str, use_literature: bool, still_owner, stopping):
    """Returns (prepared candidates, coverage) or raises Stop."""
    document, ctx, texts = _load(document_id, aspect, use_literature)
    if document is None:
        return None, {"skipped": "document_deleted"}
    coverage = dict(ctx.coverage)
    if not ctx.findings or not ctx.excerpts:
        return [], {**coverage, "skipped": "no_current_analysis_evidence"}
    spec = SPECS[aspect]
    fits, trimmed = fit(service, spec.name, ctx)
    coverage.update(trimmed)
    coverage["works_supplied"] = len(ctx.works)       # the works actually in the prompt (labelled W1..Wn)
    if not fits:
        return [], {**coverage, "error": "context_too_long"}
    if stopping():
        raise Stop("worker_stopped")
    if not still_owner():
        raise Stop("lease_lost")
    try:
        result = service.run_task(spec.name, _input(ctx), actor=Actor(document.user_id))
    except AIError as error:
        return [], {**coverage, "error": error.code.lower()}
    kept, dropped = rules.check(result.output.candidates)
    label_counts: dict = {}
    prepared = prepare(kept, texts, result.document_labels, result.work_labels, ctx, document_id, label_counts)
    coverage.update({
        "candidates_returned": result.grounding.items_kept + result.grounding.items_dropped,
        "dropped_by_grounding": result.grounding.items_dropped,
        "grounding_failures": dict(result.grounding.failures),
        "dropped_by_rules": dict(dropped),
        "candidates_kept": len(prepared),
        "with_literature": sum(1 for p in prepared if p.references),
        "internal_labels_removed": label_counts.get("internal_labels_removed", 0),
    })
    coverage["literature_status"] = literature_status(use_literature, coverage)
    return prepared, coverage


class Stop(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def run_questions_job(*, job_id: int, token: str, lease, interval: float, control, session_factory,
                      service=None) -> bool:
    question_set = repository.set_for_job(job_id, session_factory)
    if question_set is None:
        jobs.finish(job_id, token, "failed", 0, "question_set_missing", session_factory)
        return True
    attempts = repository.start_set(question_set.id, job_id, token, session_factory)
    if attempts is None:
        return True
    if attempts > MAX_ATTEMPTS:
        repository.fail_set(question_set.id, "repeatedly_interrupted", session_factory)
        jobs.finish(job_id, token, "failed", 0, "repeatedly_interrupted", session_factory)
        return True
    if service is None:
        repository.fail_set(question_set.id, "ai_unavailable", session_factory)
        jobs.finish(job_id, token, "failed", 0, "ai_unavailable", session_factory)
        return True

    budget = heartbeat_budget(service)
    done = list(question_set.aspects_done)
    for aspect in question_set.aspects:
        if aspect in done:
            continue
        if control.stopping():
            repository.requeue_set(question_set.id, session_factory)
            jobs.release(job_id, token, session_factory)
            return True
        if not jobs.renew(job_id, token, lease, session_factory):
            return True
        try:
            with jobs.Heartbeat(job_id, token, lease, interval, budget, session_factory) as heartbeat:
                control.set_heartbeat(heartbeat)
                prepared, coverage = generate_aspect(service, question_set.document_id, aspect,
                                                     bool(question_set.use_literature), heartbeat.still_owner,
                                                     control.stopping)
        except Stop as stop:
            control.set_heartbeat(None)
            if stop.reason == "worker_stopped":
                repository.requeue_set(question_set.id, session_factory)
                jobs.release(job_id, token, session_factory)
            return True
        except Exception as error:
            control.set_heartbeat(None)
            prepared, coverage = [], {"error": "internal_error"}
            logger.error("Questions job %s aspect %s crashed (%s).", job_id, aspect, type(error).__name__)
        control.set_heartbeat(None)
        if prepared is None:                                    # document deleted
            return True
        if not repository.save_aspect(set_id=question_set.id, job_id=job_id, token=token, aspect=aspect,
                                      candidates=prepared, coverage=coverage, session_factory=session_factory):
            logger.info("Questions job %s: aspect %s discarded (ownership lost).", job_id, aspect)
            return True
        logger.info("Questions job %s aspect %s: %s candidate(s).", job_id, aspect, len(prepared))

    # The selection runs under the job's lease protection: renewed first, then
    # kept alive by a heartbeat, so a long (budget-bounded) search can never
    # let the lease expire and waste the stored, already-paid-for candidates.
    if not jobs.renew(job_id, token, lease, session_factory):
        return True
    with jobs.Heartbeat(job_id, token, lease, interval, SELECTION_CAP, session_factory) as heartbeat:
        control.set_heartbeat(heartbeat)
        with SessionLocal() as db:
            fresh = db.get(type(question_set), question_set.id)
            document = db.get(ThesisDocument, fresh.document_id) if fresh else None
            if fresh is None or document is None:
                control.set_heartbeat(None)
                return True
            if fresh.content_fingerprint != document.content_fingerprint:
                error = "content_changed"
            else:
                choice = selection.choose(db, fresh, document)
                error = None if choice.ranked_ids else SELECTION_ERRORS.get(choice.objective.get("status"),
                                                                            "no_valid_question")
    control.set_heartbeat(None)
    if heartbeat.lost.is_set():                                 # fencing would refuse the write anyway
        return True
    if error:                                                   # the previous current set stays current
        repository.fail_set(question_set.id, error, session_factory, job_id=job_id, token=token)
        jobs.finish(job_id, token, "failed", len(question_set.aspects), error, session_factory)
        logger.info("Questions job %s failed: %s.", job_id, error)
        return True
    if not repository.complete_set(set_id=question_set.id, job_id=job_id, token=token, ranked_ids=choice.ranked_ids,
                                   relaxed=choice.relaxed, notices=choice.notices, objective=choice.objective,
                                   session_factory=session_factory):
        return True
    jobs.finish(job_id, token, "succeeded", len(question_set.aspects), None, session_factory)
    logger.info("Questions job %s: %s question(s) selected.", job_id, len(choice.ranked_ids))
    return True


jobs.register_kind("questions", run_questions_job)
