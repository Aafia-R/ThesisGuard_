"""
Analyse ONE aspect of one document:

  load the current retrieval index (409-equivalent failure if stale)
  -> create a run row (minimal metadata, status 'running')
  -> assemble context deterministically (coverage report)
  -> AIService.run_task  (policy, consent, T1, usage, untrusted-data
                          envelope, strict validation, mechanical grounding)
  -> status rules (rules.py)
  -> complete_run: compare-and-set on the content fingerprint, supersede the
     previous content, write items + evidence

Every run write (create, complete, fail) carries the job's owner token and
is FENCED in its database transaction (repository._ownership): a worker that
lost the job (lease expired, reclaimed, or cancelled) can never write a
result. `still_owner` (the heartbeat's view) is checked once more right
before the model is called, so a worker that already knows it lost the job
does not send anything.

Nothing here talks to a provider directly, and nothing is logged except
codes and counts.
"""

import logging
from collections.abc import Callable

from backend.ai.errors import AIError
from backend.ai.service import Actor, AIService
from backend.database.connection import SessionLocal
from backend.modules.documents.models import ThesisDocument
from backend.modules.retrieval.chunking import CHUNKER_VERSION
from backend.modules.retrieval.service import IndexUnavailableError, load_index
from backend.modules.thesis_analysis import repository
from backend.modules.thesis_analysis.aspects import ASPECTS
from backend.modules.thesis_analysis.context import assemble, budget_chars
from backend.modules.thesis_analysis.rules import apply_rules
from backend.modules.thesis_analysis.tasks import TASK_VERSION, AnalysisInput

logger = logging.getLogger(__name__)

SHRINK_FACTOR = 0.85
MAX_SHRINK_STEPS = 12


def fitted_context(service: AIService, index, aspect, budget: int):
    """
    Assemble the aspect's context, shrinking the character budget until the
    EXACT prompt fits the model's context (AIService.fits_context uses the
    same conservative estimate as the pre-request guard in
    backend/ai/context_budget.py). Re-assembling, rather than trimming the
    excerpts, keeps the coverage report exact. Returns the context and its
    fit; the fit can still be False if even an empty context is too large.
    """
    context = assemble(index, aspect, budget)
    result = service.fits_context(aspect.task_name, AnalysisInput(excerpts=context.excerpts))
    steps = 0
    while not result.fits and context.excerpts and steps < MAX_SHRINK_STEPS:
        budget, steps = int(budget * SHRINK_FACTOR), steps + 1
        context = assemble(index, aspect, budget)
        result = service.fits_context(aspect.task_name, AnalysisInput(excerpts=context.excerpts))
    if not result.fits and context.excerpts:               # last resort: nothing would fit
        context = assemble(index, aspect, 0)
        result = service.fits_context(aspect.task_name, AnalysisInput(excerpts=context.excerpts))
    return context, result


def analyse_aspect(service: AIService, document_id: int, aspect_key: str, job_id: int | None = None,
                   owner_token: str | None = None, still_owner: Callable[[], bool] | None = None,
                   stopping: Callable[[], bool] | None = None, session_factory=SessionLocal) -> str:
    """
    Returns 'succeeded', 'discarded', 'failed:<code>' or 'skipped:<reason>'.
    'skipped:cancelled': the owner deleted the analysis (job cancelled);
    'skipped:lease_lost': this worker no longer owns the job;
    'skipped:worker_stopped': the app is shutting down (checked right before
    the model call; the worker then releases the job). Nothing is saved in
    any of these cases.
    """
    aspect = ASPECTS[aspect_key]
    with session_factory() as db:
        document = db.get(ThesisDocument, document_id)
        if document is None:
            return "skipped:document_deleted"
        try:
            index = load_index(db, document)
        except IndexUnavailableError as error:
            return f"skipped:index_{error.details['reason']}"
        user_id = document.user_id

    try:
        run_id = repository.create_run(
            document_id=document_id, job_id=job_id, aspect=aspect.key, task=aspect.task_name,
            task_version=TASK_VERSION, content_fingerprint=index.content_fingerprint,
            structure_fingerprint=index.structure_fingerprint, chunker_version=CHUNKER_VERSION,
            owner_token=owner_token,
        )
    except repository.OwnershipLost as lost:
        return f"skipped:{lost.reason}"
    try:
        spec = service.tasks.get(aspect.task_name)
        model = service.resolve_model(spec.name)
        context, fit = fitted_context(service, index, aspect, budget_chars(model, spec.max_output_tokens))
        coverage = dict(context.coverage)
        coverage.update(context_estimate_tokens=fit.estimated_tokens, context_limit_tokens=fit.limit_tokens)
        if not fit.fits:
            repository.fail_run(run_id, "context_too_long", coverage, owner_token=owner_token)
            return "failed:context_too_long"
        if not context.excerpts:
            repository.fail_run(run_id, "no_context", coverage, owner_token=owner_token)
            return "failed:no_context"
        if stopping is not None and stopping():                # shutting down: send nothing
            repository.fail_run(run_id, "worker_stopped", coverage, owner_token=owner_token)
            return "skipped:worker_stopped"
        if still_owner is not None and not still_owner():      # known lost: send nothing
            repository.fail_run(run_id, "lease_lost", coverage, owner_token=owner_token)
            return "skipped:lease_lost"

        result = service.run_task(aspect.task_name, AnalysisInput(excerpts=context.excerpts),
                                  actor=Actor(user_id))
        items, dropped = apply_rules(result.output.items, index.texts, coverage)
        coverage.update({
            "items_returned": result.grounding.items_kept + result.grounding.items_dropped,
            "items_dropped_by_grounding": result.grounding.items_dropped,
            "grounding_failures": dict(result.grounding.failures),
            "items_dropped_by_rules": dict(dropped),
            "items_kept": len(items),
            "statuses": {status: sum(1 for i in items if i.status == status)
                         for status in sorted({i.status for i in items})},
            "evidence_spans": sum(len(i.evidence) for i in items),
            "semantic_support": "not_evaluated",
        })
        outcome = repository.complete_run(
            document_id=document_id, run_id=run_id, aspect=aspect.key,
            expected_content_fingerprint=index.content_fingerprint, items=items,
            coverage=coverage, provenance=result.provenance, owner_token=owner_token,
        )
        logger.info("Analysis of document %s aspect %s: %s (%s items).",
                    document_id, aspect.key, outcome, len(items))
        return f"skipped:{outcome}" if outcome in ("cancelled", "lease_lost") else outcome
    except AIError as error:
        repository.fail_run(run_id, error.code.lower(), owner_token=owner_token)
        logger.info("Analysis of document %s aspect %s failed: %s.", document_id, aspect.key, error.code)
        return f"failed:{error.code.lower()}"
    except Exception as error:
        repository.fail_run(run_id, "internal_error", owner_token=owner_token)
        logger.error("Analysis of document %s aspect %s crashed (%s).",
                     document_id, aspect.key, type(error).__name__)
        return "failed:internal_error"
