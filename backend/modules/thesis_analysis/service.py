"""
API-level operations for thesis analysis (owner-only; the routes resolve
ownership first).

Reading never trusts stored text: every quote is re-sliced from the CURRENT
canonical page text and its stored hash re-checked; only analyses built from
the current content fingerprint are shown.
"""

from datetime import datetime, timezone
from functools import lru_cache

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.ai.errors import AIDisabledError
from backend.ai.usage_gate import raise_for_decision
from backend.config import settings
from backend.modules.documents.models import DocumentPage, DocumentSection, ThesisDocument
from backend.modules.documents.structure.spans import find_owner
from backend.modules.evidence.spans import quote_sha256
from backend.modules.retrieval.service import load_index
from backend.modules.thesis_analysis import jobs, repository
from backend.modules.thesis_analysis.aspects import ASPECTS
from backend.modules.thesis_analysis.models import AnalysisJob, AnalysisRun
from backend.modules.thesis_analysis.schemas import (
    AnalysisView,
    AspectView,
    EvidenceView,
    ItemView,
    JobView,
    RunSummary,
)
from backend.shared.data_classification import DataClass
from backend.shared.exceptions import AppException


@lru_cache(maxsize=1)
def _production_service():
    from backend.ai.setup import build_ai_service
    import backend.modules.thesis_analysis.tasks  # noqa: F401  (registers the tasks)
    import backend.modules.viva_questions.tasks  # noqa: F401  (CP10b question tasks)
    import backend.modules.viva.tasks  # noqa: F401  (CP11 answer evaluation)
    return build_ai_service(settings)


def get_analysis_service():
    """FastAPI dependency. With AI disabled nothing is built (no catalog, no credentials)."""
    if not settings.ai_enabled:
        raise AIDisabledError()
    return _production_service()


def start_analysis(db: Session, document: ThesisDocument, aspects: list[str] | None, ai_service) -> AnalysisJob:
    if not ai_service.config.enabled:
        raise AIDisabledError()
    load_index(db, document)                          # 409 if the index is missing or stale
    selected = list(dict.fromkeys(aspects or ASPECTS))

    # Fail fast if the policy would refuse (consent, profile, terms). The
    # final, authoritative check still happens in T1 before every attempt.
    destinations = set()
    for aspect in selected:
        model = ai_service.resolve_model(ASPECTS[aspect].task_name)
        destinations.add(model.destination)
    for destination in sorted(destinations):
        raise_for_decision(ai_service.policy.authorize(
            destination=destination, data_class=DataClass.CONFIDENTIAL,
            purpose="thesis_analysis", user_id=document.user_id))

    return jobs.enqueue(document.id, selected, document.content_fingerprint)


def _summary(run: AnalysisRun) -> RunSummary:
    return RunSummary(aspect=run.aspect, status=run.status, error_code=run.error_code,
                      started_at=run.started_at, finished_at=run.finished_at)


def job_view(db: Session, document: ThesisDocument, job_id: int) -> JobView:
    job = db.scalar(select(AnalysisJob).where(AnalysisJob.id == job_id, AnalysisJob.document_id == document.id))
    if job is None:
        raise AppException("ANALYSIS_JOB_NOT_FOUND", "Analysis job not found.", 404)
    runs = db.scalars(select(AnalysisRun).where(AnalysisRun.job_id == job.id).order_by(AnalysisRun.id))
    lease_expired = (job.status == "running" and job.lease_until is not None
                     and job.lease_until < datetime.now(timezone.utc))
    return JobView(job_id=job.id, status=job.status, aspects=list(job.aspects), aspects_done=job.aspects_done,
                   error_code=job.error_code, created_at=job.created_at, started_at=job.started_at,
                   finished_at=job.finished_at, lease_expired=lease_expired,
                   runs=[_summary(run) for run in runs])


def analysis_view(db: Session, document: ThesisDocument) -> AnalysisView:
    pages = list(db.scalars(select(DocumentPage).where(DocumentPage.document_id == document.id)))
    texts = {page.page_number: page.text for page in pages}
    labels = {page.page_number: page.page_label for page in pages}
    sections = list(db.scalars(select(DocumentSection).where(DocumentSection.document_id == document.id)
                               .order_by(DocumentSection.position)))

    def section_label(page, offset):
        owner = find_owner(sections, page, offset)
        return " ".join(p for p in (owner.numbering, owner.title) if p) if owner else None

    runs = repository.current_runs(db, document) if document.content_fingerprint else []
    items = repository.items_for_runs(db, [run.id for run in runs])
    evidence = repository.evidence_for_items(db, [item.id for item in items])
    by_item = {}
    for ev in evidence:
        located = texts.get(ev.page_number, "")[ev.start_offset:ev.end_offset]
        valid = quote_sha256(located) == ev.quote_sha256
        by_item.setdefault(ev.item_id, []).append(EvidenceView(
            page_number=ev.page_number, page_label=labels.get(ev.page_number),
            start_offset=ev.start_offset, end_offset=ev.end_offset,
            quote=located if valid else None,
            section_label=section_label(ev.page_number, ev.start_offset) if valid else None,
            match=ev.match, role=ev.role, location_valid=valid))
    by_run = {}
    for item in items:
        by_run.setdefault(item.run_id, []).append(ItemView(
            kind=item.kind, statement=item.statement, status=item.status, reasoning=item.reasoning,
            model_confidence=item.model_confidence, evidence=by_item.get(item.id, [])))

    latest_ids = select(func.max(AnalysisRun.id)).where(AnalysisRun.document_id == document.id) \
        .group_by(AnalysisRun.aspect)
    latest = db.scalars(select(AnalysisRun).where(AnalysisRun.id.in_(latest_ids)).order_by(AnalysisRun.aspect))
    return AnalysisView(
        document_id=document.id,
        aspects=[AspectView(
            aspect=run.aspect, label=ASPECTS[run.aspect].label, model_key=run.model_key,
            analysed_at=run.finished_at,
            structure_changed_since=run.structure_fingerprint != document.structure_fingerprint,
            coverage=run.coverage, items=by_run.get(run.id, []),
        ) for run in runs],
        latest_attempts=[_summary(run) for run in latest],
    )


def delete_analysis(document: ThesisDocument) -> int:
    return repository.delete_content(document.id)
