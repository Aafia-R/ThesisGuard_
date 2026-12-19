"""
Literature service: plan (no network), approve-and-enqueue, views, deletion.
All entry points are reached only after the owner check in routes.py.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.modules.literature.usability import is_usable
from backend.modules.documents.models import DocumentPage, ThesisDocument
from backend.modules.literature import repository
from backend.modules.literature import runner  # noqa: F401  (registers the 'literature' job kind)
from backend.modules.literature.models import LiteratureSearch, LiteratureSearchHit, LiteratureWork
from backend.modules.literature.schemas import (
    FoundBy, LiteratureView, PlannedQuery, SearchPlan, SearchView, WorkView)
from backend.modules.literature.terms import TOPIC_WARNING, InvalidSearchTerms, plan_queries, validate_queries
from backend.modules.thesis_analysis import repository as analysis_repository
from backend.modules.thesis_analysis.aspects import NOT_ASSESSED
from backend.shared.exceptions import AppException

ABSTRACT_EXCERPT_CHARS = 300


def _require_current_analysis(db: Session, document: ThesisDocument) -> dict[str, list[str]]:
    runs = analysis_repository.current_runs(db, document) if document.content_fingerprint else []
    items = analysis_repository.items_for_runs(db, [run.id for run in runs])
    statements: dict[str, list[str]] = {}
    for item in items:
        if item.status not in ("missing", NOT_ASSESSED):
            statements.setdefault(item.aspect, []).append(item.statement)
    if not statements:
        raise AppException("ANALYSIS_REQUIRED",
                           "Analyse the thesis first: search terms are planned from the current analysis.", 409)
    return statements


def _page_texts(db: Session, document: ThesisDocument) -> list[str]:
    return [page.text for page in db.scalars(select(DocumentPage).where(DocumentPage.document_id == document.id))]


def plan(db: Session, document: ThesisDocument) -> SearchPlan:
    statements = _require_current_analysis(db, document)
    planned = plan_queries(statements, _page_texts(db, document))
    return SearchPlan(queries=[PlannedQuery(**query) for query in planned], sources=["openalex", "crossref"],
                      warning=TOPIC_WARNING)


def start_search(db: Session, document: ThesisDocument, queries: list[str], sources: list[str]) -> int:
    from backend.config import settings
    if not settings.literature_search_enabled:
        raise AppException("LITERATURE_SEARCH_DISABLED", "Literature search is disabled on this server.", 503)
    _require_current_analysis(db, document)
    try:
        approved = validate_queries(queries, _page_texts(db, document))
    except InvalidSearchTerms as invalid:
        raise AppException(invalid.code, str(invalid), 422) from None
    search_id, _ = repository.create_search(document_id=document.id, queries=approved,
                                            sources=list(dict.fromkeys(sources)),
                                            content_fingerprint=document.content_fingerprint)
    return search_id


def _search_view(search: LiteratureSearch) -> SearchView:
    return SearchView(search_id=search.id, job_id=search.job_id, status=search.status, queries=list(search.queries),
                      sources=list(search.sources), works_found=search.works_found,
                      requests_made=search.requests_made, attempts=search.attempts, error_code=search.error_code,
                      approved_at=search.approved_at, finished_at=search.finished_at)


def search_view(db: Session, document: ThesisDocument, search_id: int) -> SearchView:
    search = db.scalar(select(LiteratureSearch).where(LiteratureSearch.id == search_id,
                                                      LiteratureSearch.document_id == document.id))
    if search is None:
        raise AppException("LITERATURE_SEARCH_NOT_FOUND", "Literature search not found.", 404)
    return _search_view(search)


def literature_view(db: Session, document: ThesisDocument) -> LiteratureView:
    searches = db.scalars(select(LiteratureSearch).where(LiteratureSearch.document_id == document.id)
                          .order_by(LiteratureSearch.id))
    works = list(db.scalars(select(LiteratureWork).where(LiteratureWork.document_id == document.id)
                            .order_by(LiteratureWork.id)))
    hits: dict[int, list[FoundBy]] = {}
    for hit in db.scalars(select(LiteratureSearchHit).where(LiteratureSearchHit.document_id == document.id)
                          .order_by(LiteratureSearchHit.id)):
        hits.setdefault(hit.work_id, []).append(FoundBy(search_id=hit.search_id, query_index=hit.query_index,
                                                        source=hit.source, rank=hit.rank))
    views = []
    for work in works:
        abstract = work.abstract or ""
        views.append(WorkView(
            work_id=work.id, title=work.title, authors=list(work.authors), year=work.year, venue=work.venue,
            work_type=work.work_type, doi=work.doi, url=work.url, openalex_id=work.openalex_id,
            verification=work.verification, retracted=bool(work.retracted),
            usable_as_evidence=is_usable(work),
            sources=list(work.sources), abstract_excerpt=abstract[:ABSTRACT_EXCERPT_CHARS] or None,
            abstract_truncated=len(abstract) > ABSTRACT_EXCERPT_CHARS, abstract_source=work.abstract_source,
            found_by=hits.get(work.id, []), first_retrieved_at=work.first_retrieved_at,
            last_retrieved_at=work.last_retrieved_at))
    return LiteratureView(searches=[_search_view(s) for s in searches], works=views)


def delete_literature(document: ThesisDocument) -> int:
    return repository.delete_content(document.id)
