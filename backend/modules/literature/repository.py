"""
Literature persistence. Writes that must be consistent use BEGIN IMMEDIATE
sessions; results are saved under the job's owner-token FENCE (the same
check as thesis analysis), so a worker that lost its job saves nothing.

Retention timestamps (tested):
  * first_retrieved_at: set once, when a work is first stored for the document;
  * last_retrieved_at: set to the save time whenever a SUCCESSFUL search returns
    the work again (nothing else, not reads, not failed searches, updates it);
  * maintenance deletes works whose last_retrieved_at is older than
    RETENTION_DAYS, and searches that finished longer ago than that.
"""

import hashlib
import json
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database.connection import ImmediateSessionLocal
from backend.modules.literature.models import (
    RETENTION_DAYS, LiteratureSearch, LiteratureSearchHit, LiteratureWork)
from backend.modules.literature.records import Work
from backend.modules.thesis_analysis.jobs import AnalysisAlreadyRunningError
from backend.modules.thesis_analysis.models import AnalysisJob
from backend.modules.thesis_analysis.repository import _ownership, locked_now


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def metadata_sha256(work: Work) -> str:
    canonical = {"doi": work.doi, "openalex_id": work.openalex_id, "title": work.title, "year": work.year,
                 "authors": list(work.authors), "venue": work.venue, "type": work.work_type, "url": work.url,
                 "abstract_sha256": hashlib.sha256((work.abstract or "").encode()).hexdigest()}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def create_search(*, document_id: int, queries: list[str], sources: list[str], content_fingerprint: str,
                  session_factory=ImmediateSessionLocal) -> tuple[int, int]:
    """The approved search and its job, in ONE transaction. Returns (search_id, job_id)."""
    session = session_factory()
    try:
        try:
            with session.begin():
                now = locked_now(session)
                job = AnalysisJob(document_id=document_id, aspects=["literature"], kind="literature",
                                  status="queued", content_fingerprint=content_fingerprint, created_at=now)
                session.add(job)
                session.flush()
                search = LiteratureSearch(document_id=document_id, job_id=job.id, status="queued",
                                          queries=list(queries), sources=list(sources), disclosure_acknowledged=1,
                                          content_fingerprint=content_fingerprint, approved_at=now)
                session.add(search)
                session.flush()
                return search.id, job.id
        except IntegrityError:
            raise AnalysisAlreadyRunningError() from None
    finally:
        session.close()


def search_for_job(job_id: int, session_factory=ImmediateSessionLocal) -> LiteratureSearch | None:
    session = session_factory()
    try:
        return session.scalar(select(LiteratureSearch).where(LiteratureSearch.job_id == job_id))
    finally:
        session.close()


def start_search(search_id: int, job_id: int, token: str, session_factory=ImmediateSessionLocal) -> int | None:
    """Fenced: mark running and count the attempt. None if this worker no longer owns the job."""
    session = session_factory()
    try:
        with session.begin():
            if _ownership(session, job_id, token) != "owned":
                return None
            search = session.get(LiteratureSearch, search_id)
            if search is None or search.status not in ("queued", "running"):
                return None
            search.status, search.attempts = "running", search.attempts + 1
            search.started_at = search.started_at or locked_now(session)
            return search.attempts
    finally:
        session.close()


def fail_search(search_id: int, error_code: str, requests_made: int = 0,
                session_factory=ImmediateSessionLocal) -> None:
    session = session_factory()
    try:
        with session.begin():
            session.execute(update(LiteratureSearch).where(
                LiteratureSearch.id == search_id, LiteratureSearch.status.in_(("queued", "running"))
            ).values(status="failed", error_code=error_code[:60], finished_at=locked_now(session),
                     requests_made=requests_made))
    finally:
        session.close()


def requeue_search(search_id: int, session_factory=ImmediateSessionLocal) -> None:
    session = session_factory()
    try:
        with session.begin():
            session.execute(update(LiteratureSearch).where(
                LiteratureSearch.id == search_id, LiteratureSearch.status == "running").values(status="queued"))
    finally:
        session.close()


def save_results(*, search_id: int, document_id: int, job_id: int, token: str, works: list[tuple[Work, str]],
                 hits: list[tuple[int, int, str, int]], requests_made: int, notice_code: str | None = None,
                 session_factory=ImmediateSessionLocal) -> bool:
    """
    Fenced, one transaction: upsert the works (by DOI, else OpenAlex id), add
    the hits (work index, query index, source, rank), mark the search
    succeeded. `works` pairs each Work with its verification level.
    `notice_code` (e.g. "verification_incomplete") is kept in error_code of
    the SUCCEEDED search, so a partial verification stays visible.
    """
    session = session_factory()
    try:
        with session.begin():
            if _ownership(session, job_id, token) != "owned":
                return False
            now = locked_now(session)
            ids = []
            for work, verification in works:
                row = None
                if work.doi:
                    row = session.scalar(select(LiteratureWork).where(
                        LiteratureWork.document_id == document_id, LiteratureWork.doi == work.doi))
                if row is None and work.openalex_id:
                    row = session.scalar(select(LiteratureWork).where(
                        LiteratureWork.document_id == document_id, LiteratureWork.openalex_id == work.openalex_id))
                values = dict(doi=work.doi, openalex_id=work.openalex_id, title=work.title, year=work.year,
                              authors=list(work.authors), venue=work.venue, work_type=work.work_type, url=work.url,
                              abstract=work.abstract, abstract_source=work.abstract_source,
                              verification=verification, metadata_sha256=metadata_sha256(work),
                              last_retrieved_at=now)
                if row is None:
                    row = LiteratureWork(document_id=document_id, retracted=int(work.retracted),
                                         sources=sorted(work.sources), first_retrieved_at=now, **values)
                    session.add(row)
                else:
                    for name, value in values.items():
                        setattr(row, name, value)
                    row.retracted = int(bool(row.retracted) or work.retracted)   # a retraction is never undone
                    row.sources = sorted(set(row.sources) | work.sources)
                session.flush()
                ids.append(row.id)
            for work_index, query_index, source, rank in hits:
                session.add(LiteratureSearchHit(document_id=document_id, search_id=search_id,
                                                work_id=ids[work_index], query_index=query_index,
                                                source=source, rank=rank))
            session.execute(update(LiteratureSearch).where(LiteratureSearch.id == search_id).values(
                status="succeeded", works_found=len(ids), requests_made=requests_made, finished_at=now,
                error_code=notice_code))
            return True
    finally:
        session.close()


def delete_content(document_id: int, session_factory=ImmediateSessionLocal) -> int:
    """Owner request: delete all searches, works and hits; cancel an active literature job."""
    session = session_factory()
    try:
        with session.begin():
            now = locked_now(session)
            session.execute(update(AnalysisJob).where(
                AnalysisJob.document_id == document_id, AnalysisJob.kind == "literature",
                AnalysisJob.status.in_(("queued", "running"))
            ).values(status="cancelled", owner_token=None, lease_until=None, finished_at=now,
                     error_code="cancelled_by_owner"))
            session.execute(delete(LiteratureSearchHit).where(LiteratureSearchHit.document_id == document_id))
            removed = session.execute(delete(LiteratureWork).where(
                LiteratureWork.document_id == document_id)).rowcount
            session.execute(delete(LiteratureSearch).where(LiteratureSearch.document_id == document_id))
            return removed
    finally:
        session.close()


def purge_expired_in_session(session: Session, now: datetime, limit: int) -> int:
    """Retention (maintenance step)."""
    cutoff = now - timedelta(days=RETENTION_DAYS)
    works = select(LiteratureWork.id).where(LiteratureWork.last_retrieved_at < cutoff).limit(limit)
    removed = session.execute(delete(LiteratureWork).where(LiteratureWork.id.in_(works))).rowcount
    searches = select(LiteratureSearch.id).where(
        LiteratureSearch.status.in_(("succeeded", "failed", "cancelled")),
        LiteratureSearch.finished_at < cutoff).limit(limit)
    removed += session.execute(delete(LiteratureSearch).where(LiteratureSearch.id.in_(searches))).rowcount
    return removed


def close_orphaned_in_session(session: Session, now: datetime, limit: int) -> int:
    """Searches left queued/running whose job is no longer queued/running (maintenance step)."""
    job_inactive = select(AnalysisJob.id).where(AnalysisJob.id == LiteratureSearch.job_id,
                                                AnalysisJob.status.not_in(("queued", "running"))).exists()
    ids = list(session.scalars(select(LiteratureSearch.id).where(
        LiteratureSearch.status.in_(("queued", "running")),
        job_inactive | LiteratureSearch.job_id.is_(None)).limit(limit)))
    if ids:
        session.execute(update(LiteratureSearch).where(LiteratureSearch.id.in_(ids)).values(
            status="failed", error_code="orphaned", finished_at=now))
    return len(ids)
