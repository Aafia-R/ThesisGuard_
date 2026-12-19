"""
Question persistence. Every write a worker makes is FENCED by the job's
owner token inside a BEGIN IMMEDIATE transaction (thesis_analysis
repository._ownership): a worker that lost its job writes nothing.

  create_set     the set and its 'questions' job, in one transaction
  start_set      fenced: running, attempts + 1
  save_aspect    fenced: one aspect's candidates (+ evidence, references) and
                 its coverage; the aspect is marked done (a resumed job never
                 sends it again)
  complete_set   fenced: the CSP's selection; the previous current set
                 becomes 'superseded'; status 'succeeded'
  reselect       owner request (no AI): new selection flags for a set
  delete_content owner request: cancel the job, delete every set
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database.connection import ImmediateSessionLocal
from backend.modules.thesis_analysis.jobs import AnalysisAlreadyRunningError
from backend.modules.thesis_analysis.models import AnalysisJob
from backend.modules.thesis_analysis.repository import _ownership, locked_now
from backend.modules.viva_questions.models import (
    QuestionCandidate, QuestionEvidence, QuestionReference, QuestionSet)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class PreparedCandidate:
    """A grounded, rule-checked candidate ready to store (built by the runner)."""
    text: str
    category: str
    difficulty: str
    examiner: str
    examiner_reasoning: str
    literature_link: str | None
    expected_answer_points: list[str]
    rubric: dict
    follow_ups: list[str]
    evidence: list[tuple[int, int, int, str]]                     # (page, start, end, quote_sha256)
    references: list[tuple[int, str, str, str | None]] = field(default_factory=list)
    # (work_id, basis, work_metadata_sha256, abstract_quote_sha256)


def create_set(*, document_id: int, aspects: list[str], use_literature: bool, content_fingerprint: str,
               csp_config: dict, session_factory=ImmediateSessionLocal) -> tuple[int, int]:
    session = session_factory()
    try:
        try:
            with session.begin():
                now = locked_now(session)
                job = AnalysisJob(document_id=document_id, aspects=list(aspects), kind="questions", status="queued",
                                  content_fingerprint=content_fingerprint, created_at=now)
                session.add(job)
                session.flush()
                question_set = QuestionSet(
                    document_id=document_id, job_id=job.id, status="queued", aspects=list(aspects), aspects_done=[],
                    use_literature=1 if use_literature else 0, content_fingerprint=content_fingerprint,
                    csp_config=csp_config, coverage={}, relaxed=[], notices=[], created_at=now)
                session.add(question_set)
                session.flush()
                return question_set.id, job.id
        except IntegrityError:
            raise AnalysisAlreadyRunningError() from None
    finally:
        session.close()


def set_for_job(job_id: int, session_factory=ImmediateSessionLocal) -> QuestionSet | None:
    session = session_factory()
    try:
        return session.scalar(select(QuestionSet).where(QuestionSet.job_id == job_id))
    finally:
        session.close()


def start_set(set_id: int, job_id: int, token: str, session_factory=ImmediateSessionLocal) -> int | None:
    session = session_factory()
    try:
        with session.begin():
            if _ownership(session, job_id, token) != "owned":
                return None
            question_set = session.get(QuestionSet, set_id)
            if question_set is None or question_set.status not in ("queued", "running"):
                return None
            question_set.status, question_set.attempts = "running", question_set.attempts + 1
            question_set.started_at = question_set.started_at or locked_now(session)
            return question_set.attempts
    finally:
        session.close()


def fail_set(set_id: int, error_code: str, session_factory=ImmediateSessionLocal, *, job_id: int | None = None,
             token: str | None = None) -> None:
    """With job_id and token, fenced (a worker that lost its job changes nothing)."""
    session = session_factory()
    try:
        with session.begin():
            if job_id is not None and _ownership(session, job_id, token) != "owned":
                return
            session.execute(update(QuestionSet).where(
                QuestionSet.id == set_id, QuestionSet.status.in_(("queued", "running"))
            ).values(status="failed", error_code=error_code[:60], finished_at=locked_now(session)))
    finally:
        session.close()


def requeue_set(set_id: int, session_factory=ImmediateSessionLocal) -> None:
    session = session_factory()
    try:
        with session.begin():
            session.execute(update(QuestionSet).where(QuestionSet.id == set_id, QuestionSet.status == "running")
                            .values(status="queued"))
    finally:
        session.close()


def _insert(session: Session, document_id: int, set_id: int, aspect: str, candidates: list[PreparedCandidate]):
    for position, prepared in enumerate(candidates):
        row = QuestionCandidate(
            document_id=document_id, set_id=set_id, aspect=aspect, position=position, text=prepared.text,
            category=prepared.category, difficulty=prepared.difficulty, examiner=prepared.examiner,
            examiner_reasoning=prepared.examiner_reasoning, literature_link=prepared.literature_link,
            expected_answer_points=list(prepared.expected_answer_points), rubric=dict(prepared.rubric),
            follow_ups=list(prepared.follow_ups), selected=0)
        session.add(row)
        session.flush()
        for index, (page, start, end, digest) in enumerate(prepared.evidence):
            session.add(QuestionEvidence(document_id=document_id, candidate_id=row.id, position=index,
                                         page_number=page, start_offset=start, end_offset=end, quote_sha256=digest))
        for index, (work_id, basis, metadata_sha, quote_sha) in enumerate(prepared.references):
            session.add(QuestionReference(document_id=document_id, candidate_id=row.id, position=index,
                                          work_id=work_id, work_document_id=document_id, basis=basis,
                                          work_metadata_sha256=metadata_sha, abstract_quote_sha256=quote_sha))


def save_aspect(*, set_id: int, job_id: int, token: str, aspect: str, candidates: list[PreparedCandidate],
                coverage: dict, session_factory=ImmediateSessionLocal) -> bool:
    session = session_factory()
    try:
        with session.begin():
            if _ownership(session, job_id, token) != "owned":
                return False
            question_set = session.get(QuestionSet, set_id)
            if question_set is None or question_set.status != "running" or aspect in question_set.aspects_done:
                return False
            _insert(session, question_set.document_id, set_id, aspect, candidates)
            question_set.aspects_done = [*question_set.aspects_done, aspect]
            question_set.coverage = {**question_set.coverage, aspect: coverage}
            return True
    finally:
        session.close()


def apply_selection(session: Session, set_id: int, ranked_ids: list[int]) -> None:
    session.execute(update(QuestionCandidate).where(QuestionCandidate.set_id == set_id)
                    .values(selected=0, selection_rank=None))
    for rank, candidate_id in enumerate(ranked_ids, start=1):
        session.execute(update(QuestionCandidate).where(QuestionCandidate.id == candidate_id,
                                                        QuestionCandidate.set_id == set_id)
                        .values(selected=1, selection_rank=rank))


def complete_set(*, set_id: int, job_id: int, token: str, ranked_ids: list[int], relaxed: list[str],
                 notices: list[str], objective: dict, session_factory=ImmediateSessionLocal) -> bool:
    session = session_factory()
    try:
        with session.begin():
            if _ownership(session, job_id, token) != "owned":
                return False
            question_set = session.get(QuestionSet, set_id)
            if question_set is None or question_set.status != "running":
                return False
            now = locked_now(session)
            apply_selection(session, set_id, ranked_ids)
            session.execute(update(QuestionSet).where(QuestionSet.document_id == question_set.document_id,
                                                      QuestionSet.status == "succeeded")
                            .values(status="superseded"))
            question_set.status, question_set.finished_at = "succeeded", now
            question_set.relaxed, question_set.notices = list(relaxed), list(notices)
            question_set.selected_count = len(ranked_ids)
            question_set.coverage = {**question_set.coverage, "selection": objective}
            return True
    finally:
        session.close()


def claim_reselect(set_id: int, cooldown_seconds: int, session_factory=ImmediateSessionLocal) -> int | None:
    """
    Per-document cooldown for the owner's reselection, claimed in ONE write
    transaction BEFORE the (CPU-heavy) search, so two concurrent requests can
    never both run it. Returns None when claimed, otherwise the seconds left
    to wait. Raises SetNoLongerCurrent if the set was superseded meanwhile.
    The claim time is kept in the set's coverage JSON (no schema change).
    """
    session = session_factory()
    try:
        with session.begin():
            question_set = session.get(QuestionSet, set_id)
            if question_set is None or question_set.status != "succeeded":
                raise SetNoLongerCurrent()
            now = locked_now(session)
            claimed = question_set.coverage.get("reselect_claimed_at")
            if claimed is not None and cooldown_seconds > 0:
                elapsed = (now - datetime.fromisoformat(claimed)).total_seconds()
                if 0 <= elapsed < cooldown_seconds:
                    return max(1, int(cooldown_seconds - elapsed + 0.999))
            question_set.coverage = {**question_set.coverage, "reselect_claimed_at": now.isoformat()}
            return None
    finally:
        session.close()


class SetNoLongerCurrent(Exception):
    """The question set stopped being current (a newer set succeeded) before a reselection could be saved."""


def reselect(set_id: int, ranked_ids: list[int], relaxed: list[str], notices: list[str], objective: dict,
             session_factory=ImmediateSessionLocal) -> None:
    """Write a reselection, only if the set is STILL the current one (re-checked inside this transaction)."""
    session = session_factory()
    try:
        with session.begin():
            question_set = session.get(QuestionSet, set_id)
            if question_set is None or question_set.status != "succeeded":
                raise SetNoLongerCurrent()
            apply_selection(session, set_id, ranked_ids)
            question_set.relaxed, question_set.notices = list(relaxed), list(notices)
            question_set.selected_count = len(ranked_ids)
            question_set.coverage = {**question_set.coverage, "selection": objective}
    finally:
        session.close()


@dataclass
class Loaded:
    candidate: QuestionCandidate
    evidence: list[QuestionEvidence]
    references: list[QuestionReference]


def load_candidates(db: Session, set_id: int, only_selected: bool = False,
                    ids: list[int] | None = None) -> list[Loaded]:
    """The set's candidates: all, only the currently selected ones, or exactly `ids` (a session snapshot)."""
    query = select(QuestionCandidate).where(QuestionCandidate.set_id == set_id)
    if only_selected:
        query = query.where(QuestionCandidate.selected == 1)
    if ids is not None:
        query = query.where(QuestionCandidate.id.in_(list(ids) or [-1]))
    candidates = list(db.scalars(query.order_by(QuestionCandidate.aspect, QuestionCandidate.position)))
    ids = [c.id for c in candidates]
    evidence: dict[int, list] = {}
    references: dict[int, list] = {}
    if ids:
        for row in db.scalars(select(QuestionEvidence).where(QuestionEvidence.candidate_id.in_(ids))
                              .order_by(QuestionEvidence.candidate_id, QuestionEvidence.position)):
            evidence.setdefault(row.candidate_id, []).append(row)
        for row in db.scalars(select(QuestionReference).where(QuestionReference.candidate_id.in_(ids))
                              .order_by(QuestionReference.candidate_id, QuestionReference.position)):
            references.setdefault(row.candidate_id, []).append(row)
    return [Loaded(c, evidence.get(c.id, []), references.get(c.id, [])) for c in candidates]


def current_set(db: Session, document_id: int) -> QuestionSet | None:
    return db.scalar(select(QuestionSet).where(QuestionSet.document_id == document_id,
                                               QuestionSet.status == "succeeded"))


def delete_content(document_id: int, session_factory=ImmediateSessionLocal) -> int:
    """
    Owner request: cancel an active questions or evaluation job; delete every
    set (cascades to candidates, their evidence and references, and the viva
    sessions and turns built on them).
    """
    session = session_factory()
    try:
        with session.begin():
            now = locked_now(session)
            session.execute(update(AnalysisJob).where(
                AnalysisJob.document_id == document_id, AnalysisJob.kind.in_(("questions", "evaluation")),
                AnalysisJob.status.in_(("queued", "running"))
            ).values(status="cancelled", owner_token=None, lease_until=None, finished_at=now,
                     error_code="cancelled_by_owner"))
            removed = session.execute(delete(QuestionCandidate).where(
                QuestionCandidate.document_id == document_id)).rowcount
            session.execute(delete(QuestionSet).where(QuestionSet.document_id == document_id))
            return removed
    finally:
        session.close()
