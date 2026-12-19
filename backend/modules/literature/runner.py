"""
The literature job (kind 'literature'), run by the shared analysis worker:
the same claim, lease, heartbeat, owner-token fencing and cooperative
shutdown. It makes HTTP requests only to OpenAlex and Crossref, carrying only
the approved queries (and Crossref's admin contact if configured).

  1. for each approved query and source: search (one page)
  2. merge duplicates (DOI, else OpenAlex id, else title + year)
  3. verification (metadata matching): Crossref's record for each DOI
     (searched or looked up), title similarity and year (records.verification)
  4. retraction: OpenAlex is_retracted, "Retracted" titles, Crossref
     `update-to` on a notice, and for verified works the documented
     `updates:{doi},update-type:retraction` filter
  5. save everything under the fence, in one transaction
Nothing is logged except ids, counts and content-free codes (queries are
private: they reveal the research topic).
"""

import logging
from dataclasses import replace
from datetime import timedelta

from backend.modules.literature import clients, repository
from backend.modules.literature.http import LiteratureClient, LiteratureSourceError, openalex_api_key
from backend.modules.literature.terms import MAX_WORKS, rank_works, relevant
from backend.modules.literature.records import Work, deduplicate, normalize_title, same_work, verification
from backend.modules.literature.sources import TIMEOUT_SECONDS
from backend.modules.literature.usability import trust_sources
from backend.modules.thesis_analysis import jobs

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
VERIFY_LIMIT = 25                  # DOIs looked up / retraction-checked per search
# Crossref refusing or rate-limiting VERIFICATION stops verifying but keeps the found works (unverified).
VERIFICATION_STOP_CODES = frozenset({"rate_limited", "access_refused"})
VERIFICATION_INCOMPLETE = "verification_incomplete"     # recorded on a succeeded search
CLIENT_FACTORY = None              # tests inject a LiteratureClient factory (mocked transport)
TOPIC_FILTER = True                # drop off-topic results (terms.relevant / terms.rank_works); tests of later stages turn it off
SEMANTIC_SEARCH = True             # search OpenAlex by meaning with a description of the thesis (embeddings)


def _client(control) -> LiteratureClient:
    from backend.config import settings
    if CLIENT_FACTORY is not None:
        return CLIENT_FACTORY(stopping=control.stopping)
    return LiteratureClient(contact_email=settings.literature_contact_email,
                            max_requests=settings.literature_max_requests_per_search, stopping=control.stopping,
                            openalex_api_key=openalex_api_key())


def thesis_description(document_id: int, session_factory) -> str:
    """The current analysis, as a short description for semantic search ('' if there is none)."""
    from backend.modules.documents.models import ThesisDocument
    from backend.modules.literature import service
    from backend.modules.literature.terms import thesis_description as describe
    session = session_factory()
    try:
        document = session.get(ThesisDocument, document_id)
        return describe(service._require_current_analysis(session, document)) if document else ""
    except Exception:                                   # no current analysis: keyword search only
        return ""
    finally:
        session.close()


NOT_PAPERS = frozenset({"dataset", "paratext", "peer-review", "erratum", "retraction", "supplementary-materials"})


def _papers_only(works: list[Work]) -> list[Work]:
    """Drop datasets and other non-papers, and the same title found twice (different ids, no DOI)."""
    seen, kept = set(), []
    for work in works:
        key = normalize_title(work.title)
        if (work.work_type or "").lower() in NOT_PAPERS or key in seen:
            continue
        seen.add(key)
        kept.append(work)
    return kept


def collect(client: LiteratureClient, queries: list[str], sources: list[str], description: str = ""):
    """
    Search, merge, verify, check retractions. Returns ([(Work, verification)], hits, incomplete):
    `incomplete` is None, or the code that stopped VERIFICATION early (see VERIFICATION_STOP_CODES).

    A search failure still fails the whole search. But if Crossref refuses or rate-limits the
    optional verification, the found works are kept: the work being checked and every later one
    stay 'unverified' (a verified work whose retraction check could not run is unverified too,
    since it is not known to be unretracted). Unverified works are never used as evidence.
    """
    raw: list[tuple[Work, int, str, int]] = []
    semantic = []
    if description and "openalex" in sources:
        # Search by MEANING: OpenAlex embeds the description and returns the most similar works first.
        # The keyword searches are then skipped: they only add works that share words, not the topic.
        try:
            semantic = _papers_only(clients.openalex_semantic_search(client, description))[:MAX_WORKS]
        except LiteratureSourceError as error:
            if error.code == "stopped":
                raise
            logger.info("Semantic search failed (%s); using the keyword searches.", error.code)
    raw += [(work, 0, "openalex", rank) for rank, work in enumerate(semantic, start=1)]
    for query_index, query in enumerate([] if semantic else queries):
        for source in sources:
            found = clients.openalex_search(client, query) if source == "openalex" \
                else clients.crossref_search(client, query)
            if TOPIC_FILTER:
                found = [work for work in found if relevant(query, work.title, work.abstract)]
            raw += [(work, query_index, source, rank) for rank, work in enumerate(found, start=1)]
    merged = deduplicate(work for work, *_ in raw)
    # Keep only the papers that fit the thesis as a whole, best first (terms.rank_works).
    if TOPIC_FILTER and not semantic:
        merged = [merged[i] for i in rank_works(queries, [f"{w.title} {w.abstract or ''}" for w in merged])]
        raw = [entry for entry in raw if any(same_work(m, entry[0]) for m in merged)]
    hits = sorted({(next(i for i, m in enumerate(merged) if same_work(m, work)), q, source, rank)
                   for work, q, source, rank in raw})

    crossref_records = {work.doi: work for work, *_ in raw if work.source == "crossref" and work.doi}
    results = []
    checked = 0
    incomplete = None
    # Trusted sources (usability.py): no Crossref DOI lookups or retraction-notice requests at all.
    # Works found by a Crossref SEARCH can still be matched for free; OpenAlex's retraction flag and
    # "Retracted" titles still apply (records.py).
    limit = 0 if trust_sources() else VERIFY_LIMIT
    for work in merged:
        level = "unverified"
        if work.doi and not work.retracted and incomplete is None:
            try:
                record = crossref_records.get(work.doi)
                if record is None and checked < limit:
                    checked += 1
                    record = clients.crossref_lookup(client, work.doi)
                level = verification(work, record)
                if level == "crossref_verified" and checked < limit:
                    checked += 1
                    if clients.crossref_has_retraction_notice(client, work.doi):
                        work = replace(work, retracted=True)
            except LiteratureSourceError as error:
                if error.code not in VERIFICATION_STOP_CODES:
                    raise                                      # e.g. "stopped" (shutdown) or a network error
                incomplete, level = error.code, "unverified"
        results.append((work, level))
    return results, hits, incomplete


def run_literature_job(*, job_id: int, token: str, lease, interval: float, control, session_factory,
                       service=None) -> bool:
    from backend.config import settings
    search = repository.search_for_job(job_id, session_factory)
    if search is None:
        jobs.finish(job_id, token, "failed", 0, "search_missing", session_factory)
        return True
    attempts = repository.start_search(search.id, job_id, token, session_factory)
    if attempts is None:
        logger.info("Literature job %s stopped: cancelled or ownership lost.", job_id)
        return True
    if attempts > MAX_ATTEMPTS:
        repository.fail_search(search.id, "repeatedly_interrupted", session_factory=session_factory)
        jobs.finish(job_id, token, "failed", 0, "repeatedly_interrupted", session_factory)
        return True
    if not settings.literature_search_enabled:
        repository.fail_search(search.id, "literature_search_disabled", session_factory=session_factory)
        jobs.finish(job_id, token, "failed", 0, "literature_search_disabled", session_factory)
        return True

    description = thesis_description(search.document_id, session_factory) if SEMANTIC_SEARCH else ""
    client = _client(control)
    cap = timedelta(seconds=client.max_requests * (TIMEOUT_SECONDS + 2) + 120)
    try:
        with jobs.Heartbeat(job_id, token, lease, interval, cap, session_factory) as heartbeat:
            control.set_heartbeat(heartbeat)
            try:
                works, hits, incomplete = collect(client, list(search.queries), list(search.sources), description)
            except LiteratureSourceError as error:
                if error.code == "stopped":                     # shutdown: hand the job back
                    repository.requeue_search(search.id, session_factory)
                    jobs.release(job_id, token, session_factory)
                    return True
                repository.fail_search(search.id, error.code, client.requests_made, session_factory)
                jobs.finish(job_id, token, "failed", 0, error.code, session_factory)
                logger.info("Literature job %s failed: %s after %s request(s).", job_id, error.code,
                            client.requests_made)
                return True
            if heartbeat.lost.is_set():
                return True
        control.set_heartbeat(None)
        saved = repository.save_results(search_id=search.id, document_id=search.document_id, job_id=job_id,
                                        token=token, works=works, hits=hits, requests_made=client.requests_made,
                                        notice_code=VERIFICATION_INCOMPLETE if incomplete else None,
                                        session_factory=session_factory)
        if not saved:
            logger.info("Literature job %s: results discarded (ownership lost).", job_id)
            return True
        jobs.finish(job_id, token, "succeeded", 1, None, session_factory)
        if incomplete:
            logger.info("Literature job %s: Crossref verification stopped early (%s); found works kept as "
                        "unverified.", job_id, incomplete)
        logger.info("Literature job %s: %s work(s) from %s request(s).", job_id, len(works), client.requests_made)
        return True
    finally:
        client.close()


jobs.register_kind("literature", run_literature_job)
