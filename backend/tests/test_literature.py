"""
CP10a: external literature (OpenAlex, Crossref). MOCKED HTTP ONLY: the
session's network guard blocks any real connection, and every request the
code makes is captured and inspected here.

Privacy properties proven:
  * nothing is sent without enablement, an approved exact query list and an
    acknowledged topic-disclosure warning;
  * only the approved queries (and, for Crossref only, an ADMIN contact)
    appear in any request; never thesis sentences or student data.
"""

import gzip
import json
import logging
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from sqlalchemy import select, text, update

from backend.config import settings
from backend.database.connection import ImmediateSessionLocal, SessionLocal, engine
from backend.main import app
from backend.modules.literature import clients, records, runner as literature_runner, terms
from backend.modules.literature import http as literature_http, sources as literature_sources
from backend.modules.literature.http import LiteratureClient, LiteratureSourceError
from backend.modules.literature.models import LiteratureSearch, LiteratureSearchHit, LiteratureWork
from backend.modules.literature.repository import purge_expired_in_session
from backend.modules.thesis_analysis import jobs
from backend.modules.thesis_analysis.models import AnalysisJob
from backend.modules.thesis_analysis.service import get_analysis_service
from backend.tests.test_thesis_analysis import (
    build_service, cancel_active_jobs, item, make_student, processed, reply, request, run_jobs)
from backend.tests.thesis_fixtures import VIVA
from backend.ai.providers.fake import FakeProvider

API = "/api/v1/documents"
ADMIN_CONTACT = "library-admin@example.org"


# --- A mocked OpenAlex + Crossref ---------------------------------------------------------------------


def openalex_work(wid, title, doi=None, year=2021, retracted=False, abstract="Rehearsal improves confidence"):
    return {"id": f"https://openalex.org/{wid}", "doi": f"https://doi.org/{doi}" if doi else None,
            "display_name": title, "publication_year": year, "type": "article", "is_retracted": retracted,
            "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
            "primary_location": {"landing_page_url": "https://example.org/paper",
                                 "source": {"display_name": "Journal of Viva Studies"}},
            "abstract_inverted_index": {word: [i] for i, word in enumerate(abstract.split())}}


def crossref_work(doi, title, year=2021, abstract="<jats:p>Structured <b>rehearsal</b> study.</jats:p>",
                  update_to=None):
    work = {"DOI": doi, "title": [title], "author": [{"given": "Grace", "family": "Hopper"}],
            "issued": {"date-parts": [[year, 5, 1]]}, "container-title": ["Journal of Viva Studies"],
            "type": "journal-article", "abstract": abstract, "URL": f"https://doi.org/{doi}"}
    if update_to:
        work["update-to"] = update_to
    return work


def gzipped(status, payload) -> httpx.Response:
    """A reply compressed the way the real APIs send it (Content-Encoding: gzip)."""
    return httpx.Response(status, headers={"content-type": "application/json", "content-encoding": "gzip"},
                          content=gzip.compress(json.dumps(payload).encode()))


class FakeSources:
    """Answers like the documented APIs; records every request."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.openalex = [openalex_work("W1", "Rehearsal and viva confidence", "10.1000/abc"),
                         openalex_work("W2", "Oral examination anxiety", "10.1000/def"),
                         openalex_work("W3", "Untraceable conference note")]
        self.crossref = [crossref_work("10.1000/abc", "Rehearsal and viva confidence"),
                         crossref_work("10.1000/xyz", "Feedback in doctoral defences")]
        self.lookups = {"10.1000/def": crossref_work("10.1000/def", "Oral examination anxiety")}
        self.retracted_dois: set[str] = set()
        self.override = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.override:
            return self.override(request)
        params = parse_qs(urlsplit(str(request.url)).query)
        if request.url.host == "api.openalex.org" and request.url.path == "/works":
            # compressed, like the real API: the runner path must decode it exactly once
            return gzipped(200, {"meta": {"count": len(self.openalex)}, "results": self.openalex})
        if request.url.host == "api.crossref.org" and request.url.path == "/works":
            if "filter" in params:
                doi = params["filter"][0].split(",")[0].removeprefix("updates:")
                return httpx.Response(200, json={"status": "ok", "message-type": "work-list", "message": {
                    "total-results": 1 if doi in self.retracted_dois else 0, "items": []}})
            return httpx.Response(200, json={"status": "ok", "message-type": "work-list",
                                             "message": {"items": self.crossref}})
        if request.url.host == "api.crossref.org" and request.url.path.startswith("/works/"):
            doi = request.url.path[len("/works/"):].replace("%2F", "/").lower()
            record = self.lookups.get(doi)
            return httpx.Response(200, json={"status": "ok", "message-type": "work", "message": record}) \
                if record else httpx.Response(404, json={"status": "error"})
        return httpx.Response(500)


@pytest.fixture
def sources(monkeypatch):
    fake = FakeSources()
    sleeps = []

    def factory(stopping):
        return LiteratureClient(contact_email=settings.literature_contact_email, max_requests=80,
                                transport=httpx.MockTransport(fake), sleep=sleeps.append, stopping=stopping)

    monkeypatch.setattr(literature_runner, "CLIENT_FACTORY", factory)
    # The mocked works are made-up records for testing storage, verification and questions, not topic
    # matches; the topic filter has its own tests (test_literature_relevance.py) and is switched off here.
    monkeypatch.setattr(literature_runner, "TOPIC_FILTER", False)
    monkeypatch.setattr(literature_runner, "SEMANTIC_SEARCH", False)
    monkeypatch.setattr(settings, "literature_search_enabled", True)
    monkeypatch.setattr(settings, "literature_contact_email", None)
    fake.sleeps = sleeps
    return fake


@pytest.fixture
def analysed(client):
    """A processed VIVA thesis with a current (fake) analysis of two aspects."""
    cancel_active_jobs()
    headers = make_student(client)
    document_id = processed(client, headers)
    fake = FakeProvider()
    service = build_service(fake)
    app.dependency_overrides[get_analysis_service] = lambda: service
    fake.queue(reply(item("research_design", "The study uses a quasi-experimental rehearsal design.",
                          quotes=[VIVA.facts["design"]], document_id=document_id)))
    fake.queue(reply(item("finding", "Viva confidence increased after structured rehearsal sessions.",
                          quotes=[VIVA.facts["result"]], document_id=document_id)))
    request(client, headers, document_id, ["methodology", "results"])
    run_jobs(service)
    app.dependency_overrides.pop(get_analysis_service, None)
    yield headers, document_id
    cancel_active_jobs()


def run_literature_jobs():
    control = jobs.WorkerControl(("literature",))
    while jobs.run_next_job(None, control=control):
        pass


def approve(client, headers, document_id, queries=("rehearsal viva confidence",), **extra):
    body = {"queries": list(queries), "acknowledge_topic_disclosure": True, **extra}
    return client.post(f"{API}/{document_id}/literature/searches", headers=headers, json=body)


# --- Normalisation, parsing, verification --------------------------------------------------------------


def test_doi_normalisation():
    assert records.normalize_doi("https://doi.org/10.1000/ABC") == "10.1000/abc"
    assert records.normalize_doi("doi:10.1234/x.y") == "10.1234/x.y"
    assert records.normalize_doi("not a doi") is None and records.normalize_doi(None) is None


def test_abstracts_are_rebuilt_cleaned_and_capped():
    assert records.rebuild_abstract({"in": [1, 3], "Despite": [0], "growing": [2]}) == "Despite in growing in"
    assert records.clean_text("<jats:p>A &amp; B\x07</jats:p>", 100) == "A & B"
    assert len(records.clean_text("word " * 2000, records.ABSTRACT_MAX_CHARS)) <= records.ABSTRACT_MAX_CHARS


def test_documented_shapes_parse_and_bad_records_are_skipped():
    work = records.parse_openalex(openalex_work("W9", "A title", "10.1000/aa", retracted=True))
    assert (work.doi, work.openalex_id, work.authors, work.venue, work.retracted) == \
           ("10.1000/aa", "W9", ("Ada Lovelace",), "Journal of Viva Studies", True)
    cross = records.parse_crossref(crossref_work("10.1000/bb", "B title", 2019))
    assert (cross.year, cross.authors, cross.abstract) == (2019, ("Grace Hopper",), "Structured rehearsal study.")
    notice = records.parse_crossref(crossref_work("10.1000/cc", "C", update_to=[{"type": "retraction", "DOI": "10.1000/x"}]))
    assert notice.retracted
    assert records.parse_openalex({"display_name": "No identifier"}) is None
    assert records.parse_crossref({"DOI": "10.1000/dd", "title": []}) is None
    assert records.parse_openalex(openalex_work("W8", "RETRACTED: Something")).retracted


def test_duplicates_merge_without_losing_sources_or_retractions():
    a = records.parse_openalex(openalex_work("W1", "Same", "10.1000/z", retracted=True))
    b = records.parse_crossref(crossref_work("10.1000/z", "Same"))
    merged = records.deduplicate([a, b])
    assert len(merged) == 1 and merged[0].sources == {"openalex", "crossref"} and merged[0].retracted


def test_verification_is_metadata_matching_only():
    ours = records.parse_openalex(openalex_work("W1", "Rehearsal and viva confidence", "10.1000/a", year=2020))
    assert records.verification(ours, records.parse_crossref(crossref_work("10.1000/a", "Rehearsal and Viva Confidence.", 2021))) == "crossref_verified"
    assert records.verification(ours, records.parse_crossref(crossref_work("10.1000/a", "Something else entirely", 2020))) == "unverified"
    assert records.verification(ours, records.parse_crossref(crossref_work("10.1000/a", "Rehearsal and viva confidence", 2023))) == "unverified"
    assert records.verification(ours, None) == "unverified"


# --- Search terms ---------------------------------------------------------------------------------------


def test_the_plan_is_deterministic_and_keyword_only():
    statements = {"methodology": ["Rehearsal sessions with doctoral candidates", "Rehearsal design"],
                  "results": ["Confidence increased"]}
    pages = ["Rehearsal is common.", "Doctoral candidates rehearse."]
    first = terms.plan_queries(statements, pages)
    assert first == terms.plan_queries(statements, pages)
    assert all(len(plan["terms"]) <= terms.PLAN_WORDS for plan in first)
    assert first[0]["aspect"] == "methodology" and "rehearsal" in first[0]["terms"]


@pytest.mark.parametrize("queries, code", [
    (["rehearsal; DROP TABLE"], "SEARCH_TERMS_INVALID"),
    (["one two three four five six seven eight nine"], "SEARCH_TERMS_INVALID"),
    ([f"term{i}" for i in range(8)], "SEARCH_TERMS_INVALID"),
    (["We recruited forty doctoral candidates"], "SEARCH_TERMS_VERBATIM"),
])
def test_invalid_or_verbatim_queries_are_refused(queries, code):
    with pytest.raises(terms.InvalidSearchTerms) as refused:
        terms.validate_queries(queries, [VIVA.facts["sampling"]])
    assert refused.value.code == code


NB_HYPHEN, HYPHEN, SOFT = "‑", "‐", "­"


def test_unicode_hyphens_are_normalised_and_soft_hyphens_removed():
    assert terms.words(f"pre{NB_HYPHEN}test and post{HYPHEN}test") == ["pre-test", "and", "post-test"]
    assert terms.words(f"semi{NB_HYPHEN}structured ques{SOFT}tionnaire") == ["semi-structured", "questionnaire"]
    assert terms.words("pages 1–5") == ["pages", "1", "5"]                 # an en dash is not a hyphen
    assert terms.words("post-test") == ["post-test"]                            # ASCII hyphens unchanged


def test_the_plan_no_longer_splits_hyphenated_words_into_fragments():
    """The live synthetic run: the model wrote 'post‑test' (U+2011), the plan became 'test post … three'."""
    statements = {"methodology": [
        f"A quasi{NB_HYPHEN}experimental pre{NB_HYPHEN}test and post{NB_HYPHEN}test design with three groups.",
        f"Post{NB_HYPHEN}test confidence was compared with a t{NB_HYPHEN}test across three sessions.",
        f"Semi{NB_HYPHEN}structured interviews complemented the questionnaire."]}
    pages = ["The study used a quasi-experimental pre-test and post-test design.",
             "Semi-structured interviews followed the questionnaire.", "Confidence was measured twice."]
    query = terms.plan_queries(statements, pages)[0]["terms"]
    assert "post-test" in query
    assert not {"post", "test", "pre", "three"} & set(query)


def test_number_words_and_digit_tokens_are_never_planned():
    statements = {"results": ["Twelve of forty-two candidates (28%) improved by 2024 in three cohorts; "
                              "the first cohort used covid-19 rehearsal t1 rehearsal twenty-five times."]}
    planned = terms.plan_queries(statements, ["Rehearsal helps."])[0]["terms"]
    for excluded in ("twelve", "forty-two", "three", "first", "twenty-five", "2024", "covid-19", "t1"):
        assert excluded not in planned
    assert set(planned) <= {"rehearsal", "candidates", "improved", "cohorts", "cohort", "times"}
    assert "rehearsal" in planned
    assert not terms.plannable("three") and not terms.plannable("forty-two") and terms.plannable("five-point")


def test_generic_research_words_are_skipped_but_domain_terms_remain():
    statements = {"methodology": ["The study reports results of the analysis: the authors assess changes "
                                  "in viva anxiety using mock examinations and examiner feedback."]}
    planned = terms.plan_queries(statements, ["Viva anxiety is common.", "Mock examinations help."])[0]["terms"]
    assert not set(planned) & terms.GENERIC_WORDS
    assert set(planned) <= {"viva", "anxiety", "mock", "examinations", "examiner", "feedback"}
    assert len(planned) == terms.PLAN_WORDS


def test_approval_still_accepts_what_a_student_types_including_planner_exclusions():
    """The new rules affect planning only: approval rules are unchanged."""
    accepted = terms.validate_queries(["three study results 2024", "post-test anxiety", "t-test viva"], [])
    assert accepted == ["three study results 2024", "post-test anxiety", "t-test viva"]
    with pytest.raises(terms.InvalidSearchTerms) as refused:                     # still letters/digits/hyphens only
        terms.validate_queries([f"post{NB_HYPHEN}test anxiety"], [])
    assert refused.value.code == "SEARCH_TERMS_INVALID"


def test_thesis_copy_detection_still_works_and_sees_through_unicode_hyphens():
    page = f"Forty candidates completed a semi{NB_HYPHEN}structured interview after the rehearsal."
    with pytest.raises(terms.InvalidSearchTerms) as refused:
        terms.validate_queries(["candidates completed a semi-structured interview"], [page])
    assert refused.value.code == "SEARCH_TERMS_VERBATIM"
    assert terms.validate_queries(["semi-structured interview rehearsal"], [page]) == \
        ["semi-structured interview rehearsal"]                                   # keywords, not a sentence


def test_duplicate_queries_collapse():
    assert terms.validate_queries(["viva rehearsal", "Viva Rehearsal", "anxiety"], []) == ["viva rehearsal", "anxiety"]


# --- The HTTP client --------------------------------------------------------------------------------------


def client_with(handler, **kwargs):
    sleeps = []
    return LiteratureClient(contact_email=kwargs.pop("contact", None), max_requests=kwargs.pop("cap", 10),
                            transport=httpx.MockTransport(handler), sleep=sleeps.append, **kwargs), sleeps


def test_redirects_and_errors_are_refused_cleanly():
    for response, code in ((httpx.Response(302, headers={"Location": "https://elsewhere.example/x"}), "redirect_refused"),
                           (httpx.Response(403), "access_refused"), (httpx.Response(200, content=b"not json"), "invalid_json"),
                           (httpx.Response(503), "http_503")):
        client, _ = client_with(lambda request, r=response: r)
        with pytest.raises(LiteratureSourceError) as failed:
            client.get("openalex", "/works", {})
        assert failed.value.code == code


def test_compressed_replies_from_both_sources_are_decoded_once():
    """Regression: the rebuilt response kept Content-Encoding: gzip, so httpx decoded the body twice
    and every real (compressed) reply failed as 'connection_failed'."""
    openalex = {"results": [openalex_work("W1", "Rehearsal and viva confidence", "10.1000/abc")]}
    client, _ = client_with(lambda request: gzipped(200, openalex))
    works = clients.openalex_search(client, "viva rehearsal")
    assert [w.title for w in works] == ["Rehearsal and viva confidence"]
    record = crossref_work("10.1000/abc", "Rehearsal and viva confidence")
    client, _ = client_with(lambda request: gzipped(200, {"status": "ok", "message": record}))
    assert clients.crossref_lookup(client, "10.1000/abc").title == "Rehearsal and viva confidence"
    client, _ = client_with(lambda request: gzipped(200, {"message": {"items": [record]}}))
    assert len(clients.crossref_search(client, "viva rehearsal")) == 1


@pytest.mark.parametrize("exception, code", [
    (httpx.DecodingError("bad gzip"), "decoding_failed"),
    (httpx.ProxyError("proxy"), "proxy_error"),
    (httpx.ConnectError("dns or refused"), "connect_failed"),
    (httpx.ReadError("reset"), "network_error"),
    (httpx.WriteError("broken pipe"), "network_error"),
    (httpx.RemoteProtocolError("bad framing"), "protocol_error"),
    (httpx.UnsupportedProtocol("odd scheme"), "connection_failed"),           # any other HTTPError
    (httpx.ConnectTimeout("slow"), "timeout"),                                # timeouts unchanged
    (httpx.ReadTimeout("slow"), "timeout"),
    (httpx.PoolTimeout("slow"), "timeout"),
])
def test_transport_failures_get_specific_content_free_codes(exception, code):
    def fail(request):
        raise exception

    client, _ = client_with(fail)
    with pytest.raises(LiteratureSourceError) as failed:
        client.get("openalex", "/works", {})
    assert failed.value.code == code and failed.value.__cause__ is None
    assert client.requests_made == 1                                          # no retry after a failure


def test_failure_logs_name_the_code_and_class_but_never_the_query_url_or_message(caplog):
    secret_query = "zygomorphic-orchid pollination"

    def fail(request):
        raise httpx.ConnectError(f"cannot reach {request.url}")              # message holds URL and query

    client, _ = client_with(fail)
    with caplog.at_level(logging.DEBUG, logger="backend.modules.literature"):
        with pytest.raises(LiteratureSourceError, match="connect_failed"):
            clients.openalex_search(client, secret_query)
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert "connect_failed" in logged and "ConnectError" in logged and "openalex" in logged
    for leaked in ("zygomorphic", "orchid", "api.openalex.org", "cannot reach", "search.title"):
        assert leaked not in logged


TEST_OPENALEX_KEY = "testkey_0123456789abcdef"                  # invented; never a real key


def test_the_openalex_key_is_sent_to_openalex_only_when_configured():
    seen = []
    handler = lambda request: (seen.append(request), httpx.Response(200, json={}))[1]   # noqa: E731
    client, _ = client_with(handler, openalex_api_key=TEST_OPENALEX_KEY, contact=ADMIN_CONTACT)
    client.get("openalex", "/works", {"search.title_and_abstract": "viva"})
    client.get("crossref", "/works", {"query.bibliographic": "viva"})
    openalex, crossref = (parse_qs(urlsplit(str(r.url)).query) for r in seen)
    assert openalex["api_key"] == [TEST_OPENALEX_KEY] and "mailto" not in openalex
    assert "api_key" not in crossref and crossref["mailto"] == [ADMIN_CONTACT]
    assert all(TEST_OPENALEX_KEY not in str(r.headers) for r in seen)          # a query parameter, not a header
    assert client.uses_openalex_key

    seen.clear()
    client, _ = client_with(handler)                                          # absent: nothing extra is sent
    client.get("openalex", "/works", {})
    assert "api_key" not in str(seen[0].url) and not client.uses_openalex_key


def test_the_key_is_read_from_the_environment_and_a_malformed_one_is_never_sent_or_echoed(caplog, monkeypatch):
    from backend.modules.literature import http as literature_http
    assert literature_http.openalex_api_key({}) is None
    assert literature_http.openalex_api_key({"OPENALEX_API_KEY": "   "}) is None
    assert literature_http.openalex_api_key({"OPENALEX_API_KEY": f"  {TEST_OPENALEX_KEY}\n"}) == TEST_OPENALEX_KEY
    malformed = "bad key with spaces&x=1"
    with caplog.at_level(logging.WARNING, logger="backend.modules.literature"):
        assert literature_http.openalex_api_key({"OPENALEX_API_KEY": malformed}) is None
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "OPENALEX_API_KEY" in logged and "malformed" in logged and malformed not in logged

    # The production client (no test factory) reads it through the shared credential lookup (env, then .env).
    monkeypatch.setattr(literature_http, "credential_environment", lambda: {"OPENALEX_API_KEY": TEST_OPENALEX_KEY})
    monkeypatch.setattr(literature_runner, "CLIENT_FACTORY", None)
    control = type("Control", (), {"stopping": staticmethod(lambda: False)})()
    client = literature_runner._client(control)
    try:
        assert client.uses_openalex_key
    finally:
        client.close()
    monkeypatch.setattr(literature_http, "credential_environment", lambda: {})
    client = literature_runner._client(control)
    try:
        assert not client.uses_openalex_key
    finally:
        client.close()


def test_the_key_never_appears_in_failure_codes_or_logs(caplog):
    def fail(request):
        raise httpx.ConnectError(f"cannot reach {request.url}")             # the URL holds the key

    client, _ = client_with(fail, openalex_api_key=TEST_OPENALEX_KEY)
    with caplog.at_level(logging.DEBUG, logger="backend.modules.literature"):
        with pytest.raises(LiteratureSourceError) as failed:
            client.get("openalex", "/works", {})
    assert failed.value.code == "connect_failed" and TEST_OPENALEX_KEY not in str(failed.value)
    assert TEST_OPENALEX_KEY not in " ".join(r.getMessage() for r in caplog.records)
    client, _ = client_with(lambda request: httpx.Response(401, json={"error": TEST_OPENALEX_KEY}),
                            openalex_api_key=TEST_OPENALEX_KEY)
    with pytest.raises(LiteratureSourceError) as failed:
        client.get("openalex", "/works", {})
    assert failed.value.code == "access_refused" and TEST_OPENALEX_KEY not in str(failed.value)


def test_crossref_mailto_is_read_from_crossref_mailto_or_the_original_name(monkeypatch):
    from backend.config import Settings
    for name in ("CROSSREF_MAILTO", "LITERATURE_CONTACT_EMAIL", "OPENALEX_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    build = lambda: Settings(_env_file=None, jwt_secret_key="x" * 32)          # noqa: E731  (no real .env)
    assert build().literature_contact_email is None                          # optional: basic access needs none
    monkeypatch.setenv("LITERATURE_CONTACT_EMAIL", "old-name@example.org")
    assert build().literature_contact_email == "old-name@example.org"
    monkeypatch.setenv("CROSSREF_MAILTO", ADMIN_CONTACT)
    assert build().literature_contact_email == ADMIN_CONTACT                 # the new name wins
    monkeypatch.setenv("CROSSREF_MAILTO", "not-an-address")
    with pytest.raises(ValueError):
        build()
    monkeypatch.setenv("OPENALEX_API_KEY", TEST_OPENALEX_KEY)
    monkeypatch.setenv("CROSSREF_MAILTO", ADMIN_CONTACT)
    assert TEST_OPENALEX_KEY not in repr(build())                            # the key is never a setting


def test_retry_after_is_honoured_once_and_long_waits_are_not():
    calls = []

    def limited(request):
        calls.append(1)
        return httpx.Response(429, headers={"Retry-After": "2"}) if len(calls) == 1 else httpx.Response(200, json={})

    client, sleeps = client_with(limited)
    assert client.get("crossref", "/works", {}) == {} and 2.0 in sleeps and len(calls) == 2
    client, _ = client_with(lambda request: httpx.Response(429, headers={"Retry-After": "3600"}))
    with pytest.raises(LiteratureSourceError, match="rate_limited"):
        client.get("crossref", "/works", {})


def test_oversized_responses_the_request_cap_and_stopping():
    client, _ = client_with(lambda request: httpx.Response(200, content=b"x" * 2_100_000))
    with pytest.raises(LiteratureSourceError, match="response_too_large"):
        client.get("openalex", "/works", {})
    client, _ = client_with(lambda request: httpx.Response(200, json={}), cap=2)
    client.get("openalex", "/works", {})
    client.get("openalex", "/works", {})
    with pytest.raises(LiteratureSourceError, match="request_cap_reached"):
        client.get("openalex", "/works", {})
    client, _ = client_with(lambda request: httpx.Response(200, json={}), stopping=lambda: True)
    with pytest.raises(LiteratureSourceError, match="stopped"):
        client.get("openalex", "/works", {})


def test_the_request_trace_is_content_free():
    def handler(request):
        if "filter" in str(request.url):
            raise httpx.ConnectError(f"cannot reach {request.url}")
        if request.url.path.startswith("/works/"):
            return httpx.Response(429, headers={"Retry-After": "30", "x-rate-limit-limit": "50",
                                                "x-rate-limit-interval": "1s", "x-concurrency-limit": "five",
                                                "set-cookie": "secret=1"})
        return httpx.Response(200, json={"results": []})

    client, _ = client_with(handler, contact=ADMIN_CONTACT, openalex_api_key=TEST_OPENALEX_KEY)
    clients.openalex_search(client, "zygomorphic orchid")
    with pytest.raises(LiteratureSourceError, match="rate_limited"):
        clients.crossref_lookup(client, "10.1000/private-doi")
    with pytest.raises(LiteratureSourceError, match="connect_failed"):
        clients.crossref_has_retraction_notice(client, "10.1000/private-doi")
    assert [(e["source"], e["kind"], e["status"], e["error"]) for e in client.trace] == [
        ("openalex", "search", 200, None), ("crossref", "lookup", 429, None),
        ("crossref", "retraction_check", None, "connect_failed")]
    limited = client.trace[1]
    assert limited["retry_after"] == 30.0
    assert limited["rate_limit"] == {"x-rate-limit-limit": 50.0, "x-rate-limit-interval": 1.0}   # numbers only
    text_of_trace = json.dumps(client.trace)
    for leaked in ("zygomorphic", "private-doi", ADMIN_CONTACT, TEST_OPENALEX_KEY, "secret", "cannot reach", "http"):
        assert leaked not in text_of_trace
    assert all(isinstance(e["elapsed_ms"], int) for e in client.trace)


def test_the_trace_is_capped():
    client, _ = client_with(lambda request: httpx.Response(200, json={}), cap=500)
    for _ in range(literature_http.MAX_TRACE + 5):
        client.get("openalex", "/works", {})
    assert len(client.trace) == literature_http.MAX_TRACE


class StepClock:
    """A clock that a request handler can advance (simulated network latency)."""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_list_queries_get_a_wider_interval_measured_from_the_end_of_the_previous_reply():
    clock = StepClock()

    def slow(request):
        clock.now += 0.8                                              # each reply takes 0.8 s
        return httpx.Response(200, json={})

    sleeps = []
    for contact, lookup_gap, list_gap in ((None, 1.0, 1.5), (ADMIN_CONTACT, 0.4, 0.5)):
        sleeps.clear()
        client = LiteratureClient(contact_email=contact, max_requests=10, transport=httpx.MockTransport(slow),
                                  sleep=lambda s: (sleeps.append(round(s, 3)), setattr(clock, "now", clock.now + s)),
                                  clock=clock)
        clients.crossref_lookup(client, "10.1000/a")
        clients.crossref_has_retraction_notice(client, "10.1000/a")   # list query right after the reply
        clients.crossref_lookup(client, "10.1000/b")
        clients.crossref_search(client, "viva rehearsal")
        # Measured from the END of each reply, so the 0.8 s latency does not shorten any gap.
        assert sleeps == [list_gap, lookup_gap, list_gap]
    assert {s.name: (s.min_query_interval_seconds, s.min_query_interval_with_contact)
            for s in (literature_sources.CROSSREF, literature_sources.OPENALEX)} == \
        {"crossref": (1.5, 0.5), "openalex": (0.15, 0.15)}


def test_crossref_is_paced_and_gets_the_admin_contact_only_if_configured():
    seen = []
    handler = lambda request: (seen.append(request), httpx.Response(200, json={}))[1]   # noqa: E731
    client, sleeps = client_with(handler)
    client.get("crossref", "/works", {"q": "1"})
    client.get("crossref", "/works", {"q": "2"})
    assert sleeps and max(sleeps) <= 1.0 and "mailto" not in str(seen[0].url)
    client, _ = client_with(handler, contact=ADMIN_CONTACT)
    client.get("crossref", "/works", {})
    client.get("openalex", "/works", {})
    assert f"mailto={ADMIN_CONTACT}".replace("@", "%40") in str(seen[-2].url)
    assert "mailto" not in str(seen[-1].url)                                     # OpenAlex documents no polite pool
    assert all(r.headers["user-agent"] == "ThesisGuard-literature/1.0" for r in seen)


# --- API and job, end to end ---------------------------------------------------------------------------


def test_the_plan_needs_an_analysis_and_sends_nothing(client, sources):
    headers = make_student(client)
    document_id = processed(client, headers)
    response = client.post(f"{API}/{document_id}/literature/plan", headers=headers)
    assert response.status_code == 409 and response.json()["error"]["code"] == "ANALYSIS_REQUIRED"
    assert sources.requests == []


def test_plan_then_approval_then_search_records_provenance(client, sources, analysed):
    headers, document_id = analysed
    plan = client.post(f"{API}/{document_id}/literature/plan", headers=headers).json()
    assert plan["acknowledgement_required"] and "reveal your research topic" in plan["warning"]
    assert plan["queries"] and sources.requests == []                          # planning is local
    queries = [q["query"] for q in plan["queries"]]
    accepted = approve(client, headers, document_id, queries)
    assert accepted.status_code == 202 and accepted.json()["status"] == "queued"
    run_literature_jobs()

    search = client.get(f"{API}/{document_id}/literature/searches/{accepted.json()['search_id']}",
                        headers=headers).json()
    assert search["status"] == "succeeded" and search["requests_made"] == len(sources.requests)
    view = client.get(f"{API}/{document_id}/literature", headers=headers).json()
    by_doi = {w["doi"]: w for w in view["works"]}
    assert by_doi["10.1000/abc"]["sources"] == ["crossref", "openalex"]        # merged
    assert by_doi["10.1000/abc"]["usable_as_evidence"] and by_doi["10.1000/def"]["verification"] == "crossref_verified"
    no_doi = [w for w in view["works"] if w["doi"] is None][0]
    assert no_doi["verification"] == "unverified" and not no_doi["usable_as_evidence"]
    assert by_doi["10.1000/abc"]["found_by"] and all(h["rank"] >= 1 for h in by_doi["10.1000/abc"]["found_by"])
    assert len(by_doi["10.1000/abc"]["abstract_excerpt"] or "") <= 300


def test_only_the_approved_terms_are_ever_sent(client, sources, analysed, monkeypatch):
    headers, document_id = analysed
    monkeypatch.setattr(settings, "literature_contact_email", ADMIN_CONTACT)
    approve(client, headers, document_id, ["rehearsal viva confidence", "oral defence anxiety"])
    run_literature_jobs()
    allowed_queries = {"rehearsal viva confidence", "oral defence anxiety"}
    student_email = None
    with SessionLocal() as db:
        student_email = db.execute(text("SELECT email FROM users ORDER BY id DESC LIMIT 1")).scalar()
    for request in sources.requests:
        assert request.url.host in ("api.openalex.org", "api.crossref.org") and request.url.scheme == "https"
        params = parse_qs(urlsplit(str(request.url)).query)
        assert set(params) <= {"search.title_and_abstract", "per_page", "select", "query.bibliographic", "rows",
                               "filter", "mailto"}
        for name in ("search.title_and_abstract", "query.bibliographic"):
            if name in params:
                assert params[name][0] in allowed_queries
        if "mailto" in params:
            assert request.url.host == "api.crossref.org" and params["mailto"] == [ADMIN_CONTACT]
        url = str(request.url)
        assert student_email not in url and "Bearer" not in str(request.headers)
        for sentence in VIVA.facts.values():
            assert sentence.split(".")[0][:30] not in url                    # no thesis sentence fragments
        if request.url.path.startswith("/works/"):                            # lookups only for result DOIs
            assert request.url.raw_path.split(b"?")[0].endswith(b"10.1000%2Fdef")


def test_retracted_works_are_flagged_and_never_usable(client, sources, analysed):
    headers, document_id = analysed
    sources.openalex[1]["is_retracted"] = True                               # 10.1000/def
    sources.retracted_dois.add("10.1000/abc")                                # a Crossref retraction notice
    approve(client, headers, document_id)
    run_literature_jobs()
    works = {w["doi"]: w for w in client.get(f"{API}/{document_id}/literature", headers=headers).json()["works"]}
    assert works["10.1000/def"]["retracted"] and not works["10.1000/def"]["usable_as_evidence"]
    assert works["10.1000/abc"]["retracted"] and not works["10.1000/abc"]["usable_as_evidence"]


def test_search_is_refused_while_disabled_refused_acknowledgement_or_invalid(client, sources, analysed, monkeypatch):
    headers, document_id = analysed
    # Since 2026-12-04 the acknowledgement is optional (no consent step); an explicit false is still refused.
    refused = client.post(f"{API}/{document_id}/literature/searches", headers=headers,
                          json={"queries": ["viva rehearsal"], "acknowledge_topic_disclosure": False})
    assert refused.status_code == 422
    no_ack = client.post(f"{API}/{document_id}/literature/searches", headers=headers,
                         json={"queries": ["viva rehearsal"]})
    assert no_ack.status_code == 202
    verbatim = approve(client, headers, document_id, ["We recruited forty doctoral candidates"])
    assert verbatim.status_code == 422 and verbatim.json()["error"]["code"] == "SEARCH_TERMS_VERBATIM"
    assert "recruited" not in verbatim.text                                      # the query is never echoed
    monkeypatch.setattr(settings, "literature_search_enabled", False)
    disabled = approve(client, headers, document_id)
    assert disabled.status_code == 503 and disabled.json()["error"]["code"] == "LITERATURE_SEARCH_DISABLED"
    assert sources.requests == []


def test_a_queued_search_does_nothing_if_search_was_disabled_meanwhile(client, sources, analysed, monkeypatch):
    headers, document_id = analysed
    search_id = approve(client, headers, document_id).json()["search_id"]
    monkeypatch.setattr(settings, "literature_search_enabled", False)
    run_literature_jobs()
    view = client.get(f"{API}/{document_id}/literature/searches/{search_id}", headers=headers).json()
    assert (view["status"], view["error_code"]) == ("failed", "literature_search_disabled") and sources.requests == []


def test_source_failures_fail_the_search_cleanly(client, sources, analysed):
    headers, document_id = analysed
    sources.override = lambda request: httpx.Response(503)
    search_id = approve(client, headers, document_id).json()["search_id"]
    run_literature_jobs()
    view = client.get(f"{API}/{document_id}/literature/searches/{search_id}", headers=headers).json()
    assert (view["status"], view["error_code"]) == ("failed", "http_503")
    assert client.get(f"{API}/{document_id}/literature", headers=headers).json()["works"] == []


def test_owner_only_and_authentication(client, sources, analysed):
    headers, document_id = analysed
    stranger = make_student(client)
    assert client.post(f"{API}/{document_id}/literature/plan", headers=stranger).status_code == 404
    assert approve(client, stranger, document_id).status_code == 404
    assert client.get(f"{API}/{document_id}/literature", headers=stranger).status_code == 404
    assert client.delete(f"{API}/{document_id}/literature", headers=stranger).status_code == 404
    assert client.get(f"{API}/{document_id}/literature").status_code == 401


# --- Retention, deletion, lifecycle -----------------------------------------------------------------------


def work_rows(document_id):
    with SessionLocal() as db:
        return list(db.scalars(select(LiteratureWork).where(LiteratureWork.document_id == document_id)))


def test_retention_timestamps_follow_the_documented_policy(client, sources, analysed):
    headers, document_id = analysed
    approve(client, headers, document_id)
    run_literature_jobs()
    first = {w.doi: (w.first_retrieved_at, w.last_retrieved_at) for w in work_rows(document_id)}
    assert all(a == b for a, b in first.values())                            # set together on first storage

    sources.override = lambda request: httpx.Response(503)                     # a FAILED search: no update
    approve(client, headers, document_id)
    run_literature_jobs()
    assert {w.doi: (w.first_retrieved_at, w.last_retrieved_at) for w in work_rows(document_id)} == first
    client.get(f"{API}/{document_id}/literature", headers=headers)              # reads: no update
    assert {w.doi: (w.first_retrieved_at, w.last_retrieved_at) for w in work_rows(document_id)} == first

    sources.override = None                                                    # a SUCCESSFUL search: last only
    approve(client, headers, document_id)
    run_literature_jobs()
    again = {w.doi: (w.first_retrieved_at, w.last_retrieved_at) for w in work_rows(document_id)}
    assert all(again[d][0] == first[d][0] and again[d][1] > first[d][1] for d in first)

    with SessionLocal() as db, db.begin():                                     # age everything past retention
        old = datetime.now(timezone.utc) - timedelta(days=181)
        db.execute(update(LiteratureWork).where(LiteratureWork.document_id == document_id).values(last_retrieved_at=old))
        db.execute(update(LiteratureSearch).where(LiteratureSearch.document_id == document_id).values(finished_at=old))
    session = ImmediateSessionLocal()
    with session.begin():
        assert purge_expired_in_session(session, datetime.now(timezone.utc), 1000) > 0
    session.close()
    assert work_rows(document_id) == []


def test_deleting_literature_and_the_document_removes_everything(client, sources, analysed):
    headers, document_id = analysed
    approve(client, headers, document_id)
    run_literature_jobs()
    assert work_rows(document_id)
    deleted = client.delete(f"{API}/{document_id}/literature", headers=headers)
    assert deleted.status_code == 200 and deleted.json()["works_deleted"] > 0 and work_rows(document_id) == []
    approve(client, headers, document_id)
    run_literature_jobs()
    assert work_rows(document_id)                                              # a second search, stored
    assert client.delete(f"{API}/{document_id}", headers=headers).status_code == 204   # the document itself
    with SessionLocal() as db:
        assert db.scalar(select(LiteratureSearchHit).where(LiteratureSearchHit.document_id == document_id)) is None
    assert work_rows(document_id) == []


def test_deleting_literature_cancels_an_active_search(client, sources, analysed):
    headers, document_id = analysed
    search_id = approve(client, headers, document_id).json()["search_id"]
    client.delete(f"{API}/{document_id}/literature", headers=headers)
    run_literature_jobs()
    assert sources.requests == []
    with SessionLocal() as db:
        assert db.get(LiteratureSearch, search_id) is None
        assert db.scalar(select(AnalysisJob.status).where(AnalysisJob.kind == "literature",
                                                          AnalysisJob.document_id == document_id)) == "cancelled"


def test_a_literature_only_worker_never_claims_analysis_jobs(client, sources, analysed):
    headers, document_id = analysed
    fake = FakeProvider()
    app.dependency_overrides[get_analysis_service] = lambda: build_service(fake)
    job_id = request(client, headers, document_id, ["methodology"]).json()["job_id"]
    app.dependency_overrides.pop(get_analysis_service, None)
    assert jobs.run_next_job(None, control=jobs.WorkerControl(("literature",))) is False
    with SessionLocal() as db:
        assert db.get(AnalysisJob, job_id).status == "queued"


def test_a_stale_worker_never_saves_literature_results(client, sources, analysed, monkeypatch):
    headers, document_id = analysed
    approve(client, headers, document_id)
    real_collect = literature_runner.collect

    def reclaimed_meanwhile(*args, **kwargs):
        result = real_collect(*args, **kwargs)
        with engine.begin() as connection:                                     # another worker takes over
            connection.execute(text("UPDATE analysis_jobs SET owner_token = :t WHERE kind = 'literature' "
                                    "AND status = 'running'"), {"t": "f" * 32})
        return result

    monkeypatch.setattr(literature_runner, "collect", reclaimed_meanwhile)
    jobs.run_next_job(None, control=jobs.WorkerControl(("literature",)))
    assert work_rows(document_id) == []


def test_shutdown_hands_a_search_back_and_repeated_crashes_fail_it(client, sources, analysed):
    headers, document_id = analysed
    search_id = approve(client, headers, document_id).json()["search_id"]
    control = jobs.WorkerControl(("literature",))
    sources.override = lambda request: (control.stop.set(), httpx.Response(200, json={"results": []}))[1]
    jobs.run_next_job(None, control=control)
    with SessionLocal() as db:
        assert db.get(LiteratureSearch, search_id).status == "queued"
        assert db.scalar(select(AnalysisJob.status).where(AnalysisJob.kind == "literature",
                                                          AnalysisJob.document_id == document_id)) == "queued"
    with engine.begin() as connection:
        connection.execute(text("UPDATE literature_searches SET attempts = 3 WHERE id = :s"), {"s": search_id})
    sources.override = None
    run_literature_jobs()
    with SessionLocal() as db:
        search = db.get(LiteratureSearch, search_id)
        assert (search.status, search.error_code) == ("failed", "repeatedly_interrupted")


def test_queries_and_abstracts_never_reach_the_logs(client, sources, analysed, caplog):
    headers, document_id = analysed
    with caplog.at_level(logging.DEBUG):
        approve(client, headers, document_id, ["zebracrossing confidence"])
        run_literature_jobs()
        client.get(f"{API}/{document_id}/literature", headers=headers)
    ours = " ".join(r.getMessage() for r in caplog.records if r.name.startswith("backend"))
    assert "zebracrossing" not in ours and "Rehearsal improves" not in ours and "Structured rehearsal" not in ours


def test_crossref_retraction_check_uses_the_documented_filter():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"message": {"total-results": 1, "items": []}})

    client, _ = client_with(handler)
    assert clients.crossref_has_retraction_notice(client, "10.1000/abc")
    params = parse_qs(urlsplit(str(seen[0].url)).query)
    assert params["filter"] == ["updates:10.1000/abc,update-type:retraction"] and params["rows"] == ["0"]


# --- Graceful degradation: Crossref refusing VERIFICATION keeps the found works (unverified) ---------------


def crossref_answers(sources, answer):
    """Route Crossref requests through `answer(request, n)` (n = Crossref request number); None = normal reply."""
    count = {"n": 0}

    def handler(request):
        if request.url.host == "api.crossref.org":
            count["n"] += 1
            replaced = answer(request, count["n"])
            if replaced is not None:
                return replaced
        sources.override = None
        try:
            return sources(request)
        finally:
            sources.requests.pop()                                   # recorded once already
            sources.override = handler

    sources.override = handler
    return count


def degraded_setup(sources):
    sources.openalex = [openalex_work("W1", "Rehearsal and viva confidence", "10.1000/abc"),
                        openalex_work("W2", "Oral examination anxiety", "10.1000/def"),
                        openalex_work("W3", "Feedback in doctoral defences", "10.1000/xyz")]
    sources.lookups = {"10.1000/abc": crossref_work("10.1000/abc", "Rehearsal and viva confidence"),
                       "10.1000/def": crossref_work("10.1000/def", "Oral examination anxiety"),
                       "10.1000/xyz": crossref_work("10.1000/xyz", "Feedback in doctoral defences")}


def search_result(client, headers, document_id):
    search_id = approve(client, headers, document_id, sources=["openalex"]).json()["search_id"]
    run_literature_jobs()
    search = client.get(f"{API}/{document_id}/literature/searches/{search_id}", headers=headers).json()
    works = {w["doi"]: w for w in client.get(f"{API}/{document_id}/literature", headers=headers).json()["works"]}
    return search, works


def test_a_rate_limited_lookup_stops_verification_but_keeps_the_found_works(client, sources, analysed, caplog):
    headers, document_id = analysed
    degraded_setup(sources)
    # Crossref: 1 lookup(abc) ok, 2 retraction(abc) ok, 3 lookup(def) -> 429 (no Retry-After: no retry)
    count = crossref_answers(sources, lambda request, n: httpx.Response(429) if n == 3 else None)
    with caplog.at_level(logging.INFO, logger="backend.modules.literature"):
        search, works = search_result(client, headers, document_id)

    assert (search["status"], search["error_code"], search["works_found"]) == \
        ("succeeded", "verification_incomplete", 3)
    assert works["10.1000/abc"]["verification"] == "crossref_verified" and works["10.1000/abc"]["usable_as_evidence"]
    for doi in ("10.1000/def", "10.1000/xyz"):                             # the refused one and every later one
        assert works[doi]["verification"] == "unverified" and not works[doi]["usable_as_evidence"]
    assert count["n"] == 3                                                  # nothing more after the 429
    assert "verification stopped early (rate_limited)" in caplog.text and "10.1000" not in caplog.text


def test_a_failed_retraction_check_leaves_that_work_unverified(client, sources, analysed):
    headers, document_id = analysed
    degraded_setup(sources)
    # 1 lookup(abc) ok, 2 retraction(abc) -> 403: abc is NOT known to be unretracted, so it is not usable
    crossref_answers(sources, lambda request, n: httpx.Response(403) if n == 2 else None)
    search, works = search_result(client, headers, document_id)
    assert (search["status"], search["error_code"]) == ("succeeded", "verification_incomplete")
    assert all(w["verification"] == "unverified" and not w["usable_as_evidence"] for w in works.values())


def test_search_failures_and_other_verification_errors_still_fail_the_search(client, sources, analysed):
    headers, document_id = analysed
    degraded_setup(sources)
    crossref_answers(sources, lambda request, n: httpx.Response(503))      # not a refusal or rate limit
    search, works = search_result(client, headers, document_id)
    assert (search["status"], search["error_code"], works) == ("failed", "http_503", {})

    def openalex_limited(request):
        return httpx.Response(429)
    sources.override = openalex_limited                                     # the SEARCH itself is rate-limited
    search, works = search_result(client, headers, document_id)
    assert (search["status"], search["error_code"], works) == ("failed", "rate_limited", {})


def test_a_complete_verification_records_no_notice(client, sources, analysed):
    headers, document_id = analysed
    degraded_setup(sources)
    search, works = search_result(client, headers, document_id)
    assert (search["status"], search["error_code"]) == ("succeeded", None)
    assert all(w["verification"] == "crossref_verified" for w in works.values())
