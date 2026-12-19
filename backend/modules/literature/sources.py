"""
Literature sources: configuration and documented facts (checked 2026-11-25).

OpenAlex (help.openalex.org; docs.openalex.org redirects there)
  * base https://api.openalex.org; data "CC0"; basic use free, an API key is
    optional ("A free API key raises your daily budget 10x"), required only
    for cursor paging past the first page (ThesisGuard reads one page).
  * limits: 10 requests/s without a key; dollar-based daily budget; 429 with
    Retry-After ("usually 1") when exceeded.
  * no polite pool / mailto is documented, so no contact is sent.
  * search: `search.title_and_abstract=` (the `field.search` filter form is
    "no longer recommended"); `per_page` 1-100; `select=` root fields only.
  * abstracts: "OpenAlex does not ship plaintext abstracts for legal
    reasons; reconstruct the abstract from the index".
  * `is_retracted`: true when Retraction Watch, Crossref or PubMed records a
    retraction, or the title starts "Retracted".

Crossref (www.crossref.org/documentation/retrieve-metadata/rest-api/)
  * base https://api.crossref.org; no sign-up; public pool 1 query/s and 5
    DOI lookups/s with concurrency 1; polite pool ("Include your email
    address in the mailto parameter") 3 queries/s, 10 lookups/s; 429 when
    limited, 403 when blocked.
  * metadata mostly free of copyright, but "Some abstracts ... may be subject
    to copyright by publishers or authors".
  * retractions are separate update notices (`update-to` with type
    "retraction" on the NOTICE); documented filters `updates:{doi}` and
    `update-type:retraction` find a notice for a DOI.
  * NOT verifiable from current docs (Swagger UI is script-only, the GitHub
    README is deprecated): the full `select` field list and the `rows`
    maximum. ThesisGuard therefore does not use `select` with Crossref and
    keeps `rows` small, with a response-size limit.

ThesisGuard is conservative: one request at a time, paced below the
documented rates, at most one Retry-After honoured (up to 10 s).
Pacing is measured from the END of the previous reply. Crossref list queries
(searches and the retraction filter) have their own, wider interval: 1.5 s in
the public pool (documented 1/s) and 0.5 s with a contact (documented 3/s).
DOI lookups keep 1.0 s (documented 5/s) and 0.4 s (10/s). Added 2026-11-26
after a live run met HTTP 429 with list queries paced exactly at 1/s.
"""

from dataclasses import dataclass

DOCS_CHECKED = "2026-11-25"


@dataclass(frozen=True)
class Source:
    name: str
    base_url: str
    host: str
    min_interval_seconds: float          # pacing between requests (no concurrency)
    min_interval_with_contact: float
    page_size: int
    terms_url: str
    min_query_interval_seconds: float = 0.0       # list queries (search, retraction filter)
    min_query_interval_with_contact: float = 0.0


OPENALEX = Source("openalex", "https://api.openalex.org", "api.openalex.org",
                  min_interval_seconds=0.15, min_interval_with_contact=0.15, page_size=10,
                  terms_url="https://help.openalex.org/how-to-use-the-api/api-overview",
                  min_query_interval_seconds=0.15, min_query_interval_with_contact=0.15)
CROSSREF = Source("crossref", "https://api.crossref.org", "api.crossref.org",
                  min_interval_seconds=1.0, min_interval_with_contact=0.4, page_size=10,
                  terms_url="https://www.crossref.org/documentation/retrieve-metadata/rest-api/",
                  min_query_interval_seconds=1.5, min_query_interval_with_contact=0.5)
SOURCES = {source.name: source for source in (OPENALEX, CROSSREF)}

TIMEOUT_SECONDS = 20.0
MAX_RESPONSE_BYTES = 2_000_000
MAX_RETRY_AFTER_SECONDS = 10.0
USER_AGENT = "ThesisGuard-literature/1.0"
