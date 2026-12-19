"""OpenAlex and Crossref calls (documented parameters only; see sources.py)."""

from urllib.parse import quote

from backend.modules.literature.http import LiteratureClient
from backend.modules.literature.records import Work, parse_crossref, parse_openalex
from backend.modules.literature.sources import CROSSREF, OPENALEX

OPENALEX_SELECT = ("id,doi,display_name,publication_year,authorships,primary_location,type,"
                   "abstract_inverted_index,is_retracted")


def openalex_search(client: LiteratureClient, query: str) -> list[Work]:
    data = client.get("openalex", "/works", {"search.title_and_abstract": query,
                                             "per_page": OPENALEX.page_size, "select": OPENALEX_SELECT},
                      kind="search")
    results = data.get("results") if isinstance(data.get("results"), list) else []
    return [work for work in (parse_openalex(item) for item in results) if work]


SEMANTIC_RESULTS = 50          # OpenAlex returns at most 50 per page for search.semantic
SEMANTIC_MAX_CHARS = 1400      # OpenAlex refuses longer semantic queries (1,500) without a paid plan


def openalex_semantic_search(client: LiteratureClient, text: str) -> list[Work]:
    """
    OpenAlex semantic search: the text is embedded (Qwen3-Embedding) and works are returned by meaning,
    most similar first, not by shared words.
    """
    data = client.get("openalex", "/works", {"search.semantic": text[:SEMANTIC_MAX_CHARS],
                                             "per_page": SEMANTIC_RESULTS, "select": OPENALEX_SELECT},
                      kind="search")
    results = data.get("results") if isinstance(data.get("results"), list) else []
    return [work for work in (parse_openalex(item) for item in results) if work]


def crossref_search(client: LiteratureClient, query: str) -> list[Work]:
    data = client.get("crossref", "/works", {"query.bibliographic": query, "rows": CROSSREF.page_size},
                      kind="search")
    message = data.get("message") if isinstance(data.get("message"), dict) else {}
    items = message.get("items") if isinstance(message.get("items"), list) else []
    return [work for work in (parse_crossref(item) for item in items) if work]


def crossref_lookup(client: LiteratureClient, doi: str) -> Work | None:
    data = client.get("crossref", f"/works/{quote(doi, safe='')}", {}, kind="lookup")
    message = data.get("message") if isinstance(data.get("message"), dict) else None
    return parse_crossref(message) if message else None


def crossref_has_retraction_notice(client: LiteratureClient, doi: str) -> bool:
    """Documented filters: a retraction NOTICE that updates this DOI."""
    data = client.get("crossref", "/works", {"filter": f"updates:{doi},update-type:retraction", "rows": 0},
                      kind="retraction_check")
    message = data.get("message") if isinstance(data.get("message"), dict) else {}
    total = message.get("total-results")
    if isinstance(total, int):
        return total > 0
    return bool(message.get("items"))
