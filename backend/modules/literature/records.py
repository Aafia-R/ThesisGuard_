"""
Parsing, normalisation, verification and de-duplication of literature records.

All source text is UNTRUSTED: markup is stripped, control characters removed,
lengths capped. Abstracts may be copyrighted (Crossref) and are shipped by
OpenAlex only as an inverted index "for legal reasons": they are rebuilt,
capped at ABSTRACT_MAX_CHARS, stored per document and shown to the owner only
as a short excerpt.

Verification is METADATA MATCHING, not a judgement of academic quality: a
work is `crossref_verified` when Crossref's record for its DOI has a title
matching ours (normalised similarity >= TITLE_MATCH) and a year within one.
"""

import html
import re
import unicodedata
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher

TITLE_MAX_CHARS = 500
ABSTRACT_MAX_CHARS = 3000
VENUE_MAX_CHARS = 300
URL_MAX_CHARS = 500
MAX_AUTHORS = 20
TITLE_MATCH = 0.90

_DOI = re.compile(r"^10\.\d{4,9}/\S+$")
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")
_CONTROL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]")


def clean_text(value, limit: int) -> str | None:
    if not isinstance(value, str):
        return None
    text = html.unescape(_TAG.sub(" ", value))
    text = _SPACE.sub(" ", _CONTROL.sub("", unicodedata.normalize("NFKC", text))).strip()
    return text[:limit] or None


def normalize_doi(value) -> str | None:
    if not isinstance(value, str):
        return None
    doi = value.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):]
    return doi if _DOI.match(doi) and len(doi) <= 200 else None


def normalize_title(title: str | None) -> str:
    text = unicodedata.normalize("NFKD", title or "").encode("ascii", "ignore").decode().lower()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def title_similarity(a: str | None, b: str | None) -> float:
    x, y = normalize_title(a), normalize_title(b)
    return SequenceMatcher(None, x, y).ratio() if x and y else 0.0


def rebuild_abstract(inverted_index) -> str | None:
    """OpenAlex abstract_inverted_index -> text (word -> list of positions)."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return None
    positions = {}
    for word, indexes in inverted_index.items():
        if isinstance(word, str) and isinstance(indexes, list):
            for index in indexes:
                if isinstance(index, int) and 0 <= index < 20000:
                    positions[index] = word
    return " ".join(positions[i] for i in sorted(positions)) or None


@dataclass(frozen=True)
class Work:
    source: str                          # where this record came from
    doi: str | None
    openalex_id: str | None
    title: str
    year: int | None
    authors: tuple[str, ...]
    venue: str | None
    work_type: str | None
    url: str | None
    abstract: str | None
    abstract_source: str | None
    retracted: bool
    sources: frozenset[str] = field(default_factory=frozenset)

    @property
    def key(self) -> str:
        return f"doi:{self.doi}" if self.doi else (f"openalex:{self.openalex_id}" if self.openalex_id
                                                     else f"title:{normalize_title(self.title)}:{self.year}")


def _year(value) -> int | None:
    return value if isinstance(value, int) and 1000 <= value <= 2100 else None


def _retracted_title(title: str | None) -> bool:
    return bool(title) and normalize_title(title).startswith("retracted")


def parse_openalex(item) -> Work | None:
    if not isinstance(item, dict):
        return None
    title = clean_text(item.get("display_name") or item.get("title"), TITLE_MAX_CHARS)
    openalex_id = item.get("id") if isinstance(item.get("id"), str) and item["id"].startswith(
        "https://openalex.org/W") else None
    if not title or not (openalex_id or item.get("doi")):
        return None
    authors = []
    for authorship in item.get("authorships") or []:
        name = clean_text(((authorship or {}).get("author") or {}).get("display_name"), 200) \
            if isinstance(authorship, dict) else None
        if name:
            authors.append(name)
    location = item.get("primary_location") if isinstance(item.get("primary_location"), dict) else {}
    source = location.get("source") if isinstance(location.get("source"), dict) else {}
    abstract = clean_text(rebuild_abstract(item.get("abstract_inverted_index")), ABSTRACT_MAX_CHARS)
    return Work("openalex", normalize_doi(item.get("doi")), openalex_id[21:] if openalex_id else None, title,
                _year(item.get("publication_year")), tuple(authors[:MAX_AUTHORS]),
                clean_text(source.get("display_name"), VENUE_MAX_CHARS), clean_text(item.get("type"), 50),
                clean_text(location.get("landing_page_url"), URL_MAX_CHARS),
                abstract, "openalex" if abstract else None,
                item.get("is_retracted") is True or _retracted_title(title), frozenset({"openalex"}))


def parse_crossref(item) -> Work | None:
    if not isinstance(item, dict):
        return None
    titles = item.get("title") if isinstance(item.get("title"), list) else []
    title = clean_text(titles[0] if titles else None, TITLE_MAX_CHARS)
    doi = normalize_doi(item.get("DOI"))
    if not title or not doi:
        return None
    authors = []
    for author in item.get("author") or []:
        if isinstance(author, dict):
            name = clean_text(" ".join(p for p in (author.get("given"), author.get("family")) if isinstance(p, str)),
                              200)
            if name:
                authors.append(name)
    year = None
    parts = ((item.get("issued") or {}).get("date-parts") or [[None]]) if isinstance(item.get("issued"), dict) else []
    if parts and isinstance(parts[0], list) and parts[0]:
        year = _year(parts[0][0])
    venues = item.get("container-title") if isinstance(item.get("container-title"), list) else []
    abstract = clean_text(item.get("abstract"), ABSTRACT_MAX_CHARS)
    retraction_notice = any(isinstance(u, dict) and str(u.get("type", "")).lower() == "retraction"
                            for u in item.get("update-to") or [])
    return Work("crossref", doi, None, title, year, tuple(authors[:MAX_AUTHORS]),
                clean_text(venues[0] if venues else None, VENUE_MAX_CHARS), clean_text(item.get("type"), 50),
                clean_text(item.get("URL"), URL_MAX_CHARS), abstract, "crossref" if abstract else None,
                _retracted_title(title) or retraction_notice, frozenset({"crossref"}))


def merge(a: Work, b: Work) -> Work:
    """Combine two records of the same work; never lose a retraction signal or a source."""
    return replace(
        a, doi=a.doi or b.doi, openalex_id=a.openalex_id or b.openalex_id, year=a.year or b.year,
        authors=a.authors or b.authors, venue=a.venue or b.venue, work_type=a.work_type or b.work_type,
        url=a.url or b.url, abstract=a.abstract or b.abstract,
        abstract_source=a.abstract_source if a.abstract else b.abstract_source,
        retracted=a.retracted or b.retracted, sources=a.sources | b.sources)


def same_work(a: Work, b: Work) -> bool:
    if a.doi and b.doi:
        return a.doi == b.doi
    if a.openalex_id and b.openalex_id:
        return a.openalex_id == b.openalex_id
    return (normalize_title(a.title) == normalize_title(b.title) and a.year is not None and a.year == b.year)


def deduplicate(works) -> list[Work]:
    merged: list[Work] = []
    for work in works:
        for index, existing in enumerate(merged):
            if same_work(existing, work):
                merged[index] = merge(existing, work)
                break
        else:
            merged.append(work)
    return merged


def verification(work: Work, crossref_record: Work | None) -> str:
    """'crossref_verified' only when Crossref's record for the DOI matches title and year."""
    if not work.doi or crossref_record is None or crossref_record.doi != work.doi:
        return "unverified"
    if title_similarity(work.title, crossref_record.title) < TITLE_MATCH:
        return "unverified"
    if work.year and crossref_record.year and abs(work.year - crossref_record.year) > 1:
        return "unverified"
    return "crossref_verified"
