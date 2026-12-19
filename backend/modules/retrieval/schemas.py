from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SegmentView(BaseModel):
    page_number: int
    page_label: str | None
    start_offset: int
    end_offset: int


class SearchRequest(BaseModel):
    """
    The search query travels in the request BODY, never in the URL: URLs end
    up in access logs, browser history and proxies, and a query is something
    the student typed about their thesis.
    """

    model_config = ConfigDict(extra="forbid")

    q: str = Field(min_length=1, max_length=500)
    k: int = Field(default=10, ge=1, le=50)
    kinds: list[str] | None = Field(default=None, max_length=10)   # checked against KINDS by the route


class SearchHit(BaseModel):
    """A retrieval candidate: shared words and/or meaning with the query, NOT proof of anything."""

    rank: int
    score: float                 # hybrid: RRF score; bm25 mode: BM25 score. Comparable only within one search
    chunk_index: int
    kind: str
    section_label: str | None
    section_type: str | None
    segments: list[SegmentView]
    snippet: str


class SearchResponse(BaseModel):
    query_terms: int
    kinds: list[str]
    mode: str = "bm25"           # "hybrid" (BM25 + embeddings, RRF) or "bm25" (model unavailable)
    results: list[SearchHit]


class IndexStatusResponse(BaseModel):
    status: str                  # current | stale | missing | failed
    chunk_count: int
    chunks_by_kind: dict[str, int]
    eligible_char_count: int
    chunker_version: int | None
    current_chunker_version: int
    built_at: datetime | None
