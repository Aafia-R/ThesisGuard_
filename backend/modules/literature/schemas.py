from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PlannedQuery(BaseModel):
    aspect: str
    query: str
    terms: list[str]


class SearchPlan(BaseModel):
    queries: list[PlannedQuery]
    sources: list[str]
    warning: str                                   # topic-disclosure warning: must be acknowledged
    acknowledgement_required: bool = True


class SearchRequest(BaseModel):
    """Explicit approval of the EXACT queries to send (after reviewing the plan)."""

    model_config = ConfigDict(extra="forbid")

    queries: list[str] = Field(min_length=1, max_length=7)
    sources: list[Literal["openalex", "crossref"]] = Field(default=["openalex", "crossref"], min_length=1,
                                                           max_length=2)
    # Kept for API compatibility; no longer required (the consent step was removed
    # 2026-12-04). A client may still send true; false is refused.
    acknowledge_topic_disclosure: Literal[True] = True


class SearchView(BaseModel):
    search_id: int
    job_id: int | None
    status: str
    queries: list[str]
    sources: list[str]
    works_found: int
    requests_made: int
    attempts: int
    error_code: str | None
    approved_at: datetime
    finished_at: datetime | None


class FoundBy(BaseModel):
    search_id: int
    query_index: int
    source: str
    rank: int


class WorkView(BaseModel):
    work_id: int
    title: str
    authors: list[str]
    year: int | None
    venue: str | None
    work_type: str | None
    doi: str | None
    url: str | None
    openalex_id: str | None
    verification: str                              # crossref_verified = metadata matched; NOT a quality judgement
    retracted: bool
    usable_as_evidence: bool                       # verified and not retracted
    sources: list[str]
    abstract_excerpt: str | None                   # short excerpt only (abstracts may be copyrighted)
    abstract_truncated: bool
    abstract_source: str | None
    found_by: list[FoundBy]
    first_retrieved_at: datetime
    last_retrieved_at: datetime


class LiteratureView(BaseModel):
    searches: list[SearchView]
    works: list[WorkView]
    notice: str = ("Works were found by keyword search in OpenAlex and Crossref. 'crossref_verified' means the "
                   "metadata matched Crossref's record for the DOI; it says nothing about the quality or "
                   "relevance of the work. Only verified, non-retracted works can be used as evidence.")


class LiteratureDeleted(BaseModel):
    works_deleted: int
