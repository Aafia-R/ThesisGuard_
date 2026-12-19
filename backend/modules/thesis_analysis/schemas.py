from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.modules.thesis_analysis.aspects import ASPECTS

AspectName = Literal[tuple(ASPECTS)]


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    aspects: list[AspectName] | None = Field(default=None, min_length=1, max_length=len(ASPECTS))


class RunSummary(BaseModel):
    aspect: str
    status: str
    error_code: str | None
    started_at: datetime
    finished_at: datetime | None


class JobView(BaseModel):
    job_id: int
    status: str
    aspects: list[str]
    aspects_done: int
    error_code: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    # True while the job is 'running' but its lease has expired: its worker
    # stopped (crash or hang). It will be reclaimed by a worker, or can be
    # cleared by deleting the analysis.
    lease_expired: bool
    runs: list[RunSummary]


class EvidenceView(BaseModel):
    """A quote located mechanically in the CURRENT thesis text. Not proof of the statement."""

    page_number: int
    page_label: str | None
    start_offset: int
    end_offset: int
    quote: str | None                     # re-sliced from the current text; null if it no longer matches
    section_label: str | None             # the section owning the quote, computed now
    match: str                            # exact | whitespace
    role: str
    location_valid: bool                  # the stored hash still matches the text at these offsets
    semantic_support: Literal["not_evaluated"] = "not_evaluated"


class ItemView(BaseModel):
    kind: str
    statement: str                        # AI-generated interpretation, not a verified fact
    status: str                           # stated | inferred | contradictory | uncertain | missing | not_assessed
    reasoning: str | None
    model_confidence: str | None          # the model's own label; NOT a calibrated probability
    evidence: list[EvidenceView]


class AspectView(BaseModel):
    aspect: str
    label: str
    model_key: str | None
    analysed_at: datetime | None
    structure_changed_since: bool         # sections were re-detected after this analysis
    coverage: dict | None                 # deterministic counts: what was and was not supplied
    items: list[ItemView]


class AnalysisView(BaseModel):
    document_id: int
    aspects: list[AspectView]
    latest_attempts: list[RunSummary]     # most recent attempt per aspect, any outcome
    notice: str = ("Statements are AI-generated interpretations of your thesis. Each quote was "
                   "located in your text mechanically; whether it actually supports the statement "
                   "has NOT been evaluated. Model confidence is the model's own label, not a probability.")


class AnalysisDeleted(BaseModel):
    deleted_items: int
