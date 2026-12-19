"""
Evidence types.

Supplied context (what a task gives the model):
  SuppliedPage  - one canonical thesis page (DocumentPage.text), classified.
  SuppliedWork  - one retrieved external publication (future research layer).

Output evidence (what a model must cite), the three kinds ThesisGuard keeps
apart:
  ThesisEvidence    - a quote from a supplied page, located mechanically.
  ExternalEvidence  - a reference to a supplied work, with an honest basis.
  examiner/AI reasoning is plain text in task output and is always
  presented as interpretation, never as a verified fact.

In prompts, documents and works are referred to by local labels ("D1",
"W1"), so the provider never sees database ids.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from backend.shared.data_classification import (
    AvailabilityDeclaration,
    ClassifiedText,
    DataClass,
    document_data_class,
    strictest,
)


@dataclass(frozen=True)
class SuppliedPage:
    """
    A thesis page, or an EXCERPT of one: `content` is the canonical page text
    from `start_offset` on (0 = the whole page). Quotes located in an excerpt
    are mapped back to offsets into the full page text.
    """

    document_id: int
    page_number: int
    content: ClassifiedText
    start_offset: int = 0
    is_excerpt: bool = False

    @property
    def data_class(self) -> DataClass:
        return self.content.data_class

    @classmethod
    def excerpt(cls, document_id: int, page_number: int, page_text: str, start: int, end: int,
                declaration: AvailabilityDeclaration = AvailabilityDeclaration.NONE):
        """
        Part of a stored page: page_text[start:end]. Always CONFIDENTIAL via
        document_data_class(), like a whole page.
        """
        if not 0 <= start < end <= len(page_text):
            raise ValueError("excerpt offsets outside the page text")
        content = ClassifiedText(
            page_text[start:end],
            document_data_class(declaration),
            f"document:{document_id}/page:{page_number}/chars:{start}-{end}",
        )
        return cls(document_id, page_number, content, start, True)

    @classmethod
    def from_document_page(cls, page, declaration: AvailabilityDeclaration = AvailabilityDeclaration.NONE):
        """
        From a stored DocumentPage. The effective class comes from
        document_data_class(), which is always CONFIDENTIAL: a student's
        "published" declaration never lowers it.
        """
        content = ClassifiedText(
            page.text,
            document_data_class(declaration),
            f"document:{page.document_id}/page:{page.page_number}",
        )
        return cls(page.document_id, page.page_number, content)


@dataclass(frozen=True)
class SuppliedWork:
    """A retrieved external work. V1 has metadata and abstracts, never full text."""

    work_id: str
    doi: str | None
    title: ClassifiedText
    abstract: ClassifiedText | None = None
    full_text_available: bool = False

    @property
    def data_class(self) -> DataClass:
        parts = [self.title] + ([self.abstract] if self.abstract else [])
        return strictest(*(part.data_class for part in parts))

    @property
    def available_bases(self) -> set[str]:
        bases = {"metadata"}
        if self.abstract is not None:
            bases.add("abstract")
        if self.full_text_available:
            bases.add("full_text")
        return bases


class ThesisEvidence(BaseModel):
    """A quote the model claims appears on a supplied thesis page."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(pattern=r"^D\d{1,3}$")       # local document label
    page_number: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=1000)
    # Character positions are computed by ThesisGuard (grounding.py locates the
    # exact quote in the supplied page text), never requested from a model.
    # SkipJsonSchema hides them from EVERY model-facing schema (the prompt and
    # the provider's response_format): a provider schema lists every property
    # as required, so a model had to write a position and guessed wrong ones
    # (live Gemini diagnostic: offsets_do_not_match_quote). The fields still
    # exist: a provider that sends them anyway is validated here (>= 0) and
    # checked EXACTLY by the grounder, and the grounder fills them in.
    start_offset: SkipJsonSchema[int | None] = Field(default=None, ge=0)
    end_offset: SkipJsonSchema[int | None] = Field(default=None, ge=0)


class ExternalEvidence(BaseModel):
    """
    A reference to a supplied external work. `basis` states what the claim
    rests on: "metadata" (the paper exists and its details match),
    "abstract", or "full_text" (never accepted in V1). A reference only
    shows the paper was supplied; it does not show the paper supports a claim.
    """

    model_config = ConfigDict(extra="forbid")

    work: str = Field(pattern=r"^W\d{1,3}$")          # local work label
    basis: Literal["metadata", "abstract", "full_text"]
    quote: str | None = Field(default=None, max_length=1000)
