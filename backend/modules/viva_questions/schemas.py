from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.modules.viva_questions.categories import ASPECT_QUESTIONS

AspectKey = Literal[tuple(ASPECT_QUESTIONS)]


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    aspects: list[AspectKey] | None = Field(default=None, min_length=1, max_length=7)
    use_literature: bool = True


class ThesisQuote(BaseModel):
    """Explicitly present in the thesis: re-sliced from the CURRENT page text."""
    page_number: int
    quote: str | None                 # None if the text changed (the question is then invalid)


class ExternalReference(BaseModel):
    """Supported by an external work (metadata or abstract basis only)."""
    work_id: int | None
    title: str | None
    doi: str | None
    basis: str
    verification: str | None
    retracted: bool | None


class QuestionView(BaseModel):
    question_id: int
    rank: int | None
    selected: bool
    aspect: str
    category: str
    difficulty: str
    examiner: str
    text: str
    thesis_evidence: list[ThesisQuote]
    external_references: list[ExternalReference]
    examiner_reasoning: str              # AI interpretation, not thesis content
    literature_link: str | None          # AI interpretation
    expected_answer_points: list[str]
    rubric: dict
    follow_ups: list[str]
    valid: bool
    invalid_reasons: list[str]


class QuestionSetView(BaseModel):
    set_id: int
    job_id: int | None
    status: str
    aspects: list[str]
    aspects_done: list[str]
    use_literature: bool
    current_content: bool                # generated from the thesis as it is now
    csp: dict
    relaxed: list[str]
    notices: list[str]
    coverage: dict
    selected_count: int
    attempts: int
    error_code: str | None
    created_at: datetime
    finished_at: datetime | None


class QuestionsView(BaseModel):
    question_set: QuestionSetView | None
    questions: list[QuestionView]
    notice: str = ("Questions are AI-generated. Thesis quotes are re-checked against your current thesis; external "
                   "references only show that a verified work was supplied, not that it supports a claim; the "
                   "examiner reasoning and rubric are interpretation.")


class QuestionsDeleted(BaseModel):
    deleted_questions: int
