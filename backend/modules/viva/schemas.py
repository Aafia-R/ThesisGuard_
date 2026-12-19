from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from backend.modules.viva.models import MAX_ANSWER_CHARS


class StartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_turns: int = Field(default=10, ge=1, le=20)


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turn_id: int = Field(ge=1)
    answer: str = Field(min_length=1, max_length=MAX_ANSWER_CHARS)


class TurnView(BaseModel):
    turn_id: int
    position: int
    kind: str                           # question | follow_up
    question_id: int
    aspect: str
    examiner: str
    prompt: str
    why_chosen: dict                    # Expectimax: expected value and the alternatives considered
    answer: str | None
    evaluation_status: str
    outcome: str | None
    addressed_points: list[int] | None
    feedback: str | None                # AI evaluator's feedback (interpretation)
    acknowledged_limitation: bool | None
    mastery_before: float | None
    mastery_after: float | None
    error_code: str | None


class SessionView(BaseModel):
    session_id: int
    set_id: int
    status: str
    current_turn: TurnView | None
    turns: list[TurnView]
    mastery: dict
    turns_used: int
    max_turns: int
    notices: list[str]
    created_at: datetime
    finished_at: datetime | None


class SessionSummary(BaseModel):
    session_id: int
    status: str
    turns_used: int
    created_at: datetime
    finished_at: datetime | None


class ReportView(BaseModel):
    session_id: int
    status: str
    report: dict


class VivaDeleted(BaseModel):
    deleted_sessions: int
