"""Provider-independent request/response types."""

from dataclasses import dataclass, field
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class AIMessage:
    role: Role
    content: str


@dataclass(frozen=True)
class AIRequest:
    """Everything a provider receives. Nothing else is ever sent."""

    model: str                      # the provider's own model name
    messages: tuple[AIMessage, ...]
    max_output_tokens: int
    temperature: float | None       # None when the model does not support it
    timeout_seconds: float          # read timeout; connect/write have their own
    response_format: Literal["json_schema_strict", "json_schema", "json_object", "none"]
    json_schema: dict | None = None  # the PROVIDER schema (see schema_dialects.py)
    options: dict = field(default_factory=dict)   # allow-listed, from the catalog


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class RateLimitInfo:
    """
    Provider-independent view of live rate-limit headers. Only fields a
    provider's documented headers actually report are filled in.
    """

    limit_requests_day: int | None = None
    remaining_requests_day: int | None = None
    reset_requests_seconds: float | None = None
    limit_tokens_minute: int | None = None
    remaining_tokens_minute: int | None = None
    reset_tokens_seconds: float | None = None


@dataclass(frozen=True)
class AIResponse:
    text: str
    model: str
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"
    # True if the provider returned tool/function calls. ThesisGuard never
    # offers tools, so any tool call is rejected.
    tool_calls: bool = False
    rate_limits: RateLimitInfo | None = None
