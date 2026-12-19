"""
Task specifications and the closed task registry.

A task is the ONLY way to use a model. It fixes the role, the allowed inputs,
the output schema and the guardrail policy. There is no free-form prompt
entry point anywhere in ThesisGuard.

Registration enforces two structural rules:
  * Input models may not contain plain `str` fields. All text must arrive as
    ClassifiedText / SuppliedPage / SuppliedWork, declared with pydantic's
    InstanceOf so a dict can never be coerced into a (possibly lower) class.
  * Output models (and every nested model) must forbid extra fields.

The production registry is empty in CP5. Real tasks (thesis analysis,
question generation, answer evaluation, examiner personas) are registered in
their own checkpoints with real prompts and schemas.
"""

import enum
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, InstanceOf

from backend.ai.errors import AITaskNotConfiguredError
from backend.ai.evidence import SuppliedPage, SuppliedWork
from backend.shared.data_classification import ClassifiedText

CLASSIFIED_TYPES = (ClassifiedText, SuppliedPage, SuppliedWork)


@dataclass(frozen=True)
class GuardrailPolicy:
    require_thesis_evidence: bool = True     # every output item must cite a located quote
    allow_external_evidence: bool = False    # V1 tasks: only works supplied to the task
    on_ungrounded: Literal["drop", "reject"] = "drop"
    min_grounded_items: int = 1
    min_quote_chars: int = 20                # trivial quotes ("the") prove nothing
    min_quote_words: int = 4
    reject_citations_in_free_text: bool = True


@dataclass(frozen=True)
class TaskSpec:
    name: str
    version: int                             # bump whenever prompt or schema changes
    role: str
    responsibilities: tuple[str, ...]
    prohibited: tuple[str, ...]
    purpose: str                             # consent purpose, e.g. "viva_preparation"
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    # Builds task instructions from NON-content parameters only. Content is
    # always rendered by prompts.py inside the untrusted-data envelope.
    build_instructions: Callable[[BaseModel], str]
    guardrails: GuardrailPolicy = field(default_factory=GuardrailPolicy)
    needs_structured_output: bool = True
    max_output_tokens: int = 1500
    temperature: float = 0.2
    timeout_seconds: float = 120.0
    max_retry_wait_seconds: float = 10.0     # longest Retry-After we will honour
    enabled: bool = True


# Background jobs (analysis, questions, answer evaluation) may wait for the provider's
# per-minute window instead of failing: free plans (e.g. Groq, about 8,000 tokens per
# minute) cannot take several large prompts in one minute. Waiting sends nothing, and the
# job's heartbeat budget includes this wait (thesis_analysis/jobs.py lease_for).
PROVIDER_MINUTE_WAIT_SECONDS = 65.0


class TaskDefinitionError(ValueError):
    pass


def _has_instance_of(metadata) -> bool:
    return any(isinstance(item, InstanceOf) for item in metadata)


def _check_input_annotation(annotation, where: str, instance_checked: bool = False) -> None:
    origin = typing.get_origin(annotation)

    if origin is Annotated:
        base, *metadata = typing.get_args(annotation)
        _check_input_annotation(base, where, instance_checked or _has_instance_of(metadata))
        return

    if origin is Literal or annotation in (int, float, bool, type(None)):
        return
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return
    if annotation is str:
        raise TaskDefinitionError(
            f"{where}: plain str is not allowed in task inputs; use InstanceOf[ClassifiedText]"
        )
    if isinstance(annotation, type) and issubclass(annotation, CLASSIFIED_TYPES):
        if not instance_checked:
            raise TaskDefinitionError(
                f"{where}: declare classified inputs with InstanceOf[...] so they cannot be coerced"
            )
        return
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        _check_input_model(annotation, where)
        return
    if origin in (list, tuple, typing.Union, types.UnionType):
        for arg in typing.get_args(annotation):
            if arg is not Ellipsis:
                _check_input_annotation(arg, where, instance_checked)
        return

    raise TaskDefinitionError(f"{where}: unsupported input type {annotation!r}")


def _check_input_model(model: type[BaseModel], where: str) -> None:
    for name, field_info in model.model_fields.items():
        # For a top-level field pydantic moves Annotated metadata (such as
        # InstanceOf) into field_info.metadata; nested ones stay in the type.
        _check_input_annotation(
            field_info.annotation, f"{where}.{name}", _has_instance_of(field_info.metadata)
        )


def _check_output_model(model: type[BaseModel], where: str) -> None:
    if model.model_config.get("extra") != "forbid":
        raise TaskDefinitionError(f"{where}: output models must set extra='forbid'")
    for name, field_info in model.model_fields.items():
        for nested in _nested_models(field_info.annotation):
            _check_output_model(nested, f"{where}.{name}")


def _nested_models(annotation):
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    for arg in typing.get_args(annotation):
        yield from _nested_models(arg)


class TaskRegistry:
    def __init__(self):
        self._tasks: dict[str, TaskSpec] = {}

    def register(self, spec: TaskSpec) -> TaskSpec:
        if spec.name in self._tasks:
            raise TaskDefinitionError(f"task {spec.name!r} is already registered")
        _check_input_model(spec.input_model, f"{spec.name}.input")
        _check_output_model(spec.output_model, f"{spec.name}.output")
        self._tasks[spec.name] = spec
        return spec

    def get(self, name: str) -> TaskSpec:
        spec = self._tasks.get(name)
        if spec is None or not spec.enabled:
            raise AITaskNotConfiguredError(f"task {name!r} is not registered or not enabled")
        return spec

    def names(self) -> list[str]:
        return sorted(self._tasks)

    def specs(self) -> list[TaskSpec]:
        return [self._tasks[name] for name in sorted(self._tasks)]


# The production registry: intentionally empty in CP5.
TASKS = TaskRegistry()
