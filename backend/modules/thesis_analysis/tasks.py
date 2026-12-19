"""
The seven thesis-analysis tasks: closed TaskSpecs registered in the
production task registry (backend/ai/tasks.py TASKS). Purpose:
'thesis_analysis', so every call goes through consent, the policy engine,
the usage gate (T1) and transmission records exactly like any other task.

Input: only classified excerpts of canonical page text (SuppliedPage with an
offset). Instructions are fixed per aspect and contain no thesis content.

Output (strict, extra fields forbidden): items of the aspect's kinds. The
model must quote the thesis exactly; quotes are located mechanically
(grounding.py) and the status rules (rules.py) are enforced in code after
that. Statements and reasoning are interpretation, never verified facts.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, InstanceOf, create_model

from backend.ai.evidence import SuppliedPage, ThesisEvidence
from backend.ai.tasks import PROVIDER_MINUTE_WAIT_SECONDS, TASKS, GuardrailPolicy, TaskRegistry, TaskSpec
from backend.modules.thesis_analysis.aspects import ASPECTS, CONFIDENCES, MODEL_STATUSES, Aspect

TASK_VERSION = 2   # 2: evidence offsets no longer in the model-facing schema (computed by ThesisGuard)
MAX_ITEMS = 12
MAX_EVIDENCE = 4
MAX_OUTPUT_TOKENS = 1500


class AnalysisInput(BaseModel):
    excerpts: list[InstanceOf[SuppliedPage]]


def _output_model(aspect: Aspect) -> type[BaseModel]:
    name = "".join(part.title() for part in aspect.key.split("_"))
    item = create_model(
        f"{name}Item",
        __config__=ConfigDict(extra="forbid"),
        kind=(Literal[aspect.kinds], ...),
        statement=(str, Field(min_length=1, max_length=600)),
        status=(Literal[MODEL_STATUSES], ...),
        evidence=(list[ThesisEvidence], Field(default_factory=list, max_length=MAX_EVIDENCE)),
        reasoning=(str | None, Field(default=None, max_length=600)),
        model_confidence=(Literal[CONFIDENCES], ...),
    )
    return create_model(
        f"{name}Analysis",
        __config__=ConfigDict(extra="forbid"),
        items=(list[item], Field(default_factory=list, max_length=MAX_ITEMS)),
    )


def _instructions(aspect: Aspect):
    kinds = ", ".join(aspect.kinds)

    def build(task_input: BaseModel) -> str:
        return (
            f"Analyse the thesis excerpts in the DATA block for: {aspect.focus}.\n"
            f"Return items of these kinds only: {kinds}.\n"
            "For each item give a short statement in your own words, a status, exact quotes as "
            "evidence (source label, page number and the quote copied character for character), "
            "and your confidence (low, medium or high).\n"
            "Status rules:\n"
            "- stated: the thesis explicitly says it; give at least one exact quote.\n"
            "- inferred: a reasonable inference from the text; give quotes AND explain your "
            "reasoning.\n"
            "- contradictory: the thesis says conflicting things; give at least two quotes and "
            "explain the conflict.\n"
            "- uncertain: the text is ambiguous; give quotes and explain the uncertainty.\n"
            "- missing: you looked for it and the excerpts do not contain it; give NO quotes.\n"
            "Never invent quotes, page numbers, results or references. Do not cite authors, years, "
            "URLs or DOIs in statements or reasoning; quote the thesis instead. If nothing relevant "
            "is present, return items with status missing."
        )
    return build


def build_spec(aspect: Aspect) -> TaskSpec:
    return TaskSpec(
        name=aspect.task_name,
        version=TASK_VERSION,
        role=f"Thesis Analyst ({aspect.label})",
        responsibilities=(
            f"Identify {aspect.focus} in the supplied thesis excerpts.",
            "Ground every claim in exact quotations from the supplied excerpts.",
            "Distinguish what the thesis states from what you infer.",
        ),
        prohibited=(
            "Evaluating or grading the thesis.",
            "Generating examination questions.",
            "Using knowledge or sources outside the supplied excerpts.",
        ),
        purpose="thesis_analysis",
        input_model=AnalysisInput,
        output_model=_output_model(aspect),
        build_instructions=_instructions(aspect),
        guardrails=GuardrailPolicy(
            require_thesis_evidence=False,          # 'missing' items have none; rules.py enforces the rest
            allow_external_evidence=False,
            on_ungrounded="drop",
            min_grounded_items=0,
        ),
        needs_structured_output=True,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        temperature=0.1,
        timeout_seconds=120.0,
        max_retry_wait_seconds=PROVIDER_MINUTE_WAIT_SECONDS,
    )


SPECS: dict[str, TaskSpec] = {key: build_spec(aspect) for key, aspect in ASPECTS.items()}


def register(registry: TaskRegistry = TASKS) -> None:
    """Idempotent registration in a task registry (production: TASKS)."""
    existing = set(registry.names())
    for spec in SPECS.values():
        if spec.name not in existing:
            registry.register(spec)


register()
