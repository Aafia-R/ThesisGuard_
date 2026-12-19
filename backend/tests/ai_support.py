"""
Shared helpers for the AI tests: the single test-only task, sample classified
pages, and a factory for a fully wired AIService using the FakeProvider.

Nothing here is used by production code; the production task registry stays
empty in CP5.
"""

from dataclasses import replace
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, InstanceOf

from backend.ai.evidence import SuppliedPage, SuppliedWork, ExternalEvidence, ThesisEvidence
from backend.ai.providers.fake import FakeProvider
from backend.ai.registry import ProviderRegistry
from backend.ai.service import AIConfig, AIService
from backend.ai.usage_gate import EphemeralUsageGate
from backend.ai.tasks import GuardrailPolicy, TaskRegistry, TaskSpec
from backend.policy.consent import ConsentGrant, NoConsentRecorded
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import load_catalog
from backend.shared.data_classification import ClassifiedText, DataClass

TODAY = date(2026, 11, 24)

PAGE_24 = (
    "3.2 Sampling\n"
    "We surveyed 40 undergraduate students at one university to measure viva confidence.\n"
    "Participants were recruited through a departmental mailing list."
)
PAGE_25 = (
    "3.3 Instruments\n"
    "A twelve-item questionnaire measured perceived readiness on a five-point scale."
)
QUOTE_24 = "We surveyed 40 undergraduate students at one university"


def synthetic_text(text: str, origin: str = "fixture") -> ClassifiedText:
    """Fixture-only constructor for synthetic data (never used in production)."""
    return ClassifiedText(text, DataClass.SYNTHETIC, origin)


def confidential_page(page_number: int, text: str, document_id: int = 7) -> SuppliedPage:
    return SuppliedPage(
        document_id, page_number,
        ClassifiedText.confidential(text, f"document:{document_id}/page:{page_number}"),
    )


def synthetic_page(page_number: int, text: str, document_id: int = 7) -> SuppliedPage:
    return SuppliedPage(document_id, page_number, synthetic_text(text, f"fixture:{page_number}"))


# --- The test-only task ---------------------------------------------------------


class DraftInput(BaseModel):
    focus: InstanceOf[ClassifiedText]
    pages: list[InstanceOf[SuppliedPage]]
    works: list[InstanceOf[SuppliedWork]] = []
    max_questions: int = Field(default=3, ge=1, le=5)


class DraftQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=10, max_length=400)
    category: Literal["methodology", "sampling", "validity"]
    evidence: list[ThesisEvidence] = Field(min_length=1, max_length=3)
    external: list[ExternalEvidence] = Field(default_factory=list, max_length=3)
    examiner_reasoning: str = Field(max_length=600)


class DraftOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[DraftQuestion] = Field(max_length=5)


def draft_instructions(task_input: DraftInput) -> str:
    return (
        f"Write up to {task_input.max_questions} challenging defence questions about the "
        "methodology described in the DATA block. Each question must cite at least one "
        "exact quote from the thesis pages."
    )


def make_task(**overrides) -> TaskSpec:
    spec = TaskSpec(
        name="test_question_draft",
        version=1,
        role="Research Methodologist (test task)",
        responsibilities=("Ask methodology questions grounded in the supplied thesis pages.",),
        prohibited=("Asking about topics outside research methodology.",),
        purpose="viva_preparation",
        input_model=DraftInput,
        output_model=DraftOutput,
        build_instructions=draft_instructions,
        guardrails=GuardrailPolicy(),
        max_output_tokens=800,
    )
    return replace(spec, **overrides) if overrides else spec


def question(quote=QUOTE_24, page=24, source="D1", category="sampling",
             reasoning="A single-site convenience sample limits generalisability.", **extra) -> dict:
    item = {
        "text": "How does your sampling limit the generalisability of your findings?",
        "category": category,
        "evidence": [{"source": source, "page_number": page, "quote": quote}],
        "examiner_reasoning": reasoning,
    }
    item.update(extra)
    return item


def output_json(*questions) -> str:
    import json
    return json.dumps({"questions": list(questions) or [question()]})


def draft_input(pages=None, focus="Methodology", works=None, **kwargs) -> DraftInput:
    return DraftInput(
        focus=ClassifiedText.confidential(focus, "document:7/section:3"),
        pages=pages if pages is not None else [confidential_page(24, PAGE_24), confidential_page(25, PAGE_25)],
        works=works or [],
        **kwargs,
    )


class GrantedConsent:
    """Test consent store: grants exactly the listed (user, destination, purpose, class)."""

    def __init__(self, *grants):
        self.grants = set(grants)

    def find_grant(self, *, user_id, destination, purpose, data_class, at=None):
        if (user_id, destination, purpose, data_class) in self.grants:
            return ConsentGrant(id=None)
        return None


def make_service(*, fake: FakeProvider | None = None, spec: TaskSpec | None = None,
                 profile: str = "default", consent=None, enabled: bool = True,
                 default_model: str | None = "fake/structured", task_models=None,
                 pseudonym_key: str | None = None, catalog=None, sleeps=None, usage=None):
    fake = fake or FakeProvider()
    catalog = catalog or load_catalog()
    tasks = TaskRegistry()
    tasks.register(spec or make_task())
    sleeps = sleeps if sleeps is not None else []
    policy = PolicyEngine(catalog=catalog, profile=profile,
                          consent=consent or NoConsentRecorded(), today=TODAY)
    service = AIService(
        config=AIConfig(enabled=enabled, default_model=default_model,
                        task_models=task_models or {}, pseudonym_key=pseudonym_key),
        catalog=catalog,
        policy=policy,
        usage=usage or EphemeralUsageGate(policy),
        providers=ProviderRegistry(catalog, overrides={"fake": lambda: fake}),
        tasks=tasks,
        sleep=sleeps.append,
    )
    return service, fake
