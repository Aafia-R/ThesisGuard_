"""
CP14: every registered AI task must actually fit the local (Ollama) models
listed in config/ai.toml, and the catalog must describe Ollama's context
honestly.

Why these tests exist: with Ollama's default 4,096-token server context the
question-generation tasks could not fit even an EMPTY input (their fixed
prompt alone exceeded the limit), and nothing noticed until a real run. These
checks are offline: they build the exact prompt through
AIService.fits_context, which sends nothing, records nothing and never
touches the database or the network.

Ollama's context is ONE server-wide setting (OLLAMA_CONTEXT_LENGTH), so every
ollama_local model in the catalog must state the same value, and that value
is a REQUIREMENT on the server, not a verified fact about it (verified live
in a later checkpoint).
"""

import json

import pytest

from backend.ai.evidence import SuppliedPage, SuppliedWork
from backend.ai.schema_dialects import to_provider_schema
from backend.ai.service import AIConfig, AIService
from backend.ai.tasks import TASKS
from backend.modules.thesis_analysis.tasks import AnalysisInput
from backend.modules.viva.models import MAX_ANSWER_CHARS
from backend.modules.viva.tasks import TASK_NAME as EVALUATION_TASK
from backend.modules.viva.tasks import EvaluationInput
from backend.modules.viva_questions.tasks import QuestionInput
from backend.shared.ai_catalog import load_catalog
from backend.shared.data_classification import ClassifiedText, DataClass

CATALOG = load_catalog()
REQUIRED_OLLAMA_CONTEXT = 16384
OLLAMA_MODELS = sorted(key for key, model in CATALOG.models.items() if model.destination == "ollama_local")

SENTENCE = "The study samples forty participants and compares two scheduling heuristics under load. "


def service_on(model_key: str) -> AIService:
    """fits_context needs only the catalog and the task registry: AI stays disabled, nothing is sent."""
    return AIService(config=AIConfig(enabled=False, default_model=model_key), catalog=CATALOG,
                     policy=None, usage=None, tasks=TASKS)


def text(chars: int, origin: str, cls=DataClass.CONFIDENTIAL) -> ClassifiedText:
    body = (SENTENCE * (chars // len(SENTENCE) + 1))[:chars]
    return ClassifiedText(body, cls, origin)


def page(page_number: int, chars: int) -> SuppliedPage:
    body = text(chars, f"page:{page_number}").text
    return SuppliedPage.excerpt(1, page_number, body, 0, len(body))


def work(n: int) -> SuppliedWork:
    return SuppliedWork(work_id=f"w{n}", doi=f"10.1234/example.{n}",
                        title=text(120, f"work:{n}/title", DataClass.PUBLIC_VERIFIED),
                        abstract=text(1200, f"work:{n}/abstract", DataClass.PUBLIC_VERIFIED))


def minimal_input(spec):
    if spec.input_model is AnalysisInput:
        return AnalysisInput(excerpts=[page(1, 200)])
    if spec.input_model is QuestionInput:
        return QuestionInput(findings=[text(150, "finding:1")], excerpts=[page(1, 200)], works=[])
    if spec.input_model is EvaluationInput:
        return EvaluationInput(question=text(200, "q"), expected_points=[text(80, "p0"), text(80, "p1")],
                               rubric=text(300, "rubric"), excerpts=[page(1, 200)],
                               answer=ClassifiedText.personal("A short answer.", "answer"))
    return None


def realistic_input(spec):
    """Content a real thesis produces: a few pages of excerpts, findings, works, a maximum-length answer."""
    if spec.input_model is AnalysisInput:
        return AnalysisInput(excerpts=[page(n, 2000) for n in range(1, 4)])                 # 6 KB
    if spec.input_model is QuestionInput:
        return QuestionInput(findings=[text(250, f"finding:{n}") for n in range(6)],
                             excerpts=[page(n, 2000) for n in range(1, 4)],                   # 6 KB
                             works=[work(1), work(2)])
    if spec.input_model is EvaluationInput:
        return EvaluationInput(question=text(400, "q"),
                               expected_points=[text(200, f"p{i}") for i in range(5)],
                               rubric=text(900, "rubric"),
                               excerpts=[page(n, 1200) for n in range(1, 4)],               # three widened quotes
                               answer=ClassifiedText.personal(text(MAX_ANSWER_CHARS, "a").text, "answer"))
    return None


PRODUCTION_TASKS = [spec for spec in TASKS.specs() if minimal_input(spec) is not None]


def test_the_production_tasks_are_all_covered():
    names = {spec.name for spec in PRODUCTION_TASKS}
    assert EVALUATION_TASK in names
    assert sum(name.startswith("thesis_analysis.") for name in names) == 7
    assert sum(name.startswith("viva_questions.") for name in names) == 7


# --- The catalog: one shared, documented server context ------------------------------------------------


def test_all_ollama_models_share_one_context_window():
    windows = {CATALOG.models[key].context_window_tokens for key in OLLAMA_MODELS}
    assert windows == {REQUIRED_OLLAMA_CONTEXT}, "Ollama's context is one server-wide setting"


def test_every_ollama_entry_documents_the_server_context_requirement_without_claiming_it_is_verified():
    for key in OLLAMA_MODELS:
        model = CATALOG.models[key]
        assert "OLLAMA_CONTEXT_LENGTH=16384" in model.capability_note, key
        assert model.capability_source != "live_verified", f"{key}: the server context is not verified yet"


def test_qwen3_8b_catalog_entry():
    model = CATALOG.models["ollama/qwen3:8b"]
    assert model.destination == "ollama_local" and model.provider_model == "qwen3:8b"
    assert model.context_window_tokens == REQUIRED_OLLAMA_CONTEXT and model.max_output_tokens == 2048
    assert model.structured_output == "json_schema"
    assert model.request_options == {"reasoning_effort": "none"}
    assert model.timeout_seconds == 900
    # Not read from ollama.com in this offline checkpoint: honestly an estimate, so startup warns.
    assert model.capability_source == "estimate" and not model.capabilities_verified


# --- Every task fits every local model -------------------------------------------------------------------


@pytest.mark.parametrize("model_key", OLLAMA_MODELS)
@pytest.mark.parametrize("spec", PRODUCTION_TASKS, ids=lambda spec: spec.name)
def test_every_registered_task_fits_every_ollama_model_with_a_minimal_input(spec, model_key):
    result = service_on(model_key).fits_context(spec.name, minimal_input(spec))
    assert result.fits, f"{spec.name} on {model_key}: {result.estimated_tokens} > {result.limit_tokens}"


@pytest.mark.parametrize("spec", PRODUCTION_TASKS, ids=lambda spec: spec.name)
def test_every_registered_task_leaves_room_for_realistic_content(spec):
    result = service_on("ollama/qwen3:8b").fits_context(spec.name, realistic_input(spec))
    assert result.fits, f"{spec.name}: {result.estimated_tokens} > {result.limit_tokens}"


@pytest.mark.parametrize("spec", PRODUCTION_TASKS, ids=lambda spec: spec.name)
def test_every_task_output_limit_fits_the_local_models(spec):
    for key in OLLAMA_MODELS:
        assert spec.max_output_tokens <= CATALOG.models[key].max_output_tokens, (spec.name, key)


# --- Provider schemas stay within widely supported JSON-schema keywords -------------------------------------

KNOWN_KEYWORDS = {
    "type", "properties", "required", "additionalProperties", "items", "enum", "anyOf", "$ref", "$defs",
    "description", "title", "const", "minLength", "maxLength", "minItems", "maxItems",
}
# Already used by today's schemas (source/work label patterns such as ^D\d{1,3}$, page_number >= 1).
# Whether a local server ENFORCES them is unverified (CP15); pydantic always validates them afterwards.
VERIFY_LIVE_KEYWORDS = {"pattern", "minimum"}


def keywords(node, found: set) -> set:
    if isinstance(node, dict):
        for key, value in node.items():
            found.add(key)
            if key in ("properties", "$defs"):
                for child in value.values():
                    keywords(child, found)
            else:
                keywords(value, found)
    elif isinstance(node, list):
        for item in node:
            keywords(item, found)
    return found


@pytest.mark.parametrize("spec", PRODUCTION_TASKS, ids=lambda spec: spec.name)
def test_provider_schemas_use_only_known_keywords(spec):
    """
    Grammar-based JSON enforcement (as in local servers) may not support every
    JSON-schema feature. A new keyword here is a decision to verify, not an accident.
    """
    schema = to_provider_schema(spec.output_model, "json_schema")
    unknown = keywords(schema, set()) - KNOWN_KEYWORDS - VERIFY_LIVE_KEYWORDS
    assert not unknown, f"{spec.name}: {sorted(unknown)} in {json.dumps(schema)[:200]}"
