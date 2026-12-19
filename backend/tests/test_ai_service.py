"""
AIService.run_task with the scripted FakeProvider: configuration, resolution,
policy stop, every failure mode, bounded retries on the SAME model, and the
single repair attempt.
"""

import json

import pytest
from pydantic import BaseModel, ConfigDict, InstanceOf

from backend.ai import errors
from backend.ai.service import Actor
from backend.ai.setup import AIConfigurationError, check_ai_startup
from backend.ai.tasks import TASKS, TaskDefinitionError, TaskRegistry
from backend.config import Settings
from backend.shared.data_classification import ClassifiedText
from backend.tests.ai_support import (
    QUOTE_24, DraftOutput, GrantedConsent, draft_input, make_service, make_task, output_json, question,
)

ACTOR = Actor(user_id=42)
RUN = "test_question_draft"


def settings(**overrides):
    return Settings(jwt_secret_key="x" * 32, **overrides)


# --- Configuration and startup ----------------------------------------------------


def test_ai_is_disabled_by_default_and_needs_no_configuration():
    s = settings()
    assert s.ai_enabled is False and s.ai_default_model is None and s.ai_task_models == {}
    assert check_ai_startup(s) == []       # nothing is loaded or validated


def test_disabled_service_refuses_and_sends_nothing():
    service, fake = make_service(enabled=False)
    with pytest.raises(errors.AIDisabledError):
        service.run_task(RUN, draft_input(), actor=ACTOR)
    assert fake.requests == []


def test_startup_check_when_enabled():
    assert check_ai_startup(settings(ai_enabled=True, ai_default_model="fake/structured")) == []

    with pytest.raises(AIConfigurationError, match="no AI_DEFAULT_MODEL"):
        check_ai_startup(settings(ai_enabled=True))
    with pytest.raises(AIConfigurationError, match="not in config/ai.toml"):
        check_ai_startup(settings(ai_enabled=True, ai_default_model="gpt-imaginary"))
    with pytest.raises(AIConfigurationError, match="not in config/ai.toml"):
        check_ai_startup(settings(ai_enabled=True, ai_default_model="fake/structured",
                                  ai_task_models={"some_task": "gemini/missing"}))
    with pytest.raises(AIConfigurationError, match="unknown data policy profile"):
        check_ai_startup(settings(ai_enabled=True, ai_default_model="fake/structured",
                                  data_policy_profile="anything_goes"))


def test_startup_logs_fyp_demo_warning():
    warnings = check_ai_startup(settings(ai_enabled=True, ai_default_model="fake/structured",
                                         data_policy_profile="fyp_demo"))
    assert len(warnings) == 1 and "NOT private" in warnings[0]


def test_task_override_beats_global_default():
    service, _ = make_service(default_model="fake/plain-small", task_models={RUN: "fake/structured"})
    assert service.resolve_model(RUN).key == "fake/structured"
    assert service.resolve_model("other_task").key == "fake/plain-small"


def test_missing_or_unknown_model_is_not_configured():
    for service in (make_service(default_model=None)[0], make_service(default_model="nope")[0]):
        with pytest.raises(errors.AITaskNotConfiguredError):
            service.run_task(RUN, draft_input(), actor=ACTOR)


def test_capability_mismatch_is_refused_before_sending():
    service, fake = make_service(default_model="fake/plain-small")    # no structured output
    with pytest.raises(errors.AICapabilityMismatchError):
        service.run_task(RUN, draft_input(), actor=ACTOR)
    assert fake.requests == []


# --- Tasks ---------------------------------------------------------------------------


def test_production_registry_holds_only_the_closed_tasks_and_unknown_tasks_are_refused():
    # The production registry holds exactly the closed, purpose-bound tasks:
    # CP8 the seven analysis aspects (thesis_analysis); CP10b the seven
    # question-drafting tasks and CP11 the answer evaluation (viva_preparation).
    # There is still no free-form or chat task.
    import backend.modules.thesis_analysis.tasks  # noqa: F401
    import backend.modules.viva.tasks  # noqa: F401
    import backend.modules.viva_questions.tasks  # noqa: F401
    from backend.modules.thesis_analysis.aspects import ASPECTS
    expected = {aspect.task_name: "thesis_analysis" for aspect in ASPECTS.values()}
    expected |= {f"viva_questions.{key}": "viva_preparation" for key in ASPECTS}
    expected["viva.evaluate_answer"] = "viva_preparation"
    assert TASKS.names() == sorted(expected)
    assert all(TASKS.get(name).purpose == purpose for name, purpose in expected.items())
    service, _ = make_service()
    with pytest.raises(errors.AITaskNotConfiguredError):
        service.run_task("chat", draft_input(), actor=ACTOR)


def test_disabled_task_is_refused():
    service, _ = make_service(spec=make_task(enabled=False))
    with pytest.raises(errors.AITaskNotConfiguredError):
        service.run_task(RUN, draft_input(), actor=ACTOR)


def test_wrong_input_type_is_refused():
    service, _ = make_service()
    with pytest.raises(errors.AIInputInvalidError):
        service.run_task(RUN, DraftOutput(questions=[]), actor=ACTOR)


def test_task_definitions_must_classify_text_and_forbid_extra_output():
    class PlainTextInput(BaseModel):
        thesis_text: str

    class CoercibleInput(BaseModel):
        page: ClassifiedText

    class LooseOutput(BaseModel):
        answer: int

    class ClassifiedInput(BaseModel):
        page: InstanceOf[ClassifiedText]

    registry = TaskRegistry()
    with pytest.raises(TaskDefinitionError, match="plain str"):
        registry.register(make_task(input_model=PlainTextInput))
    with pytest.raises(TaskDefinitionError, match="InstanceOf"):
        registry.register(make_task(input_model=CoercibleInput))
    with pytest.raises(TaskDefinitionError, match="extra='forbid'"):
        registry.register(make_task(input_model=ClassifiedInput, output_model=LooseOutput))


# --- Policy stop -----------------------------------------------------------------------


def test_policy_denial_sends_nothing_and_never_switches_model():
    service, fake = make_service(default_model="fake/structured")
    # Point the task at Gemini free (policy data only): confidential is denied in "default".
    service.catalog.models["fake/structured"] = service.catalog.models["fake/structured"].__class__(
        **{**service.catalog.models["fake/structured"].__dict__, "destination": "gemini_free"}
    )
    with pytest.raises(errors.DataPolicyDeniedError):
        service.run_task(RUN, draft_input(), actor=ACTOR)
    assert fake.requests == []


def test_consent_required_under_fyp_demo_sends_nothing():
    service, fake = make_service(profile="fyp_demo")
    model = service.catalog.models["fake/structured"]
    service.catalog.models["fake/structured"] = model.__class__(**{**model.__dict__, "destination": "groq_free"})
    with pytest.raises(errors.DataPolicyConsentRequiredError):
        service.run_task(RUN, draft_input(), actor=ACTOR)
    assert fake.requests == []


# --- Successful run and output validation -------------------------------------------------


def test_successful_run_returns_validated_grounded_output_with_provenance():
    service, fake = make_service()
    fake.queue(output_json())

    result = service.run_task(RUN, draft_input(), actor=ACTOR)

    assert result.output.questions[0].evidence[0].start_offset == 13
    assert result.grounding.semantic_support == "not_evaluated"
    assert result.provenance.task_version == 1
    assert result.provenance.model_key == "fake/structured"
    assert result.provenance.data_class == "confidential"
    assert (result.provenance.attempts, result.provenance.repairs) == (1, 0)
    assert result.document_labels == {7: "D1"}
    request = fake.requests[0]
    assert request.response_format == "json_schema" and request.json_schema is not None
    assert [m.role for m in request.messages] == ["system", "user"]


def test_code_fenced_json_is_accepted():
    service, fake = make_service()
    fake.queue("```json\n" + output_json() + "\n```")
    assert service.run_task(RUN, draft_input(), actor=ACTOR).provenance.repairs == 0


# --- CP14: "thinking" text that leaks into the content (local reasoning models) ----------------------------


def test_a_leading_think_block_is_stripped_before_validation():
    service, fake = make_service()
    fake.queue("<think>\nThe design section matters here.\n</think>\n" + output_json())
    result = service.run_task(RUN, draft_input(), actor=ACTOR)
    assert result.provenance.repairs == 0 and len(fake.requests) == 1


def test_a_think_block_containing_braces_does_not_break_json_extraction():
    service, fake = make_service()
    fake.queue('<think>Maybe {"questions": []} would do, or {draft}.</think>' + output_json())
    result = service.run_task(RUN, draft_input(), actor=ACTOR)
    assert result.provenance.repairs == 0 and len(result.output.questions) == 1


def test_a_think_block_before_a_code_fence_is_also_tolerated():
    service, fake = make_service()
    fake.queue("<think>ok</think>\n```json\n" + output_json() + "\n```")
    assert service.run_task(RUN, draft_input(), actor=ACTOR).provenance.repairs == 0


@pytest.mark.parametrize("leaky", [
    '<think>I could send {"questions": []} ' + output_json(),        # unclosed: no end is guessed
    output_json() + '<think>or {"questions": []}</think>',            # trailing: only a LEADING block is removed
    'Preamble <think>{"a": 1}</think>' + output_json(),              # not leading
])
def test_other_think_placements_are_not_stripped_and_get_a_repair(leaky):
    """Only one leading, closed block is removed; anything else is left to the existing (unchanged) rules."""
    service, fake = make_service()
    fake.queue(leaky)
    fake.queue(output_json())
    result = service.run_task(RUN, draft_input(), actor=ACTOR)
    assert (result.provenance.attempts, result.provenance.repairs) == (2, 1)


def test_a_think_block_does_not_relax_schema_validation():
    service, fake = make_service()
    extra = json.dumps({"questions": [question(extra_field="x")]})
    fake.queue("<think>fine</think>" + extra)
    fake.queue("<think>fine</think>" + extra)
    with pytest.raises(errors.AIInvalidOutputError):
        service.run_task(RUN, draft_input(), actor=ACTOR)


@pytest.mark.parametrize("bad", [
    "I cannot help with that.",                                     # refusal / prose
    "{not json",                                                    # malformed
    json.dumps({"questions": [question(category="novelty")]}),      # wrong enum
    json.dumps({"questions": [question(extra_field="x")]}),         # extra field
    json.dumps({"questions": [question(reasoning="x" * 700)]}),     # oversized
])
def test_invalid_output_gets_exactly_one_repair_then_succeeds(bad):
    service, fake = make_service()
    fake.queue(bad)
    fake.queue(output_json())

    result = service.run_task(RUN, draft_input(), actor=ACTOR)

    assert (result.provenance.attempts, result.provenance.repairs) == (2, 1)
    repair_messages = fake.requests[1].messages
    assert [m.role for m in repair_messages] == ["system", "user", "assistant", "user"]
    assert "did not match the required JSON schema" in repair_messages[-1].content


def test_invalid_output_after_repair_fails():
    service, fake = make_service()
    fake.queue("nope")
    fake.queue("still nope")
    with pytest.raises(errors.AIInvalidOutputError):
        service.run_task(RUN, draft_input(), actor=ACTOR)
    assert len(fake.requests) == 2 and fake.pending == 0


def test_tool_calls_are_rejected_without_repair():
    service, fake = make_service()
    fake.queue(output_json(), tool_calls=True)
    with pytest.raises(errors.AIInvalidOutputError):
        service.run_task(RUN, draft_input(), actor=ACTOR)
    assert len(fake.requests) == 1


def test_content_filter_is_not_retried():
    service, fake = make_service()
    fake.queue("", finish_reason="content_filter")
    with pytest.raises(errors.ProviderContentBlockedError):
        service.run_task(RUN, draft_input(), actor=ACTOR)
    assert len(fake.requests) == 1


# --- Retries: bounded, same model, injectable sleep ----------------------------------------------


def test_certainly_unprocessed_failures_are_retried_twice_on_the_same_model():
    """Only failures where the request was certainly NOT processed are retried."""
    sleeps = []
    service, fake = make_service(sleeps=sleeps)
    fake.queue_error(errors.ProviderConnectionError())                    # never left the machine
    fake.queue_error(errors.ProviderUnavailableError(retry_safe=True))     # documented rejection
    fake.queue(output_json())

    result = service.run_task(RUN, draft_input(), actor=ACTOR)

    assert result.provenance.attempts == 3
    assert {r.model for r in fake.requests} == {"fake-structured"}
    assert sleeps == [1.0, 2.0]


@pytest.mark.parametrize("ambiguous", [
    errors.ProviderTimeoutError("ReadTimeout"),
    errors.ProviderTimeoutError("WriteTimeout"),
    errors.ProviderUnavailableError("HTTP 500"),
    errors.ProviderUnavailableError("HTTP 503 (undocumented)"),
    errors.ProviderUnavailableError("connection dropped after sending", transmitted="assumed"),
])
def test_possibly_processed_failures_are_never_retried(ambiguous):
    service, fake = make_service()
    fake.queue_error(ambiguous)
    fake.queue(output_json())        # would succeed, but must not be requested again
    with pytest.raises(type(ambiguous)):
        service.run_task(RUN, draft_input(), actor=ACTOR)
    assert len(fake.requests) == 1 and fake.pending == 1


def test_retries_are_bounded():
    service, fake = make_service()
    for _ in range(3):
        fake.queue_error(errors.ProviderConnectionError())
    with pytest.raises(errors.ProviderConnectionError):
        service.run_task(RUN, draft_input(), actor=ACTOR)
    assert len(fake.requests) == 3


def test_rate_limit_honours_short_retry_after_only():
    sleeps = []
    service, fake = make_service(sleeps=sleeps)
    fake.queue_error(errors.ProviderRateLimitError(retry_after=3))
    fake.queue(output_json())
    assert service.run_task(RUN, draft_input(), actor=ACTOR).provenance.attempts == 2
    assert sleeps == [3]

    service, fake = make_service()
    fake.queue_error(errors.ProviderRateLimitError(retry_after=3600))     # quota exhausted
    with pytest.raises(errors.ProviderRateLimitError):
        service.run_task(RUN, draft_input(), actor=ACTOR)
    assert len(fake.requests) == 1


def test_auth_errors_are_never_retried():
    service, fake = make_service()
    fake.queue_error(errors.ProviderAuthError())
    with pytest.raises(errors.ProviderAuthError):
        service.run_task(RUN, draft_input(), actor=ACTOR)
    assert len(fake.requests) == 1


def test_unexpected_adapter_exception_is_wrapped_safely():
    service, fake = make_service()
    fake.queue_error(KeyError("internal adapter bug"))
    with pytest.raises(errors.ProviderUnavailableError) as raised:
        service.run_task(RUN, draft_input(), actor=ACTOR)
    assert "internal adapter bug" not in raised.value.message


def test_context_budget_is_enforced_before_sending():
    service, fake = make_service()
    huge = "word " * 20000
    with pytest.raises(errors.AIContextTooLongError):
        service.run_task(RUN, draft_input(focus=huge), actor=ACTOR)
    assert fake.requests == []


def test_ai_errors_use_the_standard_error_envelope():
    error = errors.DataPolicyConsentRequiredError("consent_missing")
    assert (error.code, error.status_code) == ("DATA_POLICY_CONSENT_REQUIRED", 403)
    assert "consent_missing" not in error.message      # diagnostics never shown to users
