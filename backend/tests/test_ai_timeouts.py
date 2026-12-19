"""
Audit finding L5: an in-flight call must never be marked abandoned.

  * every attempt has an overall deadline (httpx timeouts are per operation);
  * AI_CALL_STALE_AFTER_MINUTES must cover the longest possible attempt,
    checked at startup and again before every task run (nothing is sent).

All provider traffic is httpx.MockTransport; nothing leaves the machine.
"""

import httpx
import pytest

from backend.ai import errors
from backend.ai.providers.openai_compatible import OpenAICompatibleProvider
from backend.ai.selfcheck import mock_completion
from backend.ai.service import Actor
from backend.ai.setup import AIConfigurationError, check_ai_startup
from backend.ai.tasks import TaskRegistry
from backend.ai.timeouts import (
    COMPLETION_MARGIN_SECONDS,
    CONNECT_TIMEOUT,
    POOL_TIMEOUT,
    WRITE_TIMEOUT,
    max_attempt_seconds,
    nominal_attempt_budget,
    required_stale_after_minutes,
)
from backend.ai.types import AIMessage, AIRequest
from backend.config import Settings
from backend.shared.ai_catalog import load_catalog
from backend.tests.ai_support import draft_input, make_service, make_task, output_json

CATALOG = load_catalog()


# --- The bound itself --------------------------------------------------------------------------


def test_bound_counts_every_timeout_and_one_extra_read():
    assert nominal_attempt_budget(900) == POOL_TIMEOUT + CONNECT_TIMEOUT + 2 * WRITE_TIMEOUT + 900
    assert max_attempt_seconds(900) == nominal_attempt_budget(900) + 900 == 1880
    # (1880 + 60) / 60 = 32.3 -> 33 whole minutes
    assert COMPLETION_MARGIN_SECONDS == 60 and required_stale_after_minutes(900) == 33
    assert required_stale_after_minutes(120) == 7               # (320 + 60) / 60 = 6.3 -> 7


def test_the_shipped_default_covers_every_catalog_model():
    longest = max(model.timeout_seconds for model in CATALOG.models.values())
    assert Settings(jwt_secret_key="x" * 32).ai_call_stale_after_minutes >= required_stale_after_minutes(
        max(longest, 120))


# --- The adapter enforces an overall deadline ------------------------------------------------


class Drip(httpx.SyncByteStream):
    """A response that arrives in pieces; each piece advances the fake clock."""

    def __init__(self, body: bytes, clock: list, seconds_per_chunk: float, pieces: int = 10):
        size = max(1, len(body) // pieces)
        self.chunks = [body[i:i + size] for i in range(0, len(body), size)]
        self.clock, self.step = clock, seconds_per_chunk

    def __iter__(self):
        for chunk in self.chunks:
            self.clock[0] += self.step
            yield chunk


def drip_adapter(clock, seconds_per_chunk):
    body = mock_completion("groq", "m", output_json()).content
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, headers={"content-type": "application/json"},
                              stream=Drip(body, clock, seconds_per_chunk))

    config = CATALOG.providers["groq"]
    provider = OpenAICompatibleProvider(name="groq", config=config, base_url=config.base_url,
                                        api_key="k", transport=httpx.MockTransport(handler),
                                        clock=lambda: clock[0])
    return provider, seen


def request(timeout_seconds=60.0) -> AIRequest:
    return AIRequest(model="m", messages=(AIMessage("user", "u"),), max_output_tokens=100,
                     temperature=None, timeout_seconds=timeout_seconds, response_format="json_object",
                     json_schema=None, options={})


def test_a_slow_trickle_cannot_outlive_the_attempt_deadline():
    clock = [0.0]
    # Each piece is well inside a 60 s read timeout, but together they take 10 x 20 s.
    provider, seen = drip_adapter(clock, seconds_per_chunk=20.0)
    with pytest.raises(errors.ProviderTimeoutError) as caught:
        provider.generate(request(timeout_seconds=60.0))
    assert caught.value.transmitted == "assumed" and caught.value.retry_safe is False
    assert len(seen) == 1
    assert clock[0] <= max_attempt_seconds(60.0)                  # stopped within the bound


def test_a_response_inside_the_deadline_is_unaffected():
    clock = [0.0]
    provider, _ = drip_adapter(clock, seconds_per_chunk=1.0)
    response = provider.generate(request(timeout_seconds=60.0))
    assert response.text == output_json() and response.usage.input_tokens == 120


# --- Startup: the configured threshold must cover the configured models -------------------------


def settings(minutes, **values):
    return Settings(jwt_secret_key="x" * 32, ai_enabled=True, ai_call_stale_after_minutes=minutes, **values)


@pytest.mark.parametrize("model, required", [("ollama/qwen3:14b", 33), ("fake/structured", 7)])
def test_startup_accepts_the_exact_minimum_and_refuses_one_minute_less(model, required):
    kwargs = dict(catalog=CATALOG, environ={}, tasks=TaskRegistry())
    assert check_ai_startup(settings(required, ai_default_model=model), **kwargs) is not None
    with pytest.raises(AIConfigurationError, match="AI_CALL_STALE_AFTER_MINUTES"):
        check_ai_startup(settings(required - 1, ai_default_model=model), **kwargs)


def test_startup_uses_the_longest_registered_task_timeout():
    tasks = TaskRegistry()
    tasks.register(make_task(timeout_seconds=1200.0))      # longer than the model's 30 s
    required = required_stale_after_minutes(1200.0)        # 2480 + 60 -> 43 minutes
    check_ai_startup(settings(required, ai_default_model="fake/structured"), catalog=CATALOG,
                     environ={}, tasks=tasks)
    with pytest.raises(AIConfigurationError):
        check_ai_startup(settings(required - 1, ai_default_model="fake/structured"), catalog=CATALOG,
                         environ={}, tasks=tasks)


def test_the_threshold_must_be_positive():
    with pytest.raises(ValueError):
        Settings(jwt_secret_key="x" * 32, ai_call_stale_after_minutes=0)


# --- Runtime: refused before anything is sent ------------------------------------------------------


def test_run_task_refuses_before_sending_when_the_threshold_is_too_short():
    spec = make_task(timeout_seconds=900.0)                  # needs 33 minutes
    service, fake = make_service(spec=spec)
    service.config = type(service.config)(**{**service.config.__dict__, "call_stale_after_minutes": 32})
    fake.queue(output_json())
    with pytest.raises(errors.AITaskNotConfiguredError):
        service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert fake.requests == []                               # nothing sent

    service.config = type(service.config)(**{**service.config.__dict__, "call_stale_after_minutes": 33})
    service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert len(fake.requests) == 1
