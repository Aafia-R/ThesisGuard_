"""
CP9 context guard (backend/ai/context_budget.py): a prompt that may not fit
is refused BEFORE any provider request; a response whose reported prompt
size is implausible is not used.
"""

import dataclasses
import json
from types import SimpleNamespace

import pytest
from sqlalchemy import func, select, text

from backend.ai import context_budget, errors
from backend.ai.providers.fake import FakeProvider
from backend.ai.registry import ProviderRegistry
from backend.ai.selfcheck import mock_completion
from backend.ai.service import Actor, AIConfig, AIService
from backend.ai.setup import verified_local_destinations
from backend.ai.tasks import TASKS
from backend.ai.types import AIMessage
from backend.database.connection import SessionLocal, engine
from backend.main import app
from backend.modules.ai_governance.consents import DatabaseConsentChecker
from backend.modules.ai_governance.models import AICallRecord
from backend.modules.ai_governance.usage import DailyLimits, DatabaseUsageGate
from backend.modules.documents.processors import pdf_processor
from backend.modules.thesis_analysis import jobs
from backend.modules.thesis_analysis.models import AnalysisRun
from backend.modules.thesis_analysis.service import get_analysis_service
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import load_catalog
from backend.tests.ai_support import TODAY, draft_input, output_json
from backend.tests.test_ai_providers import service_for
from backend.tests.thesis_fixtures import VIVA

API = "/api/v1/documents"
CATALOG = load_catalog()


@pytest.fixture(autouse=True)
def no_ocr(monkeypatch):
    monkeypatch.setattr(pdf_processor, "resolve_tesseract_cmd", lambda configured: None)


# --- The estimate ---------------------------------------------------------------------------------


def test_the_estimate_counts_utf8_bytes_and_per_message_overhead():
    ascii_only = [AIMessage("user", "e" * 300)]
    accented = [AIMessage("user", "é" * 300)]                # 2 bytes each in UTF-8
    assert context_budget.estimate_input_tokens(ascii_only) == 100 + 8 + 16
    assert context_budget.estimate_input_tokens(accented) == 200 + 8 + 16
    two = [AIMessage("system", "e" * 300), AIMessage("user", "e" * 300)]
    assert context_budget.estimate_input_tokens(two) == 2 * (100 + 8) + 16


def test_the_limit_reserves_the_output_and_a_safety_margin():
    model = SimpleNamespace(context_window_tokens=4096, max_request_tokens=None)
    assert context_budget.input_limit(model, 1500) == int(4096 * 0.9) - 1500
    capped = SimpleNamespace(context_window_tokens=4096, max_request_tokens=3000)
    assert context_budget.input_limit(capped, 1500) == 1500


# --- Pre-request: nothing is sent and nothing is recorded ---------------------------------------------


def small_window_catalog(window: int):
    models = {**CATALOG.models,
              "fake/structured": dataclasses.replace(CATALOG.models["fake/structured"], context_window_tokens=window)}
    return dataclasses.replace(CATALOG, models=models)


def governed(fake, catalog):
    policy = PolicyEngine(catalog=catalog, profile="default", today=TODAY, consent=DatabaseConsentChecker(catalog),
                          verified_local_destinations=verified_local_destinations(catalog, {}))
    return AIService(
        config=AIConfig(enabled=True, default_model="fake/structured"), catalog=catalog, policy=policy,
        usage=DatabaseUsageGate(policy=policy, catalog=catalog, limits=DailyLimits(10**4, 10**8, 10**5, 10**9)),
        providers=ProviderRegistry(catalog, overrides={"fake": lambda: fake}), tasks=TASKS, sleep=lambda s: None)


def call_records() -> int:
    with SessionLocal() as db:
        return db.scalar(select(func.count()).select_from(AICallRecord))


def oversized_input():
    from backend.ai.evidence import SuppliedPage
    from backend.modules.thesis_analysis.tasks import AnalysisInput
    page = "This sentence is synthetic thesis text for the guard test. " * 400
    return AnalysisInput(excerpts=[SuppliedPage.excerpt(1, 1, page, 0, len(page))])


def test_an_oversized_prompt_is_refused_before_any_provider_request_or_record():
    fake = FakeProvider()
    fake.queue(json.dumps({"items": []}))
    service = governed(fake, small_window_catalog(4096))
    before = call_records()
    with pytest.raises(errors.AIContextTooLongError) as refused:
        service.run_task("thesis_analysis.methodology", oversized_input(), actor=Actor(1))
    assert fake.requests == []                                  # no provider request at all
    assert call_records() == before                            # no T1 reservation / call record
    assert refused.value.transmitted == "no"
    assert not service.fits_context("thesis_analysis.methodology", oversized_input()).fits


def real_user_id(client) -> int:
    from uuid import uuid4

    from backend.models import User
    email = f"budget_{uuid4().hex}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": "securepassword123"})
    with SessionLocal() as db:
        return db.scalar(select(User.id).where(User.email == email))


def test_an_oversized_repair_request_is_refused_before_it_is_sent(client):
    fake = FakeProvider()
    fake.queue("x" * 45000)              # invalid AND long (~15000 tokens): the repair would exceed 16000
    service = governed(fake, small_window_catalog(16000))
    with pytest.raises(errors.AIContextTooLongError) as refused:
        service.run_task("thesis_analysis.methodology", small_input(), actor=Actor(real_user_id(client)))
    assert len(fake.requests) == 1                              # the repair was never sent
    assert "repair prompt" in (refused.value.detail or "")


def small_input():
    from backend.ai.evidence import SuppliedPage
    from backend.modules.thesis_analysis.tasks import AnalysisInput
    page = "The study used a quasi-experimental pre-test and post-test design."
    return AnalysisInput(excerpts=[SuppliedPage.excerpt(1, 1, page, 0, len(page))])


# --- Post-response: an implausible reported prompt size is never accepted -------------------------------


def completion_with_prompt_tokens(prompt_tokens: int):
    response = mock_completion("ollama", "m", output_json())
    body = response.json()
    body["usage"] = {"prompt_tokens": prompt_tokens, "completion_tokens": 40, "total_tokens": prompt_tokens + 40}
    import httpx
    return httpx.Response(200, json=body)


def test_a_plausible_reported_prompt_is_accepted():
    service, _ = service_for("ollama", [completion_with_prompt_tokens(120)])
    assert service.run_task("test_question_draft", draft_input(), actor=Actor(7)).output is not None


def test_a_reported_prompt_larger_than_the_estimate_is_rejected():
    service, _ = service_for("ollama", [])
    estimate = service.fits_context("test_question_draft", draft_input()).estimated_tokens
    service, seen = service_for("ollama", [completion_with_prompt_tokens(estimate + 1)])
    with pytest.raises(errors.AIContextOverflowSuspectedError) as caught:
        service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert caught.value.detail == "reported_prompt_exceeds_the_estimate" and len(seen) == 1


def test_a_reported_prompt_that_fills_the_window_is_rejected():
    window = CATALOG.models["ollama/qwen3:14b"].context_window_tokens
    service, _ = service_for("ollama", [completion_with_prompt_tokens(window)])
    with pytest.raises(errors.AIContextOverflowSuspectedError) as caught:
        service.run_task("test_question_draft", draft_input(), actor=Actor(7))
    assert caught.value.detail == "reported_prompt_fills_the_window"


# --- The analysis runner shrinks its context to what really fits ---------------------------------------


def make_student(client):
    from uuid import uuid4
    email = f"budget_{uuid4().hex}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": "securepassword123"})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": "securepassword123"}).json()
    return {"Authorization": f"Bearer {token['access_token']}"}


@pytest.fixture
def clean_jobs():
    def cancel():
        with engine.begin() as connection:
            connection.execute(text("UPDATE analysis_jobs SET status = 'cancelled', owner_token = NULL, "
                                    "lease_until = NULL, error_code = 'test_cleanup' "
                                    "WHERE status IN ('queued', 'running')"))
    cancel()
    yield
    app.dependency_overrides.pop(get_analysis_service, None)
    cancel()


def analyse_with_window(client, window, fake, aspect="methodology"):
    from backend.evaluation.fixtures import LONG
    headers = make_student(client)
    document_id = client.post(f"{API}/upload", headers=headers,
                              files={"file": ("t.pdf", LONG.pdf(), "application/pdf")}).json()["id"]
    assert client.post(f"{API}/{document_id}/process", headers=headers).status_code == 200
    service = governed(fake, small_window_catalog(window))
    app.dependency_overrides[get_analysis_service] = lambda: service
    job_id = client.post(f"{API}/{document_id}/analysis", headers=headers, json={"aspects": [aspect]}).json()["job_id"]
    while jobs.run_next_job(service):
        pass
    with SessionLocal() as db:
        return db.scalar(select(AnalysisRun).where(AnalysisRun.job_id == job_id)), service


def test_the_runner_shrinks_the_context_until_the_real_prompt_fits(client, clean_jobs):
    fake = FakeProvider()
    fake.queue(json.dumps({"items": []}))
    run, service = analyse_with_window(client, 4096, fake)
    coverage = run.coverage
    assert run.status == "succeeded" and len(fake.requests) == 1
    assert coverage["context_estimate_tokens"] <= coverage["context_limit_tokens"]
    assert context_budget.estimate_input_tokens(fake.requests[0].messages) <= coverage["context_limit_tokens"]
    assert coverage["chars_supplied"] < coverage["budget_chars"] or coverage["complete_for_targets"] is False


def test_when_even_an_empty_context_is_too_large_nothing_is_sent(client, clean_jobs):
    fake = FakeProvider()
    run, _ = analyse_with_window(client, 2048, fake)          # the prompt skeleton alone exceeds the window
    assert (run.status, run.error_code) == ("failed", "context_too_long")
    assert fake.requests == []
