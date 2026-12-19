"""
Keyless demo (AI_DEFAULT_MODEL=demo/sample): the whole student workflow on the
sample thesis through the real API, job runners, AIService, policy and
grounding, answered by the offline DemoProvider. Nothing leaves the process.
"""

import json

import pytest

from backend.ai.providers.demo import DEMO_NOTE, DemoProvider
from backend.ai.registry import ProviderRegistry
from backend.ai.service import AIConfig, AIService
from backend.ai.setup import verified_local_destinations
from backend.ai.tasks import TASKS
from backend.ai.types import AIMessage, AIRequest
from backend.main import app
from backend.modules.ai_governance.consents import DatabaseConsentChecker
from backend.modules.ai_governance.usage import DailyLimits, DatabaseUsageGate
from backend.modules.thesis_analysis import jobs
from backend.modules.thesis_analysis.service import get_analysis_service
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import load_catalog
from backend.tests.ai_support import TODAY
from backend.tests.test_thesis_analysis import cancel_active_jobs, make_student, no_ocr  # noqa: F401

CATALOG = load_catalog()
API = "/api/v1/documents"


@pytest.fixture
def demo_service():
    cancel_active_jobs()
    policy = PolicyEngine(catalog=CATALOG, profile="default", today=TODAY, consent_waived=True,
                          consent=DatabaseConsentChecker(CATALOG),
                          verified_local_destinations=verified_local_destinations(CATALOG, {}))
    service = AIService(
        config=AIConfig(enabled=True, default_model="demo/sample"), catalog=CATALOG, policy=policy,
        usage=DatabaseUsageGate(policy=policy, catalog=CATALOG, limits=DailyLimits(10**4, 10**8, 10**5, 10**9)),
        providers=ProviderRegistry(CATALOG, environ={}),          # the real registry: no keys at all
        tasks=TASKS, sleep=lambda seconds: None,
    )
    app.dependency_overrides[get_analysis_service] = lambda: service
    yield service
    app.dependency_overrides.pop(get_analysis_service, None)
    cancel_active_jobs()


def run(service, *kinds):
    control = jobs.WorkerControl(kinds)
    while jobs.run_next_job(service, control=control):
        pass


def test_the_demo_model_needs_no_key_and_stays_on_the_machine():
    model = CATALOG.models["demo/sample"]
    destination = CATALOG.destinations[model.destination]
    assert destination.leaves_machine is False
    assert CATALOG.providers[destination.provider].api_key_env == ""
    assert isinstance(ProviderRegistry(CATALOG, environ={}).get("demo"), DemoProvider)


def test_the_whole_workflow_runs_on_the_sample_thesis_without_a_key(client, demo_service):
    headers = make_student(client)
    created = client.post(f"{API}/sample", headers=headers)
    assert created.status_code == 201
    document_id = created.json()["id"]
    assert created.json()["original_filename"] == "sample_thesis.pdf"
    assert client.post(f"{API}/{document_id}/process", headers=headers).status_code == 200

    assert client.post(f"{API}/{document_id}/analysis", headers=headers, json={}).status_code == 202
    run(demo_service, "analysis")
    analysis = client.get(f"{API}/{document_id}/analysis", headers=headers).json()
    assert {a["status"] for a in analysis["latest_attempts"]} == {"succeeded"}
    by_aspect = {a["aspect"]: a["items"] for a in analysis["aspects"]}
    assert len(by_aspect) == 7 and all(by_aspect.values())
    statuses = {i["status"] for items in by_aspect.values() for i in items}
    assert "contradictory" in statuses                      # the planted contradictions are found
    assert all(e["location_valid"] for items in by_aspect.values() for i in items for e in i["evidence"])

    assert client.post(f"{API}/{document_id}/questions", headers=headers, json={}).status_code == 202
    run(demo_service, "questions")
    questions = client.get(f"{API}/{document_id}/questions", headers=headers).json()
    selected = [q for q in questions["questions"] if q["selected"]]
    assert len(selected) >= 10

    session = client.post(f"{API}/{document_id}/viva/sessions", headers=headers, json={"max_turns": 2}).json()
    turn = session["current_turn"]
    answer = ("I accept that without a comparison group I cannot rule out the assignments or the mid-term test, "
              "so a comparison group design would be needed to show the workshops caused the change.")
    response = client.post(f"{API}/{document_id}/viva/sessions/{session['session_id']}/answers", headers=headers,
                           json={"turn_id": turn["turn_id"], "answer": answer})
    assert response.status_code == 202
    run(demo_service, "evaluation")
    session = client.get(f"{API}/{document_id}/viva/sessions/{session['session_id']}", headers=headers).json()
    evaluated = [t for t in session["turns"] if t["turn_id"] == turn["turn_id"]][0]
    assert evaluated["evaluation_status"] == "evaluated"
    assert DEMO_NOTE in evaluated["feedback"]


def test_health_reports_demo_mode(client, monkeypatch):
    from backend.config import settings
    monkeypatch.setattr(settings, "ai_enabled", True)
    monkeypatch.setattr(settings, "ai_default_model", "demo/sample")
    assert client.get("/api/v1/health").json()["demo_mode"] is True
    monkeypatch.setattr(settings, "ai_default_model", "groq-free/gpt-oss-120b")
    assert client.get("/api/v1/health").json()["demo_mode"] is False


def _evaluation_request(answer: str) -> AIRequest:
    data = ("[field: question | class: confidential]\nWhy no comparison group?\n\n"
            "[field: expected_points | class: confidential]\nAccepts that other course activities could explain "
            "the change\n\n[field: expected_points | class: confidential]\nProposes a comparison group or "
            "staggered design\n\n[field: answer | class: personal]\n" + answer)
    user = f"The DATA block starts at <<DATA-ab12>> and ends at <</DATA-ab12>>.\n\nTask:\nx\n\n<<DATA-ab12>>\n{data}\n<</DATA-ab12>>"
    return AIRequest(model="demo-sample", messages=(AIMessage("system", "s"), AIMessage("user", user)),
                     max_output_tokens=600, temperature=0.0, timeout_seconds=30, response_format="json_schema",
                     json_schema={"title": "EvaluationOutput"})


def test_the_demo_grader_rewards_answers_that_cover_the_expected_points():
    provider = DemoProvider()
    good = json.loads(provider.generate(_evaluation_request(
        "Other course activities like the assignments could explain the change, so I would add a comparison "
        "group or a staggered design next time to separate the effect of the workshops.")).text)
    empty = json.loads(provider.generate(_evaluation_request("No idea.")).text)
    assert good["outcome"] == "strong" and good["addressed_points"] == [0, 1]
    assert empty["outcome"] == "weak" and empty["addressed_points"] == []
