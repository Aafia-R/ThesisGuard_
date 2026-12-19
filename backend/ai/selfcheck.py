"""
Mock-only provider self-check.

    python -m backend.ai.selfcheck --mock [--provider groq|gemini|ollama|all]

Builds the REAL OpenAICompatibleProvider for each provider's catalog
configuration, but with an injected httpx.MockTransport that answers in that
provider's response format. It then runs the complete AIService.run_task
pipeline (policy, prompt envelope, provider schema, adapter, validation,
grounding, transmission records) on a built-in SYNTHETIC diagnostic page.

Safety:
  * there is NO live mode: without --mock the command refuses to run;
  * the registry is built with require_injected_transport=True, so building
    any network-capable adapter is an error, and every request is answered
    by the mock: nothing leaves this machine;
  * no credentials are read: mock adapters use a placeholder credential,
    which the registry only accepts together with a mock transport.
Output is metadata only.
"""

import argparse
import json
import sys
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, InstanceOf

from backend.ai.evidence import SuppliedPage, ThesisEvidence
from backend.ai.registry import PLACEHOLDER_CREDENTIAL, ProviderRegistry
from backend.ai.service import Actor, AIConfig, AIService
from backend.ai.usage_gate import EphemeralUsageGate
from backend.ai.setup import verified_local_destinations
from backend.ai.tasks import GuardrailPolicy, TaskRegistry, TaskSpec
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import load_catalog
from backend.shared.data_classification import ClassifiedText, DataClass

PROVIDERS = ("groq", "gemini", "ollama")

# Synthetic diagnostic content: invented text, never thesis data.
DIAGNOSTIC_PAGE = (
    "Diagnostic page. The synthetic study surveyed forty imaginary participants "
    "using an invented questionnaire to test the ThesisGuard pipeline."
)
DIAGNOSTIC_QUOTE = "surveyed forty imaginary participants"


class DiagnosticInput(BaseModel):
    pages: list[InstanceOf[SuppliedPage]]


class DiagnosticItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=10, max_length=300)
    evidence: list[ThesisEvidence] = Field(min_length=1, max_length=2)
    note: str | None = Field(default=None, max_length=200)


class DiagnosticOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[DiagnosticItem] = Field(min_length=1, max_length=2)


def diagnostic_task() -> TaskSpec:
    return TaskSpec(
        # version 2: evidence offsets are no longer in the model-facing schema
        name="provider_selfcheck", version=2, role="pipeline self-check",
        responsibilities=("Ask one question about the diagnostic page, quoting it exactly.",),
        prohibited=("Anything other than the diagnostic question.",),
        purpose="diagnostics", input_model=DiagnosticInput, output_model=DiagnosticOutput,
        build_instructions=lambda _: "Ask one question about the diagnostic page and quote it.",
        guardrails=GuardrailPolicy(), max_output_tokens=400,
    )


def diagnostic_input() -> DiagnosticInput:
    page = SuppliedPage(0, 1, ClassifiedText(DIAGNOSTIC_PAGE, DataClass.SYNTHETIC, "selfcheck"))
    return DiagnosticInput(pages=[page])


def mock_completion(provider: str, model: str, content: str, *, finish_reason="stop",
                    usage=True, status=200, headers=None) -> httpx.Response:
    """A provider-shaped chat-completions response."""
    body = {
        "id": "mock-1", "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "finish_reason": finish_reason,
                     "message": {"role": "assistant", "content": content}}],
    }
    if usage:
        body["usage"] = {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160}
    default_headers = {}
    if provider == "groq":
        default_headers = {
            "x-ratelimit-limit-requests": "1000", "x-ratelimit-remaining-requests": "999",
            "x-ratelimit-reset-requests": "1m26.4s", "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "7800", "x-ratelimit-reset-tokens": "1.5s",
        }
    return httpx.Response(status, json=body, headers={**default_headers, **(headers or {})})


def good_diagnostic_output() -> str:
    return json.dumps({"items": [{
        "question": "How were the imaginary participants selected for this synthetic study?",
        "evidence": [{"source": "D1", "page_number": 1, "quote": DIAGNOSTIC_QUOTE,
                      "start_offset": None, "end_offset": None}],
        "note": None,
    }]})


def run_provider(provider: str, out=print) -> bool:
    catalog = load_catalog()
    model = next(
        m for m in catalog.models.values()
        if catalog.destinations[m.destination].provider == provider
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return mock_completion(provider, model.provider_model, good_diagnostic_output())

    registry = ProviderRegistry(
        catalog, environ={}, transport=httpx.MockTransport(handler),
        placeholder_credentials=True, require_injected_transport=True,
    )
    tasks = TaskRegistry()
    tasks.register(diagnostic_task())
    policy = PolicyEngine(catalog=catalog, profile="default",
                          verified_local_destinations=verified_local_destinations(catalog, {}))
    service = AIService(
        config=AIConfig(enabled=True, default_model=model.key),
        catalog=catalog,
        policy=policy,
        # Mock-only: synthetic data, nothing leaves the machine, nothing is
        # recorded in the database.
        usage=EphemeralUsageGate(policy),
        providers=registry, tasks=tasks, sleep=lambda _: None,
    )

    result = service.run_task("provider_selfcheck", diagnostic_input(), actor=Actor(0))
    adapter = registry.get(catalog.destinations[model.destination].provider)
    assert adapter.uses_injected_transport, "adapter is not using the mock transport"

    request = seen[0]
    body = json.loads(request.content)
    expected_host = urlsplit(str(adapter._client.base_url)).hostname
    auth = request.headers.get("authorization")
    checks = {
        "mock_transport_only": adapter.uses_injected_transport and len(seen) == 1,
        "endpoint_host": request.url.host == expected_host and request.url.path.endswith("/chat/completions"),
        "auth_header": (auth == f"Bearer {PLACEHOLDER_CREDENTIAL}")
                       if catalog.providers[provider].auth == "bearer" else auth is None,
        "structured_output": body.get("response_format", {}).get("type") == "json_schema",
        "no_tools": "tools" not in body and "functions" not in body,
        "grounded": result.grounding.quotes_located == 1,
        "semantic_support_not_claimed": result.grounding.semantic_support == "not_evaluated",
    }
    passed = all(checks.values())
    out(f"[{provider}] model={model.key} capability_source={model.capability_source} "
        f"attempts={result.provenance.attempts} usage_in={result.provenance.input_tokens} "
        f"usage_out={result.provenance.output_tokens} -> {'PASS' if passed else 'FAIL'}")
    for name, ok in checks.items():
        out(f"    {'ok ' if ok else 'BAD'} {name}")
    registry.close()
    return passed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.ai.selfcheck", description=__doc__.split("\n\n")[0])
    parser.add_argument("--mock", action="store_true", help="run against mocked provider responses (required)")
    parser.add_argument("--provider", choices=(*PROVIDERS, "all"), default="all")
    args = parser.parse_args(argv)

    if not args.mock:
        print("Live provider checks are not available in this version. Use --mock "
              "(nothing is sent anywhere).", file=sys.stderr)
        return 2

    providers = PROVIDERS if args.provider == "all" else (args.provider,)
    print("ThesisGuard AI self-check (MOCK ONLY: no network, no credentials, synthetic data)")
    results = [run_provider(provider) for provider in providers]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
