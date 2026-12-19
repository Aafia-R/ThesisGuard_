"""
Targeted synthetic live test of the literature -> question chain.

    python -m backend.evaluation.literature_questions_live --confirm-live

What it does, in a NEW scratch database and upload folder (scratch_storage/litq_<time>/):
  1  a synthetic account; consent for Groq (viva preparation / confidential) through the API
  2  upload + process the fictional thesis (local)
  3  methodology analysis with the FAKE provider: fixed, grounded items (no external request)
  4  literature: the deterministic plan, its methodology query approved, OpenAlex searched,
     works verified with Crossref, retraction checks           <- OpenAlex 1, Crossref <= 20
  5  question generation for methodology WITH the verified literature, through the real
     Groq service                                              <- Groq 1 (hard cap 3 attempts)
  6  the chain checked and reported; the document deleted through the API

Hard request caps (each refuses BEFORE sending; nothing is retried by this command):
  * OpenAlex 1 and Crossref 20 requests, enforced by a counting transport under the
    literature client (any other host is refused); plus the search's own cap of 21;
  * Groq: the application's usage gate is set to 3 requests for the scratch database
    (the question call, its at most one repair, and any retry all count); the fake
    analysis calls do not use that gate and never leave the process;
  * no Gemini: the only real model is groq-free/gpt-oss-120b.
If no usable (verified, non-retracted) work is found, it stops BEFORE the Groq call.

Verdict:
  PASS          works were supplied to the model and every check held: each supplied work
                is a verified, non-retracted work of THIS document; every cited reference
                resolves to this document's work (id, DOI, title), and its question is valid;
  INCONCLUSIVE  the chain could not be exercised (no usable or no relevant work, or all
                trimmed): the report says which;
  FAIL          a check failed, or a step failed.
Whether the model CITED a work is reported separately ("model_cited"): citing is optional
for the task, so a run without a citation can still PASS.

Isolation: as in backend/evaluation/e2e_synthetic.py (settings for this process only, the
real thesisguard.db never opened and its hash compared, other scratch folders untouched).
"""

import argparse
import json
import os
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

from backend.evaluation.e2e_synthetic import (
    REAL_DATABASE, PROJECT_ROOT, StepFailed, e2e_thesis, file_sha256, literature_chain, question_chain,
    scratch_environment, scratch_paths)

SCRATCH_ROOT = PROJECT_ROOT / "scratch_storage"
API = "/api/v1"
MODEL = "groq-free/gpt-oss-120b"
ASPECT = "methodology"
HOST_CAPS = {"api.openalex.org": 1, "api.crossref.org": 20}
LITERATURE_REQUEST_CAP = sum(HOST_CAPS.values())        # 21
AI_REQUEST_CAP = 3
CONSENTS = (("viva_preparation", "confidential"),)       # questions send thesis excerpts (confidential)


class HostCapTransport(httpx.BaseTransport):
    """Counts requests per host and refuses, BEFORE sending, beyond the cap or to any other host."""

    def __init__(self, inner: httpx.BaseTransport, caps: dict[str, int]):
        from backend.modules.literature.http import LiteratureSourceError
        self._error = LiteratureSourceError
        self.inner, self.caps = inner, dict(caps)
        self.sent = {host: 0 for host in caps}
        self.refused = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host not in self.caps:
            self.refused += 1
            raise self._error("unexpected_host")
        if self.sent[host] >= self.caps[host]:
            self.refused += 1
            raise self._error("request_cap_reached")
        self.sent[host] += 1
        return self.inner.handle_request(request)

    def close(self) -> None:
        self.inner.close()


class RecordingService:
    """Delegates to an AIService and records which works each question call supplied (ids only)."""

    def __init__(self, inner):
        self._inner = inner
        self.supplied_work_ids: list[list[str]] = []

    def run_task(self, task_name, task_input, **kwargs):
        if task_name.startswith("viva_questions."):
            self.supplied_work_ids.append([work.work_id for work in getattr(task_input, "works", [])])
        return self._inner.run_task(task_name, task_input, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def fake_analysis_service(reference, fake):
    """
    The analysis AIService: the FAKE provider (nothing leaves the process), the same catalog and
    policy as `reference`, and an ephemeral usage gate, so its calls never count against (or
    appear among) the provider requests of the scratch database.
    """
    from backend.ai.registry import ProviderRegistry
    from backend.ai.service import AIConfig, AIService
    from backend.ai.tasks import TASKS
    from backend.ai.usage_gate import EphemeralUsageGate
    return AIService(config=AIConfig(enabled=True, default_model="fake/structured"), catalog=reference.catalog,
                     policy=reference.policy, usage=EphemeralUsageGate(reference.policy),
                     providers=ProviderRegistry(reference.catalog, overrides={"fake": lambda: fake}), tasks=TASKS,
                     sleep=lambda _: None)


def analysis_reply(thesis) -> str:
    """The fake provider's methodology analysis: fixed items quoting the fictional thesis exactly."""
    def page_of(quote):
        return next(n for n, page in enumerate(thesis.pages, start=1) if any(b[1] == quote for b in page))

    def item(kind, statement, fact):
        quote = thesis.facts[fact]
        return {"kind": kind, "statement": statement, "status": "stated", "reasoning": None,
                "model_confidence": "high",
                "evidence": [{"source": "D1", "page_number": page_of(quote), "quote": quote}]}

    return json.dumps({"items": [
        item("research_design", "The study uses a quasi-experimental pre-test and post-test rehearsal design.",
             "design"),
        item("data_or_sample", "Forty doctoral candidates were recruited by convenience sampling.", "sampling")]})


def stored_references(document_id: int) -> list[dict]:
    """
    Every stored reference of the document, read from the scratch database BEFORE cleanup:
    work id, basis, and whether an abstract quote was stored. A quote hash is stored only for
    a quote that grounding LOCATED in that work's abstract (grounding drops the candidate
    otherwise), so `abstract_quote_located` is that fact. Never the quote text itself.
    """
    from sqlalchemy import select

    from backend.database.connection import SessionLocal
    from backend.modules.viva_questions.models import QuestionReference
    with SessionLocal() as db:
        rows = db.scalars(select(QuestionReference).where(QuestionReference.document_id == document_id)
                          .order_by(QuestionReference.candidate_id, QuestionReference.position))
        return [{"candidate_id": r.candidate_id, "work_id": r.work_id,
                 "same_document": r.work_document_id == document_id, "basis": r.basis,
                 "abstract_quote_located": r.abstract_quote_sha256 is not None} for r in rows]


def verdict(literature: dict, chain: dict, supplied: list[dict], set_status: str | None) -> tuple[str, list[str]]:
    """PASS / INCONCLUSIVE / FAIL and the content-free reasons."""
    problems = []
    if set_status not in (None, "succeeded"):
        problems.append(f"question_set_{set_status}")
    for work in supplied:
        if not work["found_in_document"]:
            problems.append("supplied_work_not_in_document")
        elif work["verification"] != "crossref_verified":
            problems.append("supplied_work_unverified")
        elif work["retracted"]:
            problems.append("supplied_work_retracted")
    for cited in chain["cited"]:
        if not cited["belongs_to_document"]:
            problems.append("cited_work_not_this_documents")
        if cited["verification"] != "crossref_verified" or cited["retracted"]:
            problems.append("cited_work_not_usable")
        if not cited["question_valid"]:
            problems.append("citing_question_invalid")
    if problems:
        return "FAIL", sorted(set(problems))
    if not literature.get("usable"):
        # Crossref stopped the verification early: the works were found and kept, but none could be verified.
        return "INCONCLUSIVE", [literature.get("search_notice") or "no_usable_works"]
    if not supplied:
        return "INCONCLUSIVE", [chain.get("literature_status") or "no_works_supplied"]
    return "PASS", []


def run_chain(client, analysis_service, question_service: RecordingService, fake_analysis, *, install,
              log=print, report: dict | None = None) -> dict:
    """The six steps; `install(service)` makes the API routes use that AIService."""
    from sqlalchemy import select, text

    from backend.database.connection import SessionLocal
    from backend.modules.literature.models import LiteratureWork
    from backend.modules.thesis_analysis import jobs
    from backend.shared.data_classification import DataClass

    report = {} if report is None else report
    report.setdefault("steps", [])

    def step(name, **details):
        report["steps"].append({"step": name, **details})
        log(f"  [ok] {name}" + (f" ({', '.join(f'{k}={v}' for k, v in details.items())})" if details else ""))

    def expect(response, status, name):
        if response.status_code != status:
            code = (response.json().get("error") or {}).get("code") if response.headers.get(
                "content-type", "").startswith("application/json") else None
            raise StepFailed(f"{name}: HTTP {response.status_code} {code or ''}".strip())
        return response.json() if response.content else None

    def run_jobs(kinds, service):
        control = jobs.WorkerControl(kinds)
        while jobs.run_next_job(service, control=control):
            pass

    # 1. Account and consent (Groq, viva preparation / confidential), then a pre-flight check.
    email, password = f"synthetic.litq.{secrets.token_hex(4)}@example.com", secrets.token_urlsafe(18)
    expect(client.post(f"{API}/auth/register", json={"email": email, "password": password}), 201, "register")
    token = expect(client.post(f"{API}/auth/login", json={"email": email, "password": password}), 200, "login")
    headers = {"Authorization": f"Bearer {token['access_token']}"}
    user_id = expect(client.get(f"{API}/auth/me", headers=headers), 200, "me")["id"]
    destination = question_service.catalog.models[MODEL].destination
    target = next((d for d in expect(client.get(f"{API}/ai/destinations", headers=headers), 200, "destinations")
                   if d["key"] == destination), None)
    if target is None:
        raise StepFailed(f"destination {destination} is not offered")
    for purpose, data_class in CONSENTS:
        expect(client.post(f"{API}/ai/consents", headers=headers, json={
            "destination": destination, "purpose": purpose, "data_class": data_class,
            "acknowledged_terms_checked": target["terms_checked"],
            "acknowledged_text_version": target["consent_text_version"]}), 201, f"consent {purpose}/{data_class}")
        decision = question_service.policy.authorize(destination=destination, data_class=DataClass.from_label(
            data_class), purpose=purpose, user_id=user_id)
        if decision.outcome != "allow":
            raise StepFailed(f"policy pre-flight refused {purpose}/{data_class}: {decision.outcome}")
    step("synthetic account and consent", user_id=user_id, destination=destination,
         profile=question_service.policy.profile)

    # 2. The fictional thesis.
    thesis = e2e_thesis()
    document_id = expect(client.post(f"{API}/documents/upload", headers=headers, files={
        "file": ("fictional-thesis.pdf", thesis.pdf(), "application/pdf")}), 201, "upload")["id"]
    expect(client.post(f"{API}/documents/{document_id}/process", headers=headers), 200, "process")
    step("fictional thesis uploaded and processed", document_id=document_id)

    # 3. Analysis with the FAKE provider (nothing leaves the process).
    fake_analysis.queue(analysis_reply(thesis))
    install(analysis_service)
    expect(client.post(f"{API}/documents/{document_id}/analysis", headers=headers, json={"aspects": [ASPECT]}),
           202, "analysis")
    run_jobs(("analysis",), analysis_service)
    analysis = expect(client.get(f"{API}/documents/{document_id}/analysis", headers=headers), 200, "analysis view")
    items = sum(len(a["items"]) for a in analysis["aspects"] if a["aspect"] == ASPECT)
    if not items:
        raise StepFailed("the fake analysis produced no item")
    step("analysis (fake provider, no external request)", items=items)

    # 4. Literature: the plan's methodology query, OpenAlex, Crossref verification and retraction checks.
    plan = expect(client.post(f"{API}/documents/{document_id}/literature/plan", headers=headers), 200, "plan")
    query = next((q["query"] for q in plan["queries"] if q["aspect"] == ASPECT), None)
    if query is None:
        raise StepFailed("the literature plan has no methodology query")
    search = expect(client.post(f"{API}/documents/{document_id}/literature/searches", headers=headers, json={
        "queries": [query], "sources": ["openalex"], "acknowledge_topic_disclosure": True}), 202, "search")
    run_jobs(("literature",), None)
    search = expect(client.get(f"{API}/documents/{document_id}/literature/searches/{search['search_id']}",
                               headers=headers), 200, "search view")
    view = expect(client.get(f"{API}/documents/{document_id}/literature", headers=headers), 200, "literature")
    literature = literature_chain(view)
    if search["status"] == "succeeded" and search["error_code"]:
        literature["search_notice"] = search["error_code"]      # e.g. verification_incomplete
    report["literature"] = {"query": query, "search": search, "chain": literature,
                            "works": [{k: w.get(k) for k in ("work_id", "title", "doi", "year", "verification",
                                                             "retracted", "usable_as_evidence")}
                                      for w in view.get("works") or []]}
    step("literature", status=search["status"], requests=search["requests_made"], error=search["error_code"],
         **literature)

    # 5. Questions with the verified literature, through the real provider (skipped if nothing is usable).
    chain, supplied, set_status = {"cited": [], "literature_status": None, "works_supplied": 0}, [], None
    if literature["usable"]:
        install(question_service)
        expect(client.post(f"{API}/documents/{document_id}/questions", headers=headers,
                           json={"aspects": [ASPECT], "use_literature": True}), 202, "questions")
        run_jobs(("questions",), question_service)
        questions = expect(client.get(f"{API}/documents/{document_id}/questions", headers=headers,
                                      params={"include_candidates": "true"}), 200, "questions view")
        set_status = (questions.get("question_set") or {}).get("status")
        chain = question_chain(questions, view, (ASPECT,))
        ids = [int(i) for call in question_service.supplied_work_ids for i in call]
        with SessionLocal() as db:
            rows = {w.id: w for w in db.scalars(select(LiteratureWork).where(LiteratureWork.id.in_(ids or [-1])))}
        supplied = [{"work_id": i, "found_in_document": i in rows and rows[i].document_id == document_id,
                     "doi": rows[i].doi if i in rows else None,
                     "verification": rows[i].verification if i in rows else None,
                     "retracted": bool(rows[i].retracted) if i in rows else None} for i in ids]
        references = stored_references(document_id)
        report["questions"] = {"status": set_status, "error": (questions.get("question_set") or {}).get("error_code"),
                               "references_stored": references,
                               # the thesis is fictional, so its quotes are safe to keep in the report
                               "questions": [{k: q.get(k) for k in ("text", "selected", "valid", "invalid_reasons",
                                                                    "thesis_evidence", "external_references",
                                                                    "literature_link")}
                                             for q in questions.get("questions") or []],
                               "chain": chain, "supplied_works": supplied}
        aspect = chain["per_aspect"][ASPECT]
        step("questions (real provider)", status=set_status, returned=aspect["candidates_returned"],
             dropped_by_grounding=aspect["dropped_by_grounding"], grounding_failures=aspect["grounding_failures"],
             dropped_by_rules=aspect["dropped_by_rules"], kept=aspect["candidates_kept"],
             works_supplied=len(supplied), literature_status=chain["literature_status"],
             cited_references=len(chain["cited"]),
             abstract_quotes_located=sum(r["abstract_quote_located"] for r in references),
             internal_labels_removed=aspect["internal_labels_removed"])
    else:
        log("  [skip] questions: no usable (verified, non-retracted) work, so no provider request is made")

    result, reasons = verdict(literature, chain, supplied, set_status)
    report["verdict"] = {"result": result, "reasons": reasons, "model_cited": bool(chain["cited"]),
                         "literature_status": chain.get("literature_status")}

    # 6. Provider usage (metadata only), then cleanup through the API.
    with SessionLocal() as db:
        records = db.execute(text("SELECT model_key, outcome, transmitted FROM ai_call_records WHERE user_id = :u"),
                             {"u": user_id}).all()
    report["provider_requests"] = [{"model": r[0], "outcome": r[1], "transmitted": bool(r[2])} for r in records]
    expect(client.delete(f"{API}/documents/{document_id}", headers=headers), 204, "delete document")
    with SessionLocal() as db:
        left = {t: db.execute(text(f"SELECT count(*) FROM {t} WHERE document_id = :d"), {"d": document_id}).scalar()
                for t in ("document_pages", "analysis_items", "literature_works", "question_sets")}
    report["cleanup"] = {"rows_left_for_document": left}
    if any(left.values()):
        raise StepFailed("document deletion left rows behind")
    step("cleanup through the API", provider_requests=len(records), rows_left=0)
    return report


def scratch_settings(database: Path, uploads: Path) -> dict[str, str]:
    env = scratch_environment(database, uploads, MODEL)
    env.update({"AI_USER_DAILY_REQUEST_LIMIT": str(AI_REQUEST_CAP), "AI_GLOBAL_DAILY_REQUEST_LIMIT": str(AI_REQUEST_CAP),
                "LITERATURE_MAX_REQUESTS_PER_SEARCH": str(LITERATURE_REQUEST_CAP)})
    return env


def main(argv=None, out=print) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.evaluation.literature_questions_live",
                                     description="Targeted synthetic live test of the literature -> question chain.")
    parser.add_argument("--confirm-live", action="store_true",
                        help="required: up to 1 OpenAlex, 20 Crossref and 3 Groq requests will be made")
    args = parser.parse_args(argv)
    if not args.confirm_live:
        out("Refused: this makes real OpenAlex, Crossref and Groq requests. Add --confirm-live. Nothing was created.")
        return 2
    if "backend.config" in sys.modules:
        out("Refused: ThesisGuard settings were already loaded in this process, so the scratch database "
            "cannot be guaranteed. Run it as its own command. Nothing was created.")
        return 2

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder, database, uploads = scratch_paths(SCRATCH_ROOT, stamp, prefix="litq")
    real_before = file_sha256(REAL_DATABASE)
    folder.mkdir(parents=True, exist_ok=False)
    os.environ.update(scratch_settings(database, uploads))

    # Only now is the application imported: it reads the scratch settings.
    from fastapi.testclient import TestClient

    from backend.ai.providers.fake import FakeProvider
    from backend.ai.setup import build_ai_service, check_ai_startup
    from backend.config import settings
    from backend.main import app
    from backend.modules.literature import runner as literature_runner
    from backend.modules.literature.http import LiteratureClient, openalex_api_key
    from backend.modules.thesis_analysis.service import get_analysis_service

    if Path(settings.database_url.removeprefix("sqlite:///")).resolve() != database.resolve():
        out("Refused: the database setting does not point at the scratch database.")
        return 2
    from backend.database.init_db import init_db
    init_db()

    transport = HostCapTransport(httpx.HTTPTransport(), HOST_CAPS)
    out(f"ThesisGuard literature -> question live test: model={MODEL}; caps OpenAlex 1, Crossref 20, Groq "
        f"{AI_REQUEST_CAP}")
    out(f"  scratch folder: {folder}")
    report, exit_code, clients_made = {}, 1, []
    try:
        check_ai_startup(settings)
        live = build_ai_service(settings)
        fake = FakeProvider()
        analysis_service = fake_analysis_service(live, fake)   # fake calls never count against the Groq cap
        def client_factory(stopping):
            client = LiteratureClient(contact_email=settings.literature_contact_email,
                                      max_requests=LITERATURE_REQUEST_CAP, transport=transport, stopping=stopping,
                                      openalex_api_key=openalex_api_key())
            clients_made.append(client)                       # kept for its content-free request trace
            return client

        literature_runner.CLIENT_FACTORY = client_factory
        out(f"  crossref_mailto={'configured' if settings.literature_contact_email else 'absent'}; "
            f"openalex_api_key={'configured' if openalex_api_key() else 'absent'}")

        def install(service):
            app.dependency_overrides[get_analysis_service] = lambda: service

        run_chain(TestClient(app), analysis_service, RecordingService(live), fake, install=install, log=out,
                  report=report)
        result = report["verdict"]["result"]
        exit_code = {"PASS": 0, "INCONCLUSIVE": 3}.get(result, 1)
        out(f"RESULT: {result}" + (f" ({', '.join(report['verdict']['reasons'])})" if report["verdict"]["reasons"]
                                   else "") + f"; model_cited={report['verdict']['model_cited']}")
    except Exception as error:                                # content-free reason only
        reason = str(error) if isinstance(error, StepFailed) else type(error).__name__
        report.setdefault("failure", reason)
        out(f"RESULT: FAIL at a step: {reason}")
    finally:
        literature_runner.CLIENT_FACTORY = None
        app.dependency_overrides.pop(get_analysis_service, None)
        trace = [entry for client in clients_made for entry in client.trace]
        report.update({"model": MODEL, "literature_trace": trace,
                       "crossref_contact_configured": bool(settings.literature_contact_email),
                       "literature_requests_sent": dict(transport.sent),
                       "literature_requests_refused_by_cap": transport.refused, "scratch_folder": str(folder),
                       "real_database_unchanged": file_sha256(REAL_DATABASE) == real_before})
        (folder / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        out(f"  literature requests sent: {transport.sent} (refused by cap: {transport.refused})")
        for entry in trace:                                   # metadata only: no URL, DOI, query, key or body
            if entry["status"] != 200:
                out(f"    {entry['source']} {entry['kind']}: status={entry['status']} error={entry['error']} "
                    f"retry_after={entry.get('retry_after')} rate_limit={entry.get('rate_limit')} "
                    f"elapsed_ms={entry['elapsed_ms']}")
        out(f"  real database unchanged: {report['real_database_unchanged']}")
        out(f"  report: {folder / 'report.json'}")
        out(f"  to remove everything: Remove-Item -Recurse -Force \"{folder}\"")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
