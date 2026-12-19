"""
Synthetic-only end-to-end run (cloud provider work, Phase 2).

    python -m backend.evaluation.e2e_synthetic --provider groq --confirm-live

Drives the REAL application (API routes, job runners, AIService, policy,
consent, usage gate, grounding, literature client) through the whole student
workflow with an ENTIRELY FICTIONAL thesis:

  1  a dedicated synthetic account in a NEW scratch database
  2  consent for the cloud destination, granted through the consent API
  3  upload + process the fictional thesis
  4  analysis: methodology, then results (one model call each)
  5  literature: the deterministic plan, the first query approved, OpenAlex
     searched, works verified with Crossref (no model call)
  6  question generation for methodology, with the verified literature (one call)
  7  a viva of at most 2 turns with fictional answers (one call per answer)
  8  usage records, then cleanup through the API (deletion cascades checked)

Isolation (nothing here touches your real data):
  * everything lives in scratch_storage/e2e_<time>/ (git-ignored): its own
    SQLite database (built by the real migrations) and its own upload folder.
    The real thesisguard.db is never opened; its hash is compared before and
    after the run;
  * AI_ENABLED=true, DATA_POLICY_PROFILE=fyp_demo and LITERATURE_SEARCH_ENABLED
    are set in THIS PROCESS's environment only (before the application is
    imported). Your .env and every other process keep AI off and the default
    profile. Provider keys are read from .env as usual and never printed;
  * the application is driven in-process (FastAPI TestClient): no server,
    no port, no background worker. Jobs run one at a time, explicitly.

Cost and quota controls:
  * the application's own daily usage gate is set to AI_REQUEST_CAP requests
    for this scratch database: it refuses (before sending) any attempt beyond
    it, retries and repairs included;
  * the literature client is capped at LITERATURE_REQUEST_CAP requests;
  * a pause between model calls (default 65 s) keeps one call per minute,
    under Groq's free-plan tokens-per-minute limit.

Output: report.json in the scratch folder (synthetic content, metadata,
usage records) and a metadata-only summary on screen. Delete the scratch
folder to remove everything; the real database never contained any of it.
"""

import argparse
import hashlib
import json
import os
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRATCH_ROOT = PROJECT_ROOT / "scratch_storage"
REAL_DATABASE = PROJECT_ROOT / "thesisguard.db"
API = "/api/v1"

PROVIDERS = {"groq": "groq-free/gpt-oss-120b"}      # Gemini follows after the Groq run is reviewed
ANALYSIS_ASPECTS = ("methodology", "results")
QUESTION_ASPECTS = ("methodology",)
MAX_TURNS = 2
AI_REQUEST_CAP = 20
LITERATURE_REQUEST_CAP = 25
DEFAULT_PAUSE_SECONDS = 65
# Exactly what each AI purpose needs: analysis sends thesis text (confidential);
# viva preparation sends thesis text and the student's answers (personal).
CONSENTS = (("thesis_analysis", "confidential"), ("viva_preparation", "confidential"),
            ("viva_preparation", "personal"))
# Fictional answers from a fictional student.
ANSWERS = (
    "A randomised design was not possible because candidates chose their own rehearsal dates, so I used a "
    "pre-test and post-test design and treated maturation and self-selection as threats to validity.",
    "I accept that the single setting limits generalisation; a randomised trial across several settings "
    "with examiner ratings would test whether the confidence gain reflects real viva performance.",
)


class StepFailed(Exception):
    """A workflow step did not do what it should; the message is content-free."""


# --- The fictional thesis -------------------------------------------------------------------------------


def e2e_thesis():
    """
    The CP7/CP8 test thesis VIVA (invented text whose exact sentences the tests
    pin down), with a clearly fictional title page, running header and
    reference list: no real person, institution or publication is named.
    """
    from dataclasses import replace

    from backend.tests.thesis_fixtures import VIVA, p
    title = [p("Rehearsing for the Thesis Viva: A Fictional Study"),
             p("An entirely fictional thesis for ThesisGuard end-to-end testing"),
             p("No real people, institutions, publications or data")]
    references = [p("Quillfeather, A. (2019). Rehearsal in Imaginary Exams. Fictional Journal."),
                  p("Marrowby, T. (2021). Invented Oral Defence Practices. Imaginary Review.")]
    pages = [title, *VIVA.pages[1:-1], [VIVA.pages[-1][0], *references]]
    return replace(VIVA, name="e2e-fictional", running_header="Fictional Rehearsal Study 2026", pages=pages)


# --- Safety helpers -----------------------------------------------------------------------------------------


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scratch_paths(root: Path, stamp: str, prefix: str = "e2e") -> tuple[Path, Path, Path]:
    """The scratch folder, database and upload folder. Never the real database."""
    folder = (root / f"{prefix}_{stamp}").resolve()
    database = folder / "e2e.db"
    if database.resolve() == REAL_DATABASE.resolve() or folder == PROJECT_ROOT.resolve():
        raise StepFailed("refusing: the scratch database would be the real database")
    return folder, database, folder / "uploads"


def scratch_environment(database: Path, uploads: Path, model_key: str) -> dict[str, str]:
    """Settings for THIS process only (set before the application is imported)."""
    return {
        "DATABASE_URL": f"sqlite:///{database.as_posix()}",
        "UPLOAD_DIRECTORY": str(uploads),
        "JWT_SECRET_KEY": secrets.token_hex(32),
        "AI_ENABLED": "true",
        "AI_DEFAULT_MODEL": model_key,
        "AI_TASK_MODELS": "{}",
        "DATA_POLICY_PROFILE": "fyp_demo",
        "AI_USER_DAILY_REQUEST_LIMIT": str(AI_REQUEST_CAP),
        "AI_GLOBAL_DAILY_REQUEST_LIMIT": str(AI_REQUEST_CAP),
        "AI_MAINTENANCE_ENABLED": "false",
        "LITERATURE_SEARCH_ENABLED": "true",
        "LITERATURE_TRUST_SOURCES": "false",      # these tools measure the Crossref verification chain
        "LITERATURE_MAX_REQUESTS_PER_SEARCH": str(LITERATURE_REQUEST_CAP),
        "VOICE_ENABLED": "false",
    }


# --- Literature chain metrics (report only: they never change what the workflow does) -----------------------


def literature_chain(view: dict) -> dict:
    """Counts from the literature view: found -> Crossref-verified -> retracted -> usable as evidence."""
    works = view.get("works") or []
    return {"found": len(works),
            "crossref_verified": sum(w.get("verification") == "crossref_verified" for w in works),
            "retracted": sum(bool(w.get("retracted")) for w in works),
            "usable": sum(bool(w.get("usable_as_evidence")) for w in works)}


def question_chain(questions: dict, literature_view: dict, aspects) -> dict:
    """
    What the question step did with the literature, per aspect (coverage), and every cited
    reference checked against THIS document's literature (same work id, same DOI, verified,
    not retracted, question still valid). Supplying works and the model citing one are
    reported separately: citing is optional, so 'supplied_not_cited' is not a failure.
    """
    coverage = ((questions.get("question_set") or {}).get("coverage") or {})
    per_aspect = {aspect: {key: (coverage.get(aspect) or {}).get(key) for key in (
        "works_usable", "works_ranked", "works_trimmed", "works_supplied", "with_literature", "literature_status",
        # what happened to the model's candidates (counts and content-free reason codes only)
        "candidates_returned", "dropped_by_grounding", "grounding_failures", "dropped_by_rules", "candidates_kept",
        "internal_labels_removed")}
        for aspect in aspects}
    works = {w["work_id"]: w for w in literature_view.get("works") or []}
    cited = []
    for question in questions.get("questions") or []:
        for ref in question.get("external_references") or []:
            work = works.get(ref.get("work_id"))
            cited.append({
                "question_id": question["question_id"], "selected": question["selected"],
                "work_id": ref.get("work_id"), "doi": ref.get("doi"), "title": ref.get("title"),
                "basis": ref.get("basis"), "verification": ref.get("verification"), "retracted": ref.get("retracted"),
                "belongs_to_document": work is not None and work.get("doi") == ref.get("doi")
                                       and work.get("title") == ref.get("title"),
                "question_valid": question.get("valid")})
    statuses = [a["literature_status"] for a in per_aspect.values() if a["literature_status"]]
    return {"per_aspect": per_aspect, "cited": cited,
            "works_supplied": sum(a["works_supplied"] or 0 for a in per_aspect.values()),
            "literature_status": statuses[0] if len(set(statuses)) == 1 else ",".join(statuses) or None,
            "all_citations_consistent": all(c["belongs_to_document"] and c["verification"] == "crossref_verified"
                                            and not c["retracted"] and c["question_valid"] for c in cited)}


# --- The workflow (also run offline by the tests, with a fake provider and fake literature) -----------------


def run_workflow(client, service, *, destination: str, pause: float, sleep=time.sleep, log=print,
                 report: dict | None = None) -> dict:
    """
    Runs the whole student workflow through the API. `service` is the AIService
    the job runners use (the caller also installs it for the API routes).
    Fills and returns `report` (synthetic content and metadata), so a failure keeps the steps done so far.
    """
    from backend.database.connection import SessionLocal
    from backend.modules.thesis_analysis import jobs
    from backend.shared.data_classification import DataClass
    from sqlalchemy import text

    report = {} if report is None else report
    report.update({"steps": [], "destination": destination})
    ai_calls_started = {"count": 0}

    def step(name: str, **details):
        report["steps"].append({"step": name, **details})
        log(f"  [ok] {name}" + (f" ({', '.join(f'{k}={v}' for k, v in details.items())})" if details else ""))

    def expect(response, status: int, name: str):
        if response.status_code != status:
            code = (response.json().get("error") or {}).get("code") if response.headers.get(
                "content-type", "").startswith("application/json") else None
            raise StepFailed(f"{name}: HTTP {response.status_code} {code or ''}".strip())
        return response.json() if response.content else None

    def run_jobs(kinds: tuple[str, ...], ai: bool):
        if ai:
            if ai_calls_started["count"]:
                log(f"  ... pausing {pause:.0f} s (provider tokens-per-minute limit)")
                sleep(pause)
            ai_calls_started["count"] += 1
        control = jobs.WorkerControl(kinds)
        while jobs.run_next_job(service if ai else None, control=control):
            pass

    # 1. A dedicated synthetic account.
    email = f"synthetic.e2e.{secrets.token_hex(4)}@example.com"
    password = secrets.token_urlsafe(18)
    expect(client.post(f"{API}/auth/register", json={"email": email, "password": password}), 201, "register")
    token = expect(client.post(f"{API}/auth/login", json={"email": email, "password": password}), 200, "login")
    headers = {"Authorization": f"Bearer {token['access_token']}"}
    user_id = expect(client.get(f"{API}/auth/me", headers=headers), 200, "me")["id"]
    step("synthetic account created", user_id=user_id)

    # 2. Consent through the consent API, then a pre-flight policy check (nothing sent).
    destinations = expect(client.get(f"{API}/ai/destinations", headers=headers), 200, "destinations")
    target = next((d for d in destinations if d["key"] == destination), None)
    if target is None:
        raise StepFailed(f"destination {destination} is not offered")
    for purpose, data_class in CONSENTS:
        expect(client.post(f"{API}/ai/consents", headers=headers, json={
            "destination": destination, "purpose": purpose, "data_class": data_class,
            "acknowledged_terms_checked": target["terms_checked"],
            "acknowledged_text_version": target["consent_text_version"]}), 201, f"consent {purpose}/{data_class}")
    for purpose, data_class in CONSENTS:
        decision = service.policy.authorize(destination=destination, data_class=DataClass.from_label(data_class),
                                            purpose=purpose, user_id=user_id)
        if decision.outcome != "allow":
            raise StepFailed(f"policy pre-flight refused {purpose}/{data_class}: {decision.outcome}")
    step("consents granted and policy pre-flight allowed", consents=len(CONSENTS), profile=service.policy.profile)

    # 3. The fictional thesis.
    thesis = e2e_thesis()
    document = expect(client.post(f"{API}/documents/upload", headers=headers,
                                  files={"file": ("fictional-thesis.pdf", thesis.pdf(), "application/pdf")}),
                      201, "upload")
    document_id = document["id"]
    processed = expect(client.post(f"{API}/documents/{document_id}/process", headers=headers), 200, "process")
    step("fictional thesis uploaded and processed", document_id=document_id, status=processed["processing_status"])

    # 4. Analysis, one aspect (= one model call) at a time.
    for aspect in ANALYSIS_ASPECTS:
        expect(client.post(f"{API}/documents/{document_id}/analysis", headers=headers, json={"aspects": [aspect]}),
               202, f"analysis {aspect}")
        run_jobs(("analysis",), ai=True)
    analysis = expect(client.get(f"{API}/documents/{document_id}/analysis", headers=headers), 200, "analysis view")
    report["analysis"] = {
        "aspects": [{"aspect": a["aspect"], "model_key": a["model_key"], "coverage": a["coverage"],
                     "items": [{"kind": i["kind"], "status": i["status"], "statement": i["statement"],
                                "confidence": i["model_confidence"],
                                "quotes": [{"page": e["page_number"], "quote": e["quote"], "match": e["match"],
                                            "location_valid": e["location_valid"]} for e in i["evidence"]]}
                               for i in a["items"]]} for a in analysis["aspects"]],
        "latest_attempts": analysis["latest_attempts"],
    }
    analysed = [a for a in report["analysis"]["aspects"] if a["items"]]
    step("analysis", aspects_with_items=len(analysed),
         items=sum(len(a["items"]) for a in analysed),
         failed=[r["aspect"] for r in analysis["latest_attempts"] if r["status"] == "failed"])
    if not analysed:
        raise StepFailed("analysis produced no result, so literature and questions cannot follow")

    # 5. Literature: the deterministic plan, its first query approved, OpenAlex + Crossref verification.
    plan = expect(client.post(f"{API}/documents/{document_id}/literature/plan", headers=headers), 200, "plan")
    if not plan["queries"]:
        raise StepFailed("the literature plan has no query")
    query = plan["queries"][0]["query"]
    search = expect(client.post(f"{API}/documents/{document_id}/literature/searches", headers=headers, json={
        "queries": [query], "sources": ["openalex"], "acknowledge_topic_disclosure": True}), 202, "search")
    run_jobs(("literature",), ai=False)
    search = expect(client.get(f"{API}/documents/{document_id}/literature/searches/{search['search_id']}",
                               headers=headers), 200, "search view")
    literature = expect(client.get(f"{API}/documents/{document_id}/literature", headers=headers), 200, "literature")
    report["literature"] = {"query": query, "search": search, "view": literature,
                            "chain": literature_chain(literature)}
    step("literature", status=search["status"], works=search["works_found"], requests=search["requests_made"],
         error=search["error_code"], **{k: v for k, v in report["literature"]["chain"].items() if k != "found"})

    # 6. Grounded question generation (with the verified literature).
    expect(client.post(f"{API}/documents/{document_id}/questions", headers=headers,
                       json={"aspects": list(QUESTION_ASPECTS), "use_literature": True}), 202, "questions")
    run_jobs(("questions",), ai=True)
    questions = expect(client.get(f"{API}/documents/{document_id}/questions", headers=headers), 200, "questions view")
    report["questions"] = questions
    selected = [q for q in questions["questions"] if q["selected"]]
    question_set = questions["question_set"] or {}
    chain = question_chain(questions, literature, QUESTION_ASPECTS)
    report["questions_literature"] = chain
    step("questions", status=question_set.get("status"), candidates=len(questions["questions"]),
         selected=len(selected), with_literature=sum(bool(q["external_references"]) for q in selected),
         error=question_set.get("error_code"), literature_status=chain["literature_status"],
         works_supplied=chain["works_supplied"], cited_references=len(chain["cited"]))
    if not selected:
        raise StepFailed("no question was selected, so the viva cannot start")

    # 7. A short viva with fictional answers.
    session = expect(client.post(f"{API}/documents/{document_id}/viva/sessions", headers=headers,
                                 json={"max_turns": MAX_TURNS}), 201, "viva start")
    for answer_text in ANSWERS:
        turn = session.get("current_turn")
        if session["status"] != "active" or not turn:
            break
        expect(client.post(f"{API}/documents/{document_id}/viva/sessions/{session['session_id']}/answers",
                           headers=headers, json={"turn_id": turn["turn_id"], "answer": answer_text}),
               202, "answer")
        run_jobs(("evaluation",), ai=True)
        session = expect(client.get(f"{API}/documents/{document_id}/viva/sessions/{session['session_id']}",
                                    headers=headers), 200, "session view")
    if session["status"] == "active":
        session = expect(client.post(f"{API}/documents/{document_id}/viva/sessions/{session['session_id']}/end",
                                     headers=headers), 200, "end session")
    viva_report = expect(client.get(f"{API}/documents/{document_id}/viva/sessions/{session['session_id']}/report",
                                    headers=headers), 200, "viva report")
    report["viva"] = {"session": session, "report": viva_report}
    turns = session.get("turns") or []
    step("viva", status=session["status"], turns=len(turns),
         evaluated=sum(t.get("evaluation_status") == "evaluated" for t in turns),
         outcomes=[t.get("outcome") for t in turns])

    # 8. Usage records (metadata only), then cleanup through the API.
    report["usage_view"] = expect(client.get(f"{API}/ai/usage", headers=headers), 200, "usage")
    with SessionLocal() as db:
        rows = db.execute(text(
            "SELECT task, attempt_no, attempt_kind, status, transmitted, outcome, input_tokens, output_tokens, "
            "duration_ms, model_key, profile, consent_id IS NOT NULL FROM ai_call_records WHERE user_id = :u "
            "ORDER BY id"), {"u": user_id}).all()
    report["ai_call_records"] = [dict(zip(("task", "attempt_no", "attempt_kind", "status", "transmitted", "outcome",
                                           "input_tokens", "output_tokens", "duration_ms", "model_key", "profile",
                                           "consent_recorded"), row)) for row in rows]
    step("usage records", ai_requests=len(rows), outcomes=sorted({r[5] or "none" for r in rows}),
         input_tokens=sum(r[6] or 0 for r in rows), output_tokens=sum(r[7] or 0 for r in rows))

    expect(client.delete(f"{API}/documents/{document_id}", headers=headers), 204, "delete document")
    with SessionLocal() as db:
        remaining = {table: db.execute(text(f"SELECT count(*) FROM {table} WHERE document_id = :d"),
                                       {"d": document_id}).scalar()
                     for table in ("document_pages", "analysis_runs", "analysis_items", "literature_works",
                                   "question_sets", "viva_sessions")}
        records_kept = db.execute(text("SELECT count(*) FROM ai_call_records WHERE user_id = :u"),
                                  {"u": user_id}).scalar()
    report["cleanup"] = {"rows_left_for_document": remaining, "ai_call_records_kept": records_kept}
    if any(remaining.values()):
        raise StepFailed("document deletion left rows behind")
    step("cleanup through the API", rows_left=0, ai_call_records_kept=records_kept)
    return report


# --- The live command ---------------------------------------------------------------------------------------


def main(argv=None, out=print) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.evaluation.e2e_synthetic",
        description="Synthetic-only end-to-end run of the real workflow on a scratch database.")
    parser.add_argument("--provider", required=True, choices=sorted(PROVIDERS))
    parser.add_argument("--confirm-live", action="store_true",
                        help="required: real model calls (and OpenAlex/Crossref requests) will be made")
    parser.add_argument("--pause-seconds", type=float, default=DEFAULT_PAUSE_SECONDS)
    args = parser.parse_args(argv)

    if not args.confirm_live:
        out("Refused: this makes real provider and literature requests. Add --confirm-live. Nothing was created.")
        return 2
    if "backend.config" in sys.modules:
        out("Refused: ThesisGuard settings were already loaded in this process, so the scratch database "
            "cannot be guaranteed. Run it as its own command. Nothing was created.")
        return 2

    model_key = PROVIDERS[args.provider]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder, database, uploads = scratch_paths(SCRATCH_ROOT, stamp)
    real_before = file_sha256(REAL_DATABASE)
    folder.mkdir(parents=True, exist_ok=False)
    os.environ.update(scratch_environment(database, uploads, model_key))

    # Only now is the application imported: it reads the scratch settings.
    from fastapi.testclient import TestClient

    from backend.ai.setup import build_ai_service, check_ai_startup
    from backend.config import settings
    from backend.main import app
    from backend.modules.thesis_analysis.service import get_analysis_service

    if Path(settings.database_url.removeprefix("sqlite:///")).resolve() != database.resolve():
        out("Refused: the database setting does not point at the scratch database.")
        return 2
    from backend.database.init_db import init_db
    init_db()

    out(f"ThesisGuard synthetic end-to-end run: provider={args.provider} model={model_key}")
    out(f"  scratch folder: {folder}")
    report, exit_code = {}, 0
    try:
        warnings = check_ai_startup(settings)             # configuration errors stop here, before any request
        out(f"  AI startup check passed ({len(warnings)} warning(s), e.g. capabilities not live-verified)")
        service = build_ai_service(settings)
        app.dependency_overrides[get_analysis_service] = lambda: service
        destination = service.catalog.models[model_key].destination
        client = TestClient(app)                          # no lifespan: no background worker, no server
        run_workflow(client, service, destination=destination, pause=args.pause_seconds, log=out, report=report)
        out("RESULT: PASS (every step completed; read report.json for the content)")
    except Exception as error:                            # report what happened, never content
        exit_code = 1
        reason = str(error) if isinstance(error, StepFailed) else type(error).__name__
        if type(error).__name__ == "AIConfigurationError":   # names a setting or variable, never a value
            reason = f"AI configuration: {error}"
        report.setdefault("failure", reason)
        out(f"RESULT: FAIL at a workflow step: {reason}")
    finally:
        app.dependency_overrides.pop(get_analysis_service, None)
        report.update({"provider": args.provider, "model": model_key, "scratch_folder": str(folder),
                       "real_database_unchanged": file_sha256(REAL_DATABASE) == real_before})
        (folder / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        out(f"  real database unchanged: {report['real_database_unchanged']}")
        out(f"  report: {folder / 'report.json'}")
        out(f"  to remove everything: Remove-Item -Recurse -Force \"{folder}\"")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
