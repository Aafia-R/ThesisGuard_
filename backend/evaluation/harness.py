"""
CP9 evaluation runner core: drives the REAL application path on synthetic
theses and records what happened.

    upload -> process -> POST /analysis -> jobs.run_next_job (heartbeat,
    fencing, AIService.run_task with policy, T1, usage, envelope, context
    guard, grounding, status rules) -> GET /analysis

It never builds requests itself: every model call goes through the
unchanged governed AIService. It runs against whatever database and storage
the process is configured for; the CLI (run.py) is what guarantees those are
a fresh scratch location. Tests run it on the test database.

Safety checks used by the CLI live here as pure functions (check_model,
check_output_dir), so tests can prove each refusal.
"""

import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from backend.ai import context_budget
from backend.ai.credentials import is_loopback_url, resolve_base_url
from backend.evaluation.metrics import all_gold_sentences
from backend.evaluation.oracle import aspect_of

LOCAL_DESTINATIONS = ("fake", "ollama_local")       # the ONLY destinations CP9 can ever use


class EvaluationRefused(RuntimeError):
    pass


# --- Safety checks (pure) ------------------------------------------------------------------------


def check_model(catalog, model_key: str, *, live_local: bool, environ: dict) -> str:
    """Return the model's destination, or refuse. Cloud destinations are impossible here."""
    model = catalog.models.get(model_key)
    if model is None:
        raise EvaluationRefused(f"unknown model {model_key!r}")
    if model.destination not in LOCAL_DESTINATIONS:
        raise EvaluationRefused(f"{model_key} uses destination {model.destination!r}; CP9 allows only "
                                f"{LOCAL_DESTINATIONS} (no cloud provider, ever)")
    if model.destination == "ollama_local":
        if not live_local:
            raise EvaluationRefused("a local Ollama model makes real (local) model calls: pass --live-local "
                                    "only when that has been explicitly authorised")
        provider = catalog.providers[catalog.destinations[model.destination].provider]
        url = resolve_base_url(provider, environ)
        if not is_loopback_url(url):
            raise EvaluationRefused(f"Ollama base URL {url!r} is not a literal loopback address "
                                    "(127.0.0.0/8 or [::1]; names such as 'localhost' are refused)")
    elif live_local:
        raise EvaluationRefused("--live-local is only meaningful for a local Ollama model")
    return model.destination


def check_output_dir(output: Path, project_root: Path) -> Path:
    """The scratch location must be outside the project and new (or empty)."""
    output = output.resolve()
    root = project_root.resolve()
    if output == root or root in output.parents:
        raise EvaluationRefused(f"output {output} is inside the project; use a folder outside it")
    if output.exists() and any(output.iterdir()):
        raise EvaluationRefused(f"output {output} already exists and is not empty")
    return output


# --- Recording what each request carried ----------------------------------------------------------


class RecordingProvider:
    """Wraps the real (or scripted) provider: records size, estimate, reported usage and raw output."""

    def __init__(self, inner):
        self.inner = inner
        self.name = getattr(inner, "name", "provider")
        self.attempts: list[dict] = []
        self.context: dict = {}

    def generate(self, request):
        user_text = request.messages[-1].content if request.messages else ""
        thesis = self.context.get("thesis")
        record = {**self.context, "aspect": aspect_of(request),
                  # which gold sentences of this thesis REACHED the model (context recall)
                  "gold_supplied": sorted(s for s in all_gold_sentences(thesis) if s in user_text) if thesis else [],
                  "prompt_bytes": sum(len(m.content.encode("utf-8")) for m in request.messages),
                  "estimated_tokens": context_budget.estimate_input_tokens(request.messages),
                  "reported_input_tokens": None, "output_text": None, "error": None}
        started = time.monotonic()
        try:
            response = self.inner.generate(request)
        except Exception as error:
            record["error"] = type(error).__name__
            raise
        finally:
            record["seconds"] = time.monotonic() - started
            self.attempts.append(record)
        record["reported_input_tokens"] = response.usage.input_tokens
        record["output_text"] = response.text
        return response


# --- The run ---------------------------------------------------------------------------------------


@contextmanager
def analysis_service_override(app, service):
    from backend.modules.thesis_analysis.service import get_analysis_service
    app.dependency_overrides[get_analysis_service] = lambda: service
    try:
        yield
    finally:
        app.dependency_overrides.pop(get_analysis_service, None)


def _student(client) -> dict:
    email = f"cp9_eval_{uuid.uuid4().hex}@example.com"
    password = "cp9-evaluation-only-password"
    client.post("/api/v1/auth/register", json={"email": email, "password": password})
    token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()
    return {"Authorization": f"Bearer {token['access_token']}"}


def _page_texts(document_id: int) -> dict[int, str]:
    from sqlalchemy import select

    from backend.database.connection import SessionLocal
    from backend.modules.documents.models import DocumentPage
    with SessionLocal() as db:
        return {page.page_number: page.text for page in
                db.scalars(select(DocumentPage).where(DocumentPage.document_id == document_id))}


def _job_state(job_id: int) -> tuple[dict, bool]:
    """Runs of the job by aspect, and whether its final state is consistent."""
    from sqlalchemy import select

    from backend.database.connection import SessionLocal
    from backend.modules.thesis_analysis.models import AnalysisItem, AnalysisJob, AnalysisRun
    with SessionLocal() as db:
        job = db.get(AnalysisJob, job_id)
        runs = list(db.scalars(select(AnalysisRun).where(AnalysisRun.job_id == job_id).order_by(AnalysisRun.id)))
        failed_ids = [run.id for run in runs if run.status != "succeeded"]
        content_on_failed = bool(failed_ids) and db.scalar(
            select(AnalysisItem.id).where(AnalysisItem.run_id.in_(failed_ids)).limit(1)) is not None
        consistent = (job is not None and job.status not in ("queued", "running")
                      and not any(run.status == "running" for run in runs) and not content_on_failed)
        latest = {run.aspect: {"status": run.status, "error_code": run.error_code, "coverage": run.coverage or {},
                               "seconds": (run.finished_at - run.started_at).total_seconds()
                               if run.finished_at else None} for run in runs}
        return latest, consistent


def _items_by_aspect(view: dict) -> dict[str, list[dict]]:
    return {aspect["aspect"]: [
        {"status": item["status"], "statement": item["statement"], "reasoning": item["reasoning"],
         "evidence": [{"page": ev["page_number"], "start": ev["start_offset"], "end": ev["end_offset"],
                       "quote": ev["quote"], "valid": ev["location_valid"]} for ev in item["evidence"]]}
        for item in aspect["items"]] for aspect in view["aspects"]}


def run_evaluation(client, service, recorder: RecordingProvider, *, model_key: str, theses, aspects,
                   repeats: int, run_jobs) -> tuple[list[dict], dict[str, dict[int, str]]]:
    """
    Evaluate one model. `run_jobs()` processes queued jobs (jobs.run_next_job
    in a loop). Returns the records and the processed page texts per thesis.
    """
    headers = _student(client)
    records, texts = [], {}
    with analysis_service_override(client.app, service):
        for thesis in theses:
            upload = client.post("/api/v1/documents/upload", headers=headers,
                                 files={"file": (f"{thesis.name}.pdf", thesis.pdf(), "application/pdf")})
            document_id = upload.json()["id"]
            processed = client.post(f"/api/v1/documents/{document_id}/process", headers=headers)
            if processed.status_code != 200:
                raise EvaluationRefused(f"synthetic thesis {thesis.name} could not be processed")
            texts[thesis.name] = _page_texts(document_id)
            for repeat in range(repeats):
                recorder.context = {"thesis": thesis.name, "repeat": repeat}
                started = len(recorder.attempts)
                job = client.post(f"/api/v1/documents/{document_id}/analysis", headers=headers,
                                  json={"aspects": list(aspects)})
                if job.status_code != 202:
                    raise EvaluationRefused(f"analysis not accepted ({job.status_code}: "
                                            f"{job.json()['error']['code']})")
                run_jobs()
                latest, consistent = _job_state(job.json()["job_id"])
                view = client.get(f"/api/v1/documents/{document_id}/analysis", headers=headers).json()
                items = _items_by_aspect(view)
                attempts = recorder.attempts[started:]
                for aspect in aspects:
                    run = latest.get(aspect, {"status": "missing_run", "error_code": None, "coverage": {},
                                              "seconds": None})
                    outcome = run["status"] if run["status"] == "succeeded" else f"failed:{run['error_code']}"
                    records.append({
                        "model": model_key, "thesis": thesis.name, "aspect": aspect, "repeat": repeat,
                        "outcome": outcome, "error_code": run["error_code"],
                        "items": items.get(aspect, []) if run["status"] == "succeeded" else [],
                        "coverage": run["coverage"], "seconds": run["seconds"], "state_consistent": consistent,
                        "attempts": [a for a in attempts if a["aspect"] == aspect],
                    })
    return records, texts
