"""
CP9 evaluation runner (command line). SYNTHETIC THESES ONLY.

    python -m backend.evaluation.run --model fake/structured [--fake-mode gold]
    python -m backend.evaluation.run --model ollama/llama3.2:3b --live-local     # Phase 2, when authorised

What it guarantees before anything else is imported or run:
  * the model's destination is 'fake' or 'ollama_local' (no cloud, ever);
  * a local Ollama model needs --live-local AND a LITERAL loopback base URL
    (OLLAMA_BASE_URL, default http://127.0.0.1:11434/v1); the adapter then
    ignores proxy settings and refuses redirects;
  * the output folder is outside the project and new (or empty); the
    database, uploads and results all live in it (a fresh SQLite database,
    migrated here); the real thesisguard.db and storage/ are never named;
  * the project's .env is not read (the process runs from the output folder;
    AI_ENABLED stays false for the app, the evaluation builds its own
    governed AIService in-process and changes no setting or consent);
  * only the built-in synthetic fixtures can be evaluated: there is no
    option to load a document from a file.

Outputs (in the output folder): results.json, metrics.json, report.md,
grading_sheet.csv, grading_key.json (keep closed while grading), manifest.json.
"""

import argparse
import json
import os
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
# Importing either fixes the database location (settings and engines are
# created at import), so neither may be loaded before isolate() runs.
DATABASE_BINDING_MODULES = ("backend.config", "backend.database.connection")


def parse(argv=None):
    from backend.evaluation.oracle import MODES
    from backend.evaluation.plan import RUN_MATRIX
    parser = argparse.ArgumentParser(prog="python -m backend.evaluation.run", description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="catalog model key (fake/... or ollama/...)")
    parser.add_argument("--live-local", action="store_true",
                        help="allow real calls to LOCAL Ollama (only when explicitly authorised)")
    parser.add_argument("--fake-mode", default="gold", choices=MODES, help="scripted behaviour for fake models")
    parser.add_argument("--theses", nargs="+", default=list(RUN_MATRIX["theses"]))
    parser.add_argument("--aspects", nargs="+", default=list(RUN_MATRIX["aspects"]))
    parser.add_argument("--repeats", type=int, default=RUN_MATRIX["repeats"])
    parser.add_argument("--output", type=Path,
                        default=Path.home() / "thesisguard_eval_runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    return parser.parse_args(argv)


def preflight(args, environ) -> tuple[Path, str]:
    """Every refusal happens here, before any database, file or request exists."""
    from backend.evaluation.fixtures import BY_NAME
    from backend.evaluation.harness import EvaluationRefused, check_model, check_output_dir
    from backend.modules.thesis_analysis.aspects import ASPECTS
    from backend.shared.ai_catalog import load_catalog

    unknown = [name for name in args.theses if name not in BY_NAME]
    if unknown:
        raise EvaluationRefused(f"unknown synthetic theses {unknown}; available: {sorted(BY_NAME)}")
    bad = [name for name in args.aspects if name not in ASPECTS]
    if bad:
        raise EvaluationRefused(f"unknown aspects {bad}")
    if not 1 <= args.repeats <= 5:
        raise EvaluationRefused("--repeats must be between 1 and 5")
    destination = check_model(load_catalog(), args.model, live_local=args.live_local, environ=environ)
    return check_output_dir(args.output, PROJECT_ROOT), destination


def isolate(output: Path) -> None:
    """Point the process at the scratch folder BEFORE the application is imported."""
    output.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "DATABASE_URL": f"sqlite:///{(output / 'evaluation.db').as_posix()}",
        "UPLOAD_DIRECTORY": str(output / "storage" / "theses"),
        "JWT_SECRET_KEY": secrets.token_hex(32),
        "AI_ENABLED": "false",                 # the APP's setting; the evaluation service is built separately
        "AI_MAINTENANCE_ENABLED": "false",
        "TESSERACT_CMD": "",
    })
    for name in PROXY_VARIABLES:
        os.environ.pop(name, None)
    os.chdir(output)                           # so the project's .env is never read


def migrate() -> None:
    from backend.database.init_db import init_db
    init_db()


def _commit() -> str:
    head = PROJECT_ROOT / ".git" / "HEAD"
    try:
        ref = head.read_text(encoding="utf-8").strip()
        if ref.startswith("ref: "):
            return (PROJECT_ROOT / ".git" / ref[5:]).read_text(encoding="utf-8").strip()
        return ref
    except OSError:
        return "unknown"


def evaluate(args, destination: str, output: Path, environ: dict) -> dict:
    from fastapi.testclient import TestClient

    from backend.ai.registry import ProviderRegistry
    from backend.ai.setup import build_ai_service
    from backend.config import settings
    from backend.evaluation import grading, metrics, plan, report
    from backend.evaluation.fixtures import BY_NAME
    from backend.evaluation.gold import GOLD_VERSION
    from backend.evaluation.harness import RecordingProvider, run_evaluation
    from backend.evaluation.oracle import OracleProvider
    from backend.main import app
    from backend.modules.thesis_analysis import jobs
    from backend.shared.ai_catalog import load_catalog

    catalog = load_catalog()
    if destination == "fake":
        recorder = RecordingProvider(OracleProvider(args.fake_mode))
        registry = ProviderRegistry(catalog, overrides={"fake": lambda: recorder})
    else:
        real = ProviderRegistry(catalog, environ=environ).get("ollama")
        recorder = RecordingProvider(real)
        registry = ProviderRegistry(catalog, overrides={"ollama": lambda: recorder})
    evaluation_settings = settings.model_copy(update={"ai_enabled": True, "ai_default_model": args.model,
                                                      "ai_task_models": {}})
    service = build_ai_service(evaluation_settings, catalog=catalog, providers=registry, environ=environ)

    def run_jobs():
        while jobs.run_next_job(service):
            pass

    theses = [BY_NAME[name] for name in args.theses]
    with TestClient(app) as client:
        records, texts = run_evaluation(client, service, recorder, model_key=args.model, theses=theses,
                                        aspects=args.aspects, repeats=args.repeats, run_jobs=run_jobs)
    spans = {name: metrics.gold_spans(texts[name], metrics.all_gold_sentences(name)) for name in texts}
    computed = metrics.compute(records, spans, usage_is_real=destination != "fake")
    rows = grading.sample(records, **{k: v for k, v in plan.SAMPLING.items() if k != "blinded"})
    model = catalog.models[args.model]
    manifest = {
        "synthetic_only": True, "model": args.model, "provider_model": model.provider_model,
        "destination": destination, "context_window_tokens": model.context_window_tokens,
        "fake_mode": args.fake_mode if destination == "fake" else None,
        "theses": args.theses, "aspects": args.aspects, "repeats": args.repeats,
        "plan_version": plan.PLAN_VERSION, "plan_sha256": plan.plan_sha256(), "gold_version": GOLD_VERSION,
        "commit": _commit(), "finished_at": datetime.now(timezone.utc).isoformat(),
        "model_calls": len(recorder.attempts),
    }
    (output / "results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(computed, indent=2), encoding="utf-8")
    (output / "grading_sheet.csv").write_text(grading.grading_sheet(rows, texts), encoding="utf-8")
    (output / "grading_key.json").write_text(grading.grading_key(rows), encoding="utf-8")
    (output / "grading_rubric.txt").write_text(grading.RUBRIC, encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "report.md").write_text(report.markdown(manifest, computed), encoding="utf-8")
    return {"manifest": manifest, "metrics": computed}


def main(argv=None) -> int:
    from backend.evaluation.harness import EvaluationRefused
    args = parse(argv)
    environ = {name: os.environ[name] for name in ("OLLAMA_BASE_URL",) if os.environ.get(name)}
    try:
        output, destination = preflight(args, environ)
        bound = [name for name in DATABASE_BINDING_MODULES if name in sys.modules]
        if bound:   # the database location is fixed when these are imported: they must not exist yet
            raise EvaluationRefused(f"{bound} already imported; the scratch database could not be guaranteed")
    except EvaluationRefused as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return 2
    isolate(output)
    migrate()
    result = evaluate(args, destination, output, environ)
    print(f"CP9 evaluation finished: {result['manifest']['model_calls']} model calls; results in {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
