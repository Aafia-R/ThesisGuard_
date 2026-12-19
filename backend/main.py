
import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI

from backend.ai.setup import check_ai_startup, recovery_threshold_minutes
from backend.config import settings
import backend.models
from backend.shared.access_log import install_access_log_filter
from backend.shared.exception_handlers import register_exception_handlers
from backend.shared.http_hardening import BodySizeLimitMiddleware, SecurityHeadersMiddleware
from backend.shared.safe_logging import describe_exception
from backend.api.routes.auth import router as auth_router
from backend.api.routes.users import router as users_router
from backend.database.connection import SessionLocal, engine
from backend.database.init_db import init_db
from backend.modules.documents.processing_service import (
    recover_interrupted_processing
)
from backend.modules.documents.routes import router as documents_router
from backend.modules.ai_governance.maintenance import maintenance_loop
from backend.modules.ai_governance.routes import router as ai_router
from backend.modules.retrieval.routes import router as retrieval_router
from backend.modules.literature.routes import router as literature_router
from backend.modules.viva_questions.routes import router as questions_router
from backend.modules.viva.routes import router as viva_router
from backend.modules.viva.voice_routes import router as voice_router
from backend.modules.thesis_analysis.routes import router as analysis_router
from backend.modules.ai_governance.service import get_ai_catalog
from backend.modules.ai_governance.usage import recover_abandoned_calls
from backend.modules.documents.storage import sweep_orphaned_files


# Server-side logging for ThesisGuard's own modules (all named "backend.*").
# Log lines show time, level and source module; messages never include
# passwords, tokens, request bodies or thesis content.
_app_logger = logging.getLogger("backend")
if not _app_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    )
    _app_logger.addHandler(_handler)
    _app_logger.setLevel(logging.INFO)

# uvicorn's access log would otherwise record full URLs, including query
# strings (backend/shared/access_log.py). Installed at import, so it works
# however uvicorn is launched.
install_access_log_filter()

class StartupFailed(RuntimeError):
    """
    Raised INSTEAD of the original startup/shutdown error. Starlette hands
    the traceback of whatever escapes the lifespan to uvicorn, which prints
    it in full (every chained message). This error carries only the original
    type name and no chained exceptions; the original is logged first with
    the privacy-safe description (backend/shared/safe_logging.py).
    """


async def _start(app: FastAPI) -> dict:
    # Create any missing tables, triggers and seed rows (no migrations).
    init_db(engine)

    # AI configuration: nothing is checked while AI is disabled (the default).
    # When enabled, misconfiguration stops startup, and any relaxed data
    # policy profile is announced loudly.
    for warning in check_ai_startup(settings):
        _app_logger.warning(warning)

    # Voice (when on): load the speech models in the background, so the first
    # question and the first answer aren't slowed down by model loading.
    if settings.voice_enabled:
        from backend.voice.service import get_voice_service

        get_voice_service().warm_up()

    # Application startup: mark processing runs that were interrupted (lease
    # older than PROCESSING_STALE_AFTER_MINUTES) as failed. Fresh leases are
    # left alone; they may belong to a run in another process.
    # Then remove orphaned uploads / processing folders (unreferenced and
    # unchanged for ORPHAN_FILE_GRACE_MINUTES), e.g. after a crash.
    db = SessionLocal()
    try:
        recover_interrupted_processing(db)
        sweep_orphaned_files(db)
    finally:
        db.close()

    # AI call records left 'authorized' by a crash are completed as
    # abandoned (assumed sent, charged in full). Runs at startup, using the
    # setting raised to the catalog-wide floor; skipped (never guessed) if
    # the catalog cannot be read.
    try:
        threshold = recovery_threshold_minutes(settings, get_ai_catalog())
    except Exception as error:
        _app_logger.error("Abandoned AI call recovery skipped: catalog unavailable (%s).",
                          type(error).__name__)
    else:
        recover_abandoned_calls(stale_after_minutes=threshold)

    # Retention clean-up: checked now and then every
    # AI_MAINTENANCE_CHECK_SECONDS; does work at most once per 24 hours.
    maintenance = None
    if settings.ai_maintenance_enabled:
        maintenance = asyncio.create_task(
            maintenance_loop(settings=settings, catalog_loader=get_ai_catalog)
        )

    # Thesis analysis worker: only when AI is enabled (it needs a configured
    # model). A daemon thread with a stop signal, so shutdown never waits for
    # a whole analysis job (backend/modules/thesis_analysis/jobs.py).
    # It also runs literature jobs (CP10a), which need no AI: with AI off but
    # literature search on, it claims ONLY literature jobs and builds no AI service.
    analysis_worker = None
    if settings.ai_enabled or settings.literature_search_enabled:
        from backend.modules.thesis_analysis.jobs import AnalysisWorker, WorkerControl
        from backend.modules.thesis_analysis.service import get_analysis_service
        kinds = (("analysis", "questions", "evaluation") if settings.ai_enabled else ()) + \
            (("literature",) if settings.literature_search_enabled else ())
        analysis_worker = AnalysisWorker(get_analysis_service if settings.ai_enabled else None,
                                         settings.ai_analysis_poll_seconds, control=WorkerControl(kinds))
        analysis_worker.start()
    return {"maintenance": maintenance, "analysis_worker": analysis_worker}


async def _stop(resources: dict) -> None:
    # The analysis worker first: it stops starting aspects and model calls,
    # and releases its job; if a model call is still in flight after a short
    # grace period, the job is released for it and shutdown continues.
    worker = resources["analysis_worker"]
    if worker is not None:
        from backend.modules.thesis_analysis.jobs import SHUTDOWN_GRACE_SECONDS
        if not await asyncio.to_thread(worker.stop, SHUTDOWN_GRACE_SECONDS):
            _app_logger.warning("Analysis worker was still in a model call at shutdown; "
                                "its job was released and resumes on the next start.")
    maintenance = resources["maintenance"]
    if maintenance is not None:
        maintenance.cancel()
        with suppress(asyncio.CancelledError):
            await maintenance


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        resources = await _start(app)
    except Exception as error:
        _app_logger.error("ThesisGuard could not start. %s", describe_exception(error))
        raise StartupFailed(f"ThesisGuard could not start ({type(error).__name__}); "
                            "see the error logged above.") from None

    yield

    try:
        await _stop(resources)
    except Exception as error:
        _app_logger.error("ThesisGuard shutdown failed. %s", describe_exception(error))
        raise StartupFailed(f"ThesisGuard shutdown failed ({type(error).__name__}); "
                            "see the error logged above.") from None


# FastAPI's built-in OpenTelemetry instrumentation (FastAPI >= 0.165) is on by
# default and records exception messages, stack traces and request URLs
# (including query strings). Nothing is exported without an OpenTelemetry SDK
# today, but installing one, or setting FASTAPI_OTEL_AUTO_CONFIGURE / OTEL_*
# variables, would start exporting them. ThesisGuard switches every part off
# explicitly; enabling telemetry requires changing this code.
TELEMETRY_DISABLED = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
    "auto_configure": False,
}


app = FastAPI(
    title=settings.app_name,
    description="An AI-powered thesis defense preparation system.",
    version="1.0.0",
    lifespan=lifespan,
    telemetry=TELEMETRY_DISABLED,
)

# Every error, of any kind, is returned in the same {"error": {...}} format.
register_exception_handlers(app)
# Added last = outermost: oversized bodies are refused before anything reads them,
# and every response (errors included) carries the security headers.
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(BodySizeLimitMiddleware)
app.include_router(auth_router, prefix="/api/v1")
app.include_router(users_router, prefix="/api/v1")
app.include_router(documents_router, prefix="/api/v1")
app.include_router(ai_router, prefix="/api/v1")
app.include_router(retrieval_router, prefix="/api/v1")
app.include_router(analysis_router, prefix="/api/v1")
app.include_router(literature_router, prefix="/api/v1")
app.include_router(questions_router, prefix="/api/v1")
app.include_router(viva_router, prefix="/api/v1")
app.include_router(voice_router, prefix="/api/v1")

@app.get("/")
def root():
    return {
        "message": "Welcome to ThesisGuard!",
        "status": "running"
    }


@app.get("/api/v1/health")
def health_check():
    return {
        "status": "healthy",
        "application": settings.app_name,
        # Keyless demo: AI answers come from backend/ai/providers/demo.py (see README).
        "demo_mode": bool(settings.ai_enabled and (settings.ai_default_model or "").startswith("demo/")),
    }
