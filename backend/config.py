
import os
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ThesisGuard API"
    app_version: str = "1.0.0"
    api_v1_prefix: str = "/api/v1"
    database_url: str = "sqlite:///./thesisguard.db"
    # Safe default: debug features (if ever enabled) can expose internals.
    debug: bool = False

    # JWT authentication settings. At least 32 characters: a short secret can be
    # brute-forced offline from any token, which would let anyone forge logins.
    jwt_secret_key: str = Field(min_length=32)
    jwt_algorithm: str = "HS256"
    # 7 days: ThesisGuard is self-hosted, and a short expiry could sign the student out
    # in the middle of a defence session (each answer may take up to 5 minutes).
    access_token_expire_minutes: int = 10080
    upload_directory: str = "storage/theses"
    max_upload_size_mb: int = 20

    # --- Limits for untrusted PDFs (security hardening, 2026-12-04) ------------
    # Any uploaded PDF is treated as hostile input. These caps keep one file from
    # exhausting memory, disk or CPU. A PDF beyond them is refused with a clear message.
    max_pdf_pages: int = Field(default=500, ge=1, le=5000)
    # A rendered page image is scaled down so it never exceeds this many pixels
    # (25 million ~ 5000 x 5000). Stops "huge page size" PDFs from using gigabytes of RAM.
    pdf_max_render_pixels: int = Field(default=25_000_000, ge=1_000_000)
    # Embedded images larger than this (width x height) are skipped, not decoded.
    pdf_max_image_pixels: int = Field(default=40_000_000, ge=1_000_000)
    # At most this many distinct embedded images are extracted per document.
    pdf_max_images: int = Field(default=2000, ge=0)
    # Page extraction for one document must finish within this many seconds.
    pdf_processing_max_seconds: int = Field(default=900, ge=10)
    # Failed sign-ins allowed per email (and per client address) within the window
    # before further attempts are refused for a while (429).
    login_max_failures: int = Field(default=10, ge=1)
    login_failure_window_seconds: int = Field(default=900, ge=1)

    # Optional full path to tesseract.exe. When empty, the app looks for
    # "tesseract" on the system PATH instead.
    tesseract_cmd: str | None = None

    # A document stuck in "processing" for longer than this is treated as
    # an interrupted run (e.g. the server crashed) and may be reprocessed.
    # It must comfortably exceed the longest real processing time.
    processing_stale_after_minutes: int = 60

    # Unreferenced uploads / processing folders are only removed at startup
    # if nothing inside them changed for at least this long. This protects
    # uploads and processing runs that are still in progress.
    orphan_file_grace_minutes: int = 60

    # --- Hybrid thesis search: BM25 + local embeddings ----------------------
    # On by default. The embedding model (BAAI/bge-small-en-v1.5) runs on this
    # computer; the thesis never leaves it. The public model files (~130 MB) are
    # downloaded once into the folder below on first use, then it works offline.
    # If the model cannot be loaded, search silently falls back to BM25 only.
    retrieval_embeddings_enabled: bool = True
    retrieval_embeddings_model_dir: str = "storage/models/bge-small-en-v1.5"

    # --- AI (see config/ai.toml and README "AI architecture") ---------------
    # Off by default: without this, no AI provider is ever constructed and
    # nothing about AI is validated, so the app runs without any AI setup.
    ai_enabled: bool = False
    # Catalog model key (e.g. "fake/structured") used by every task unless the
    # task has its own entry in AI_TASK_MODELS (JSON: {"task_name": "model key"}).
    ai_default_model: str | None = None
    ai_task_models: dict[str, str] = {}
    # "default" (privacy-first) unless explicitly set; "fyp_demo" is an
    # explicit, warned relaxation of allow-lists only.
    data_policy_profile: str = "default"
    # Real destinations whose recorded privacy facts are older than this are
    # not trusted: their terms must be re-read and terms_checked updated.
    ai_terms_max_age_days: int = 90
    # Optional secret for pseudonymous user references in AI transmission
    # logs. Without it, no user reference is logged at all.
    log_pseudonym_key: str | None = None

    # --- AI consent and usage limits (Checkpoint 6b) ---------------------------
    # Off by default (decision 2026-12-04): ThesisGuard is a self-hosted tool, so the
    # person running it chooses the AI provider in .env and no per-user consent step
    # is shown. Data-policy profiles still decide WHAT may be sent WHERE. True restores
    # the CP6b rule: personal/confidential data needs a stored, revocable consent record.
    require_ai_consent: bool = False
    # A consent expires this many days after it was granted (exact UTC time).
    # The expiry is fixed on the record when granted, so changing this setting
    # never extends or shortens existing consents.
    ai_consent_max_age_days: int = Field(default=365, gt=0)
    # Daily ceilings, counted per UTC day and kept in the database (they
    # survive restarts). There is no "unlimited" value on purpose.
    ai_user_daily_request_limit: int = Field(default=200, gt=0)
    ai_user_daily_token_limit: int = Field(default=500_000, gt=0)
    ai_global_daily_request_limit: int = Field(default=1_000, gt=0)
    ai_global_daily_token_limit: int = Field(default=2_000_000, gt=0)
    # An authorised provider call with no recorded result after this long is
    # treated as abandoned (e.g. the server crashed mid-call). It must cover
    # the longest possible attempt of every configured model and task; this
    # is checked at startup (when AI is enabled) and before every task run.
    # See backend/ai/timeouts.py: e.g. a 900 s local model needs >= 33.
    ai_call_stale_after_minutes: int = Field(default=60, gt=0)
    # Retention clean-up: checked every AI_MAINTENANCE_CHECK_SECONDS while the
    # server runs, performed at most once per 24 hours, each run limited to
    # AI_MAINTENANCE_MAX_SECONDS (the rest continues on the next check).
    ai_maintenance_enabled: bool = True
    ai_maintenance_check_seconds: int = Field(default=3600, gt=0)
    ai_maintenance_max_seconds: int = Field(default=300, gt=0)
    # Thesis analysis worker (runs only when AI is enabled): how often it
    # checks for queued analysis jobs.
    ai_analysis_poll_seconds: int = Field(default=2, gt=0)
    # Ownership lease of a running analysis job. A heartbeat renews it every
    # quarter of this while an aspect runs; after a crash the job can be
    # reclaimed once it expires. At least 30 s (SQLite lock waits are 5 s).
    ai_analysis_lease_seconds: int = Field(default=180, ge=30)

    # --- External academic literature (CP10a) --------------------------------
    # Off by default. When on, a student may approve exact search terms that
    # are then sent to OpenAlex and Crossref (nothing else is sent).
    literature_search_enabled: bool = False
    # Optional ADMIN contact for Crossref's polite pool ("mailto"). Never a
    # student's address. OpenAlex documents no polite pool, so it is not sent there.
    # Read from CROSSREF_MAILTO, or (the original name) LITERATURE_CONTACT_EMAIL;
    # CROSSREF_MAILTO wins when both are set.
    # The optional OpenAlex API key (OPENALEX_API_KEY) is deliberately NOT a setting:
    # like the AI provider keys it is read from the environment / .env only where the
    # literature client is built (backend/modules/literature/http.py).
    literature_contact_email: str | None = Field(
        default=None, max_length=254, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
        validation_alias=AliasChoices("CROSSREF_MAILTO", "LITERATURE_CONTACT_EMAIL"))
    # Product decision (2026-11-29): works returned by OpenAlex or Crossref come from
    # established scholarly indexes and are USABLE as literature without the extra Crossref
    # metadata check (no DOI lookups or retraction-notice requests are made). Retracted works
    # (OpenAlex's flag, a "Retracted" title, a Crossref retraction record) are never usable.
    # False restores the strict rule: only Crossref-verified works are usable.
    literature_trust_sources: bool = True
    # Hard cap on HTTP requests one literature search may make.
    literature_max_requests_per_search: int = Field(default=80, ge=1, le=500)
    # CP10b reselection safeguards (the owner's POST /questions/reselect runs inside the request)
    questions_reselect_node_budget: int = Field(default=20_000, ge=1, le=200_000)
    questions_reselect_cooldown_seconds: int = Field(default=60, ge=0, le=3600)

    # --- Voice (CP13): local, turn-based, English ---------------------------
    # Off by default. Voice is a thin input/output layer around the viva: it
    # speaks the EXACT stored question of a turn and transcribes the
    # student's recorded answer for them to review. Only LOCAL engines exist
    # (nothing leaves the machine); "fake" engines are for tests and demos.
    voice_enabled: bool = False
    voice_stt_provider: Literal["faster_whisper", "fake", "none"] = "faster_whisper"
    voice_tts_provider: Literal["kokoro", "fake", "none"] = "kokoro"
    # A local CTranslate2 Whisper model DIRECTORY (e.g. base.en or small.en).
    # Never downloaded automatically; see README "Voice setup".
    voice_stt_model_path: str | None = None
    voice_stt_compute_type: Literal["int8", "int8_float32", "float32"] = "int8"
    voice_stt_cpu_threads: int = Field(default=0, ge=0, le=64)      # 0 = library default
    # Local Kokoro-82M ONNX model and voices files. Never downloaded automatically.
    voice_tts_model_path: str | None = None
    voice_tts_voices_path: str | None = None
    # One voice per examiner (Kokoro voice ids).
    # Chosen by listening tests (2026-12-04): each voice matches its professor
    # (Prof. Eleanor Hart, Prof. Daniel Okafor, Prof. Mei Lin Chen).
    voice_tts_voice_research_methodologist: str = Field(default="af_sarah", pattern=r"^[a-z]{2}_[a-z]+$")
    voice_tts_voice_research_critic: str = Field(default="am_puck", pattern=r"^[a-z]{2}_[a-z]+$")
    voice_tts_voice_technical_examiner: str = Field(default="af_aoede", pattern=r"^[a-z]{2}_[a-z]+$")
    # Speaking speed (1.0 = Kokoro's normal pace); slightly slower is clearer for questions.
    voice_tts_speed: float = Field(default=0.95, ge=0.5, le=1.5)
    # Each answer in a defence session has this long (the browser shows a countdown and
    # submits what was said or typed at zero). Applies to typed answers too.
    answer_time_limit_seconds: int = Field(default=300, ge=30, le=1800)
    # Recording limits (the browser stops at the same duration). A little above the
    # answer time limit, so a full-length answer is always accepted.
    voice_max_seconds: int = Field(default=330, ge=10, le=1800)
    voice_max_upload_mb: int = Field(default=10, ge=1, le=50)

    model_config = SettingsConfigDict(
        # THESISGUARD_ENV_FILE="" makes the process ignore .env (the test suite does this, so a
        # developer's own .env, e.g. with AI switched on, can never change test results).
        env_file=os.environ.get("THESISGUARD_ENV_FILE", ".env") or None,
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
