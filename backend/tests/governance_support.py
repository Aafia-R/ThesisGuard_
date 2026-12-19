"""
Helpers for the Checkpoint 6b tests.

Every test that needs the AI governance tables gets its OWN fresh SQLite
file: a template schema is created once with init_db (into a
pytest temporary directory), then copied per test. Nothing here can reach
the real thesisguard.db: paths always come from pytest's tmp_path.

The governed service talks to a provider configuration (Groq) through
httpx.MockTransport with placeholder credentials, so no request can leave
the machine (and the session-wide network guard is active as well).
"""

import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from sqlalchemy.orm import sessionmaker

from backend.ai.registry import ProviderRegistry
from backend.ai.selfcheck import mock_completion
from backend.ai.service import AIConfig, AIService
from backend.ai.setup import verified_local_destinations
from backend.ai.tasks import TaskRegistry
from backend.config import settings
from backend.database.connection import make_engine, make_immediate_engine
from backend.database.init_db import init_db
from backend.modules.ai_governance.consents import DatabaseConsentChecker, grant_consent
from backend.modules.ai_governance.usage import DailyLimits, DatabaseUsageGate
from backend.policy.engine import PolicyEngine
from backend.shared.ai_catalog import load_catalog
from backend.tests.ai_support import TODAY, make_task, output_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
GROQ_MODEL = "groq-free/gpt-oss-120b"
GROQ_DESTINATION = "groq_free"
DEFAULT_LIMITS = DailyLimits(user_requests=200, user_tokens=500_000,
                             global_requests=1_000, global_tokens=2_000_000)
SENTINEL = "SENTINEL-THESIS-CONTENT-7f3a"


def migrate(db_file: Path) -> None:
    """Create the full schema (tables, triggers, seed rows) in a temporary SQLite file."""
    engine = make_engine(f"sqlite:///{db_file.as_posix()}")
    try:
        init_db(engine)
    finally:
        engine.dispose()


@dataclass
class FreshDB:
    path: Path

    def __post_init__(self):
        url = f"sqlite:///{self.path.as_posix()}"
        self.engine = make_engine(url)
        self.immediate_engine = make_immediate_engine(url)
        self.Session = sessionmaker(bind=self.engine, autoflush=False, expire_on_commit=False)
        self.Immediate = sessionmaker(bind=self.immediate_engine, autoflush=False, expire_on_commit=False)

    def raw(self, timeout: float = 5.0) -> sqlite3.Connection:
        """A plain sqlite3 connection with foreign keys enforced (autocommit)."""
        connection = sqlite3.connect(self.path, timeout=timeout, isolation_level=None)
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def scalar(self, sql: str, *params):
        with self.raw() as connection:
            return connection.execute(sql, params).fetchone()[0]

    def rows(self, sql: str, *params):
        connection = self.raw()
        try:
            return connection.execute(sql, params).fetchall()
        finally:
            connection.close()

    def dispose(self):
        self.engine.dispose()
        self.immediate_engine.dispose()


@pytest.fixture(scope="session")
def governance_template(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("governance") / "template.db"
    migrate(path)
    return path


@pytest.fixture
def fresh_db(governance_template, tmp_path):
    path = tmp_path / "governance.db"
    shutil.copyfile(governance_template, path)
    db = FreshDB(path)
    yield db
    db.dispose()


def add_user(db: FreshDB, user_id: int) -> None:
    connection = db.raw()
    try:
        connection.execute(
            "INSERT INTO users (id, email, password_hash, created_at) VALUES (?, ?, 'x', '2026-01-01 00:00:00')",
            (user_id, f"user{user_id}@example.com"),
        )
    finally:
        connection.close()


def policy_for(db: FreshDB, catalog=None, profile: str = "fyp_demo") -> PolicyEngine:
    catalog = catalog or load_catalog()
    return PolicyEngine(catalog=catalog, profile=profile,
                        consent=DatabaseConsentChecker(catalog, session_factory=db.Session), today=TODAY,
                        verified_local_destinations=verified_local_destinations(catalog, {}))


def give_consent(db: FreshDB, user_id: int = 7, *, catalog=None, destination: str = GROQ_DESTINATION,
                 purpose: str = "viva_preparation", data_class: str = "confidential", now=NOW,
                 max_age_days: int = 365):
    catalog = catalog or load_catalog()
    consent, _ = grant_consent(
        catalog=catalog, policy=policy_for(db, catalog), user_id=user_id, destination_key=destination,
        purpose=purpose, data_class=data_class,
        acknowledged_terms_checked=catalog.destinations[destination].terms_checked,
        acknowledged_text_version=1, max_age_days=max_age_days, now=now, session_factory=db.Immediate,
    )
    return consent


def ok_response(content: str | None = None, **kwargs) -> httpx.Response:
    return mock_completion("groq", "openai/gpt-oss-120b", content or output_json(), **kwargs)


def governed_service(db: FreshDB, responses: list, *, catalog=None, limits: DailyLimits = DEFAULT_LIMITS,
                     clock=lambda: NOW, hooks=None, sleep=None, task=None, profile: str = "fyp_demo"):
    """A complete AIService with the REAL DatabaseUsageGate on a fresh database."""
    catalog = catalog or load_catalog()
    seen: list[httpx.Request] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    registry = ProviderRegistry(catalog, environ={}, transport=httpx.MockTransport(handler),
                                placeholder_credentials=True, require_injected_transport=True)
    tasks = TaskRegistry()
    tasks.register(task or make_task(max_output_tokens=800))
    policy = policy_for(db, catalog, profile)
    gate = DatabaseUsageGate(policy=policy, catalog=catalog, limits=limits, session_factory=db.Immediate,
                             clock=clock, hooks=hooks)
    service = AIService(
        config=AIConfig(enabled=True, default_model=GROQ_MODEL), catalog=catalog, policy=policy,
        usage=gate, providers=registry, tasks=tasks, sleep=sleep or (lambda seconds: None),
    )
    return service, seen, gate
