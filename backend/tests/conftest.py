"""
Shared pytest setup.

IMPORTANT: the environment variables below must be set BEFORE anything
from `backend` is imported. `backend.config.settings` is created at import
time, and environment variables take priority over values in `.env`.
This points every test at a throwaway SQLite database and storage folder,
so tests never touch the real `thesisguard.db` or `storage/` directory.
"""

import os
import shutil
import tempfile
from pathlib import Path

# Guard: pytest may import this file more than once. Only create the
# temporary directory the first time.
if "THESISGUARD_TEST_DIR" not in os.environ:
    _test_dir = Path(tempfile.mkdtemp(prefix="thesisguard_tests_"))
    os.environ["THESISGUARD_TEST_DIR"] = str(_test_dir)
    os.environ["DATABASE_URL"] = f"sqlite:///{_test_dir.as_posix()}/test.db"
    os.environ["UPLOAD_DIRECTORY"] = str(_test_dir / "storage" / "theses")
    # Tests call maintenance directly with a controlled clock; the app's
    # hourly background loop stays off.
    os.environ["AI_MAINTENANCE_ENABLED"] = "false"
    # Never read the developer's own .env: its settings (AI switched on, a privacy profile,
    # keys) must not change test results. Tests get their own throwaway JWT secret.
    os.environ["THESISGUARD_ENV_FILE"] = ""
    os.environ.setdefault("JWT_SECRET_KEY", "test-only-" + os.urandom(16).hex())
    # The suite was written for the strict literature rule (only Crossref-verified works are usable);
    # the trusted-sources default has its own tests (test_literature_trust.py).
    os.environ["LITERATURE_TRUST_SOURCES"] = "false"
    # The governance suite was written for per-user consent; the consent-off default
    # (REQUIRE_AI_CONSENT=false) has its own tests (test_consent_waived.py).
    os.environ["REQUIRE_AI_CONSENT"] = "true"
    # Every test signs in from the same test client; the sign-in throttle has its own
    # tests (test_upload_hardening.py) with a low limit.
    os.environ["LOGIN_MAX_FAILURES"] = "100000"
    # Search runs as BM25 only in the general suite (no 130 MB model load per test run);
    # the embedding and hybrid code has its own tests that switch it on explicitly
    # (test_retrieval_hybrid.py, test_retrieval_eval.py), and they skip if the model is absent.
    os.environ["RETRIEVAL_EMBEDDINGS_ENABLED"] = "false"

TEST_DIR = Path(os.environ["THESISGUARD_TEST_DIR"])
PROJECT_ROOT = Path(__file__).resolve().parents[2]

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.database.connection import engine, immediate_engine  # noqa: E402
from backend.database.init_db import init_db  # noqa: E402
from backend.main import app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def block_external_network():
    """
    Tripwire: no test may contact an external host (e.g. a real AI API).
    Loopback stays allowed. See backend/tests/network_guard.py for its limits.
    """
    from backend.tests import network_guard

    network_guard.install()
    yield
    network_guard.uninstall()


@pytest.fixture(scope="session", autouse=True)
def test_database():
    """Create the temporary database schema, then delete everything at the end."""
    init_db(engine)

    yield

    # Close open SQLite connections first; Windows cannot delete open files.
    engine.dispose()
    immediate_engine.dispose()
    shutil.rmtree(TEST_DIR, ignore_errors=True)


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client
