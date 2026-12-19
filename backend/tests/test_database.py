
from sqlalchemy import inspect

from backend.database.connection import engine


def test_database_connection():
    with engine.connect() as connection:
        result = connection.exec_driver_sql("SELECT 1")
        assert result.scalar() == 1


def test_users_table_exists():
    inspector = inspect(engine)

    assert "users" in inspector.get_table_names()


def test_tests_use_isolated_database_and_storage():
    """Safety guard: tests must never touch the real database or storage."""
    import os
    from pathlib import Path

    from backend.config import settings

    test_dir = Path(os.environ["THESISGUARD_TEST_DIR"]).resolve()

    assert "thesisguard.db" not in settings.database_url
    assert test_dir.as_posix() in settings.database_url
    assert test_dir in Path(settings.upload_directory).resolve().parents
