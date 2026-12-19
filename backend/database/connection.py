from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from backend.config import settings


IS_SQLITE = settings.database_url.startswith("sqlite")


def _enable_foreign_keys(dbapi_connection) -> None:
    """
    SQLite ignores FOREIGN KEY rules (including ON DELETE CASCADE)
    unless this is switched on for every new connection.
    """
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


# hide_parameters: when a statement fails, SQLAlchemy normally copies its
# parameter VALUES into the exception message ("[parameters: (...)]"). Those
# values can be thesis text, which would then reach the logs. With this
# option the message keeps the SQL and the driver's error, but no values.
# Every engine must be created with it (backend/shared/safe_logging.py).
ENGINE_OPTIONS = {"hide_parameters": True}


def make_engine(url: str) -> Engine:
    """The normal engine: used by API requests and most services."""
    is_sqlite = url.startswith("sqlite")
    new_engine = create_engine(url, connect_args={"check_same_thread": False} if is_sqlite else {},
                               **ENGINE_OPTIONS)
    if is_sqlite:
        @event.listens_for(new_engine, "connect")
        def _on_connect(dbapi_connection, connection_record):
            _enable_foreign_keys(dbapi_connection)
    return new_engine


def make_immediate_engine(url: str) -> Engine:
    """
    An engine whose transactions start with BEGIN IMMEDIATE (SQLite).

    Python's sqlite3 driver normally starts a transaction lazily ("BEGIN"
    DEFERRED) and only asks for SQLite's single write lock at the first
    write. Two transactions that both READ first and then try to WRITE can
    then collide. BEGIN IMMEDIATE takes the write lock at the START, so a
    transaction that reads (e.g. "is there a valid consent?") and then writes
    (e.g. "reserve usage and record the call") cannot have another writer
    (e.g. a revocation) slip in between. Waiting writers queue for up to the
    driver's timeout (5 seconds by default).

    Used for the AI authorisation transaction (T1), call completion,
    consent changes and maintenance. This is SQLAlchemy's documented recipe
    for controlling SQLite transactions explicitly. Other databases get a
    normal engine.
    """
    if not url.startswith("sqlite"):
        return create_engine(url, **ENGINE_OPTIONS)
    new_engine = create_engine(url, connect_args={"check_same_thread": False}, **ENGINE_OPTIONS)

    @event.listens_for(new_engine, "connect")
    def _on_connect(dbapi_connection, connection_record):
        # Stop the driver from issuing its own BEGIN; we issue it below.
        dbapi_connection.isolation_level = None
        _enable_foreign_keys(dbapi_connection)

    @event.listens_for(new_engine, "begin")
    def _on_begin(connection):
        connection.exec_driver_sql("BEGIN IMMEDIATE")

    return new_engine


# Create the database engines
engine = make_engine(settings.database_url)
immediate_engine = make_immediate_engine(settings.database_url)


# Create a factory for database sessions
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# Sessions for short write transactions that must hold the write lock from
# their first statement (see make_immediate_engine).
ImmediateSessionLocal = sessionmaker(
    autoflush=False,
    expire_on_commit=False,
    bind=immediate_engine
)


# Dependency for FastAPI routes
def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
