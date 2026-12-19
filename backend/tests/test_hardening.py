"""
Final pre-thesis hardening: access-log privacy, telemetry switched off,
cancellation and startup failures without data in tracebacks, and the
exception middleware under a REAL uvicorn server.
"""

import asyncio
import logging
import os
import socket
import subprocess
import sys
import time
import traceback
import typing
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import backend.main as main
from backend.shared.access_log import QUERY_MARKER, StripQueryString, install_access_log_filter
from backend.shared.exception_handlers import SafeErrorMiddleware
from backend.tests.uvicorn_probe_app import SECOND, SECRET

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# --- Access logs --------------------------------------------------------------------------------


@pytest.fixture
def access_log_lines():
    """Format uvicorn access records exactly as uvicorn does (AccessFormatter)."""
    from uvicorn.logging import AccessFormatter

    lines = []

    class Collect(logging.Handler):
        def emit(self, record):
            lines.append(self.format(record))

    handler = Collect()
    handler.setFormatter(AccessFormatter('%(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False))
    logger = logging.getLogger("uvicorn.access")
    old_level, old_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    yield logger, lines
    logger.removeHandler(handler)
    logger.setLevel(old_level)
    logger.propagate = old_propagate


def log_request(logger, path, status=200):
    logger.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:50000", "POST", path, "1.1", status)


def test_the_app_installs_the_access_log_filter_once():
    filters = [f for f in logging.getLogger("uvicorn.access").filters if isinstance(f, StripQueryString)]
    assert len(filters) == 1                         # installed by importing backend.main
    install_access_log_filter()
    assert len([f for f in logging.getLogger("uvicorn.access").filters if isinstance(f, StripQueryString)]) == 1


def test_access_lines_keep_everything_useful_except_the_query(access_log_lines):
    logger, lines = access_log_lines
    log_request(logger, "/api/v1/documents/7/search?q=private+thesis+words&k=5")
    log_request(logger, "/api/v1/health", 404)
    assert lines[0] == f'127.0.0.1:50000 - "POST /api/v1/documents/7/search{QUERY_MARKER} HTTP/1.1" 200 OK'
    assert lines[1] == '127.0.0.1:50000 - "POST /api/v1/health HTTP/1.1" 404 Not Found'
    assert "private" not in "".join(lines) and "thesis" not in "".join(lines)


def test_no_record_field_keeps_the_raw_query():
    record = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                               ("127.0.0.1:1", "GET", "/x?q=private+words", "1.1", 200), None)
    assert StripQueryString().filter(record) is True                       # never drops a record
    assert "private" not in record.getMessage() and "private" not in repr(record.args)
    assert "private" not in repr(vars(record))


# --- Telemetry ----------------------------------------------------------------------------------------


def test_telemetry_switches_are_real_and_all_off():
    """Names come from the installed FastAPI's TelemetryConfig; a new switch in a future version fails here."""
    from fastapi.telemetry import TelemetryConfig

    switches = {name for name, kind in typing.get_type_hints(TelemetryConfig).items() if kind is bool}
    assert switches == set(main.TELEMETRY_DISABLED)
    assert all(value is False for value in main.TELEMETRY_DISABLED.values())
    assert {name: main.app._telemetry[name] for name in switches} == main.TELEMETRY_DISABLED
    assert main.app._native_telemetry.enabled() is False


class RecordingTracerProvider:
    """Stands in for an installed OpenTelemetry SDK: any non-placeholder provider counts as configured."""

    def __init__(self):
        self.calls = 0

    def get_tracer(self, *args, **kwargs):
        from opentelemetry.trace import NoOpTracer
        self.calls += 1
        return NoOpTracer()


def test_an_installed_sdk_cannot_switch_thesisguard_telemetry_on(client, monkeypatch):
    import opentelemetry.trace

    provider = RecordingTracerProvider()
    monkeypatch.setattr(opentelemetry.trace, "get_tracer_provider", lambda: provider)

    control = FastAPI()                                                   # FastAPI's defaults, for comparison
    control.get("/x")(lambda: {"ok": True})
    with TestClient(control) as control_client:
        control_client.get("/x")
    assert provider.calls > 0                                             # the fake SDK really activates telemetry

    provider.calls = 0
    assert main.app._native_telemetry.enabled() is False
    assert client.get("/api/v1/health").status_code == 200
    assert provider.calls == 0                                            # ThesisGuard never uses it


def test_otel_environment_variables_cannot_switch_it_on(monkeypatch):
    monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    assert FastAPI()._telemetry["auto_configure"] is True                 # the variable is real...
    configured = FastAPI(telemetry=main.TELEMETRY_DISABLED)
    assert configured._telemetry["auto_configure"] is False               # ...and ThesisGuard overrides it
    assert configured._native_telemetry.enabled() is False


# --- Cancellation -----------------------------------------------------------------------------------


def test_cancellation_is_re_raised_unchanged_but_never_prints_the_interrupted_error(caplog):
    original = {}

    async def app(scope, receive, send):
        try:
            raise ValueError(f"cannot parse {SECRET}")
        except ValueError:
            error = asyncio.CancelledError("cancel scope 1a2b")
            original["error"] = error
            raise error

    async def call():
        await SafeErrorMiddleware(app)({"type": "http", "method": "GET", "path": "/x"}, None, None)

    with caplog.at_level(logging.DEBUG), pytest.raises(asyncio.CancelledError) as caught:
        asyncio.run(call())
    assert caught.value is original["error"] and caught.value.args == ("cancel scope 1a2b",)   # same object
    printed = "".join(traceback.format_exception(caught.value))
    assert SECRET not in printed and "ValueError" not in printed            # context hidden from printing
    assert SECRET not in caplog.text and "while handling: builtins.ValueError at" in caplog.text


def test_keyboard_interrupt_passes_through_untouched():
    async def app(scope, receive, send):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(SafeErrorMiddleware(app)({"type": "http", "method": "GET", "path": "/x"}, None, None))


# --- Startup failures ---------------------------------------------------------------------------------------


def chained_secret():
    try:
        raise KeyError(SECOND)
    except KeyError as inner:
        raise ValueError(f"cannot parse {SECRET}") from inner


def test_a_startup_failure_is_logged_safely_and_raises_a_content_free_error(monkeypatch, caplog):
    def broken(engine):
        chained_secret()

    monkeypatch.setattr(main, "init_db", broken)
    with caplog.at_level(logging.DEBUG), pytest.raises(main.StartupFailed) as caught:
        with TestClient(main.app):
            pass
    printed = "".join(traceback.format_exception(caught.value))            # what uvicorn would print
    assert SECRET not in printed and SECOND not in printed and "KeyError" not in printed
    assert "ThesisGuard could not start (ValueError)" in printed
    assert SECRET not in caplog.text and "ThesisGuard could not start. builtins.ValueError at" in caplog.text


# --- A real uvicorn server ------------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def stop_process_tree(process):
    if os.name == "nt":                     # the venv's python.exe is a launcher with a child process
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    else:
        process.terminate()
    process.wait(timeout=30)


@pytest.fixture(scope="module")
def uvicorn_run(tmp_path_factory):
    """Run the probe app under real uvicorn; server output goes to a FILE (a pipe could fill and block it)."""
    log_path = tmp_path_factory.mktemp("uvicorn") / "server.log"
    port = free_port()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    with open(log_path, "w", encoding="utf-8") as out:
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.tests.uvicorn_probe_app:app",
                                   "--host", "127.0.0.1", "--port", str(port)],
                                  cwd=PROJECT_ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
        try:
            base = f"http://127.0.0.1:{port}"
            for _ in range(120):
                try:
                    httpx.get(f"{base}/ok", timeout=1)
                    break
                except httpx.HTTPError:
                    time.sleep(0.25)
            responses = {
                "crash": httpx.get(f"{base}/crash", timeout=10),
                "teapot": httpx.get(f"{base}/teapot", timeout=10),
                "query": httpx.get(f"{base}/ok", params={"q": "private search words"}, timeout=10),
                "cancel": httpx.get(f"{base}/cancel-while-handling", timeout=10),
                "after": httpx.get(f"{base}/ok", timeout=10),
            }
            time.sleep(0.5)
        finally:
            stop_process_tree(server)
    time.sleep(0.5)
    return responses, log_path.read_text(encoding="utf-8", errors="replace")


def test_real_uvicorn_logs_unexpected_errors_once_and_safely(uvicorn_run):
    responses, log = uvicorn_run
    assert responses["crash"].status_code == 500
    assert responses["crash"].json()["error"]["code"] == "INTERNAL_SERVER_ERROR"
    assert log.count("Unhandled error during GET /crash:") == 1
    assert SECRET not in log and SECOND not in log
    assert responses["after"].status_code == 200                           # still serving


def test_real_uvicorn_keeps_http_exceptions_unchanged(uvicorn_run):
    responses, _ = uvicorn_run
    assert responses["teapot"].status_code == 418 and responses["teapot"].headers["x-kept"] == "yes"


def test_real_uvicorn_access_log_never_contains_query_values(uvicorn_run):
    responses, log = uvicorn_run
    assert responses["query"].status_code == 200
    assert "private" not in log and "search+words" not in log
    assert f'"GET /ok{QUERY_MARKER} HTTP/1.1" 200' in log                  # the line itself is kept


def test_real_uvicorn_cancellation_traceback_carries_no_interrupted_message(uvicorn_run):
    responses, log = uvicorn_run
    assert responses["cancel"].status_code == 500                          # uvicorn's own response
    assert "Request cancelled during GET /cancel-while-handling" in log
    assert SECRET not in log and SECOND not in log
