"""
A tiny application for the REAL-uvicorn tests in test_hardening.py (not a test
module itself). It uses ThesisGuard's real exception handling and access-log
filter, and has no database. Its endpoints raise errors that quote
"confidential" strings, so the tests can check uvicorn's actual output.
"""

import asyncio

from fastapi import FastAPI, HTTPException

from backend.shared.access_log import install_access_log_filter
from backend.shared.exception_handlers import register_exception_handlers

SECRET = "CONFIDENTIAL-THESIS-TEXT-42"
SECOND = "UNPUBLISHED-RESULT-97"

install_access_log_filter()
app = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False,
                         "operation_spans": False, "auto_configure": False})
register_exception_handlers(app)


def chained():
    try:
        raise KeyError(SECOND)
    except KeyError as inner:
        raise ValueError(f"cannot parse {SECRET}") from inner


@app.get("/ok")
def ok():
    return {"ok": True}


@app.get("/crash")
def crash():
    chained()


@app.get("/teapot")
def teapot():
    raise HTTPException(status_code=418, detail="teapot", headers={"X-Kept": "yes"})


@app.get("/cancel-while-handling")
async def cancel_while_handling():
    try:
        chained()
    except ValueError:
        raise asyncio.CancelledError()       # cancellation interrupts the handling of a ValueError
