"""
Isolated literature live check: ONE OpenAlex request with a fixed, generic query.

    python -m backend.evaluation.literature_livecheck --confirm-live [--with-crossref]

What it sends: `GET https://api.openalex.org/works` with the fixed query
FIXED_QUERY (no thesis content, no account, no consent, no database, no AI
provider), through the real LiteratureClient and clients.openalex_search.
Hard request cap of 1, no retries. --with-crossref raises the cap to 2 and
adds one Crossref lookup of the first returned DOI (a public identifier).

Optional configuration, read like the app reads it (process environment, then
`.env`): OPENALEX_API_KEY is sent to OpenAlex as `api_key`; CROSSREF_MAILTO (or
LITERATURE_CONTACT_EMAIL) is sent to Crossref as `mailto`. The output says only
whether each is "configured" or "absent", never the values.

Without --confirm-live it refuses and sends nothing. Output is metadata only:
PASS/FAIL, safe error code, HTTP status, whether the reply was compressed,
elapsed time, works found and how many have a DOI. Never response bodies,
headers, keys or exception messages.
"""

import argparse
import re
import sys
import time
from collections.abc import Callable, Mapping

import httpx

from backend.ai.credentials import credential_environment
from backend.modules.literature import clients
from backend.modules.literature.http import LiteratureClient, LiteratureSourceError, openalex_api_key

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")         # same rule as Settings.literature_contact_email


def crossref_mailto(environ: Mapping[str, str]) -> str | None:
    for name in ("CROSSREF_MAILTO", "LITERATURE_CONTACT_EMAIL"):     # same precedence as Settings
        value = (environ.get(name) or "").strip()
        if value:
            return value if _EMAIL.match(value) and len(value) <= 254 else None
    return None

FIXED_QUERY = "viva rehearsal anxiety"     # generic words, unrelated to any thesis


class RecordingTransport(httpx.BaseTransport):
    """Wraps the real transport and keeps only status and content-encoding of each reply."""

    def __init__(self, inner: httpx.BaseTransport):
        self.inner = inner
        self.replies: list[tuple[int, bool]] = []        # (status, compressed)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self.inner.handle_request(request)
        encoding = response.headers.get("content-encoding", "").strip().lower()
        self.replies.append((response.status_code, encoding not in ("", "identity")))
        return response

    def close(self) -> None:
        self.inner.close()


def _check(name: str, transport: RecordingTransport, action: Callable[[], object], out) -> tuple[bool, object]:
    before = len(transport.replies)
    started = time.monotonic()
    code, result = None, None
    try:
        result = action()
    except LiteratureSourceError as error:
        code = error.code
    elapsed = time.monotonic() - started
    reply = transport.replies[before] if len(transport.replies) > before else None
    status = reply[0] if reply else "none"
    compressed = ("yes" if reply[1] else "no") if reply else "unknown"
    ok = code is None
    details = ""
    if ok and isinstance(result, list):
        details = f" works={len(result)} with_doi={sum(1 for w in result if w.doi)}"
    elif ok:
        details = f" record={'found' if result else 'none'}"
    out(f"[{name}] {'PASS' if ok else 'FAIL'} error_code={code or 'none'} http_status={status} "
        f"compressed={compressed} elapsed={elapsed:.2f}s{details}")
    return ok, result


def main(argv=None, *, out=print, transport_factory: Callable[[], httpx.BaseTransport] | None = None,
         environ: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.evaluation.literature_livecheck",
                                     description=__doc__.split("\n\n")[0])
    parser.add_argument("--confirm-live", action="store_true",
                        help="required: sends ONE real request to api.openalex.org")
    parser.add_argument("--with-crossref", action="store_true",
                        help="also ONE Crossref lookup of the first returned DOI (2 requests in total)")
    args = parser.parse_args(argv)
    if not args.confirm_live:
        out("Refused: this sends a real request to OpenAlex. Re-run with --confirm-live. Nothing was sent.")
        return 2

    cap = 2 if args.with_crossref else 1
    transport = RecordingTransport(transport_factory() if transport_factory else httpx.HTTPTransport())
    # Cap = number of planned requests, so a 429 cannot be retried; no pacing waits either.
    environ = credential_environment() if environ is None else environ
    key = openalex_api_key(environ)
    mailto = crossref_mailto(environ) if args.with_crossref else None
    client = LiteratureClient(contact_email=mailto, max_requests=cap, transport=transport, sleep=lambda _: None,
                              openalex_api_key=key)
    out(f"ThesisGuard literature live check (fixed query \"{FIXED_QUERY}\"; request cap {cap}; no retries; "
        f"openalex_api_key={'configured' if key else 'absent'}"
        + (f"; crossref_mailto={'configured' if mailto else 'absent'}" if args.with_crossref else "") + ")")
    try:
        ok, works = _check("openalex", transport, lambda: clients.openalex_search(client, FIXED_QUERY), out)
        if args.with_crossref:
            doi = next((w.doi for w in works or [] if w.doi), None)
            if doi is None:
                out("[crossref] SKIPPED no DOI returned (nothing sent)")
            else:
                ok_crossref, _ = _check("crossref", transport, lambda: clients.crossref_lookup(client, doi), out)
                ok = ok and ok_crossref
        out(f"requests_made={client.requests_made}")
        return 0 if ok else 1
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
