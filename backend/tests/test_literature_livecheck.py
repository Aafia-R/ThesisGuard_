"""
The isolated literature live check (backend/evaluation/literature_livecheck.py),
run against MOCK transports only: the session network guard blocks real
connections, and every request the command makes is captured here.
"""

from urllib.parse import parse_qs, urlsplit

import httpx

from backend.evaluation import literature_livecheck as check
from backend.tests.test_literature import crossref_work, gzipped, openalex_work

WORKS = [openalex_work("W1", "Rehearsal and viva confidence", "10.1000/abc"),
         openalex_work("W2", "Oral examination anxiety"),
         openalex_work("W3", "Feedback in doctoral defences", "10.1000/def")]


TEST_KEY = "testkey_0123456789abcdef"            # invented; never a real key
TEST_MAILTO = "literature-admin@example.org"


def run(argv, handler, environ=None):
    seen, lines = [], []

    def factory():
        return httpx.MockTransport(lambda request: (seen.append(request), handler(request))[1])

    # environ is always explicit here: the test must not read the developer's real .env
    code = check.main(argv, out=lines.append, transport_factory=factory, environ=environ or {})
    return code, seen, lines


def ok(request):
    if request.url.host == "api.openalex.org":
        return gzipped(200, {"results": WORKS})
    return httpx.Response(200, json={"status": "ok", "message": crossref_work("10.1000/abc", "Rehearsal and viva confidence")})


def test_without_confirm_live_it_refuses_and_sends_nothing():
    built = []
    lines = []
    assert check.main([], out=lines.append, transport_factory=lambda: built.append(1)) == 2
    assert built == [] and "Nothing was sent" in lines[0]
    assert check.main(["--with-crossref"], out=lines.append, transport_factory=lambda: built.append(1)) == 2
    assert built == []


def test_exactly_one_openalex_request_with_the_fixed_query_and_metadata_only_output():
    code, seen, lines = run(["--confirm-live"], ok)
    assert code == 0 and len(seen) == 1
    request = seen[0]
    assert (request.url.scheme, request.url.host, request.url.path) == ("https", "api.openalex.org", "/works")
    params = parse_qs(urlsplit(str(request.url)).query)
    assert params["search.title_and_abstract"] == [check.FIXED_QUERY]
    assert "mailto" not in params and "api_key" not in params
    assert "authorization" not in request.headers and "cookie" not in request.headers
    result = lines[1]
    assert result.startswith("[openalex] PASS error_code=none http_status=200 compressed=yes elapsed=")
    assert result.endswith("works=3 with_doi=2") and lines[-1] == "requests_made=1"
    printed = "\n".join(lines)
    for leaked in ("Rehearsal and viva", "Lovelace", "10.1000", "Journal of Viva"):   # no response content
        assert leaked not in printed


def test_a_429_is_not_retried_and_fails_with_a_safe_code():
    code, seen, lines = run(["--confirm-live"], lambda r: httpx.Response(429, headers={"Retry-After": "1"}))
    assert code == 1 and len(seen) == 1
    assert "FAIL error_code=request_cap_reached http_status=429 compressed=no" in lines[1]


def test_a_transport_failure_reports_the_code_without_the_exception_message():
    def fail(request):
        raise httpx.ConnectError(f"cannot reach {request.url}")

    code, seen, lines = run(["--confirm-live"], fail)
    assert code == 1 and len(seen) == 1
    assert "FAIL error_code=connect_failed http_status=none compressed=unknown" in lines[1]
    assert "cannot reach" not in "\n".join(lines)


def test_with_crossref_adds_exactly_one_lookup_of_the_first_doi():
    code, seen, lines = run(["--confirm-live", "--with-crossref"], ok)
    assert code == 0 and [r.url.host for r in seen] == ["api.openalex.org", "api.crossref.org"]
    assert seen[1].url.raw_path == b"/works/10.1000%2Fabc"
    assert lines[2].startswith("[crossref] PASS error_code=none http_status=200 compressed=no")
    assert lines[2].endswith("record=found") and lines[-1] == "requests_made=2"


def test_with_crossref_sends_nothing_more_when_no_doi_was_returned():
    def no_doi(request):
        return gzipped(200, {"results": [openalex_work("W2", "Oral examination anxiety")]})

    code, seen, lines = run(["--confirm-live", "--with-crossref"], no_doi)
    assert code == 0 and len(seen) == 1 and "[crossref] SKIPPED" in lines[2]


def test_a_configured_openalex_key_is_sent_to_openalex_only_and_never_printed():
    environ = {"OPENALEX_API_KEY": TEST_KEY, "CROSSREF_MAILTO": TEST_MAILTO}
    code, seen, lines = run(["--confirm-live", "--with-crossref"], ok, environ)
    assert code == 0 and len(seen) == 2
    openalex, crossref = (parse_qs(urlsplit(str(r.url)).query) for r in seen)
    assert openalex["api_key"] == [TEST_KEY] and "mailto" not in openalex
    assert "api_key" not in crossref and crossref["mailto"] == [TEST_MAILTO]
    assert "openalex_api_key=configured" in lines[0] and "crossref_mailto=configured" in lines[0]
    printed = "\n".join(lines)
    assert TEST_KEY not in printed and TEST_MAILTO not in printed


def test_without_configuration_no_key_or_mailto_is_sent():
    code, seen, lines = run(["--confirm-live", "--with-crossref"], ok)
    assert code == 0 and all("api_key" not in str(r.url) and "mailto" not in str(r.url) for r in seen)
    assert "openalex_api_key=absent" in lines[0] and "crossref_mailto=absent" in lines[0]


def test_a_key_is_not_printed_even_when_the_request_fails():
    def fail(request):
        raise httpx.ConnectError(f"cannot reach {request.url}")          # the URL holds the key

    code, _, lines = run(["--confirm-live"], fail, {"OPENALEX_API_KEY": TEST_KEY})
    assert code == 1 and TEST_KEY not in "\n".join(lines)
