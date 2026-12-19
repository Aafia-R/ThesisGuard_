"""
CP9: loopback is treated as a NETWORK boundary, not a privacy guarantee.

  * only LITERAL loopback addresses count as local (names are refused);
  * a local endpoint ignores proxy settings (shown with real sockets: by
    default httpx would hand even a 127.0.0.1 request to a configured proxy);
  * redirects are never followed;
  * the CP9 runner refuses every non-local destination, a local model
    without --live-local, and a non-literal Ollama address.
"""

import http.server
import json
import socket
import threading

import httpx
import pytest

from backend.ai import errors
from backend.ai.credentials import is_loopback_url
from backend.ai.providers.openai_compatible import OpenAICompatibleProvider
from backend.ai.selfcheck import mock_completion
from backend.ai.setup import verified_local_destinations
from backend.ai.types import AIMessage, AIRequest
from backend.evaluation.harness import EvaluationRefused, check_model
from backend.shared.ai_catalog import load_catalog

CATALOG = load_catalog()
OLLAMA = CATALOG.providers["ollama"]


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:11434/v1", "http://127.8.9.10:11434/v1", "http://[::1]:11434/v1", "https://127.0.0.1/v1",
])
def test_literal_loopback_addresses_are_local(url):
    assert is_loopback_url(url)


@pytest.mark.parametrize("url", [
    "http://localhost:11434/v1", "http://localhost.localdomain:11434/v1", "http://ip6-localhost/v1",
    "http://[::ffff:127.0.0.1]:11434/v1", "http://0.0.0.0:11434/v1", "http://192.168.1.20:11434/v1",
    "http://127.0.0.1.nip.io/v1", "http://127.0.0.1@example.com/v1", "ftp://127.0.0.1/v1", "127.0.0.1:11434",
    "http://ollama.example.com/v1",
])
def test_everything_else_is_not_local(url):
    assert not is_loopback_url(url)


def test_a_named_local_endpoint_is_not_verified_local():
    assert "ollama_local" in verified_local_destinations(CATALOG, {})            # default 127.0.0.1
    assert "ollama_local" not in verified_local_destinations(CATALOG, {"OLLAMA_BASE_URL": "http://localhost:11434/v1"})


def request() -> AIRequest:
    return AIRequest(model="llama3.2:3b", messages=(AIMessage("user", "synthetic"),), max_output_tokens=50,
                     temperature=0.1, timeout_seconds=10, response_format="none", json_schema=None, options={})


def provider(base_url, transport=None):
    return OpenAICompatibleProvider(name="ollama", config=OLLAMA, base_url=base_url, api_key=None, transport=transport)


def test_local_endpoints_ignore_the_environment_and_never_follow_redirects():
    local = provider("http://127.0.0.1:11434/v1")
    remote = provider("https://api.example.com/v1")
    assert local.local_only and local._client.trust_env is False and local._client.follow_redirects is False
    assert not remote.local_only and remote._client.follow_redirects is False


def test_a_redirect_is_refused_and_not_followed():
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(307, headers={"Location": "http://203.0.113.9/v1/chat/completions"})

    with pytest.raises(errors.ProviderUnavailableError) as refused:
        provider("http://127.0.0.1:11434/v1", httpx.MockTransport(handler)).generate(request())
    assert len(seen) == 1 and "redirect refused" in (refused.value.detail or "")


@pytest.fixture
def fake_ollama_and_proxy(monkeypatch):
    """A local chat-completions server, and a 'proxy' that only records connections."""
    completion = mock_completion("ollama", "llama3.2:3b", json.dumps({"ok": True})).json()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.server.hits += 1
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = json.dumps(completion).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.hits = 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    proxy = socket.socket()
    proxy.bind(("127.0.0.1", 0))
    proxy.listen(5)
    proxy.settimeout(0.5)
    connections = []

    def accept():
        while True:
            try:
                conn, _ = proxy.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            connections.append(1)
            conn.close()

    threading.Thread(target=accept, daemon=True).start()
    proxy_url = f"http://127.0.0.1:{proxy.getsockname()[1]}"
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, proxy_url)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", server, connections
    server.shutdown()
    proxy.close()


def test_proxy_settings_cannot_route_a_local_request_elsewhere(fake_ollama_and_proxy):
    base_url, server, proxy_connections = fake_ollama_and_proxy
    with pytest.raises(Exception):                                             # the control: the risk is real
        httpx.Client(trust_env=True).post(f"{base_url}/chat/completions", json={}, timeout=3)
    assert proxy_connections, "control failed: httpx did not use the proxy for 127.0.0.1"
    proxy_connections.clear()
    response = provider(base_url).generate(request())                          # ThesisGuard's local client
    assert response.text and server.hits == 1 and proxy_connections == []


# --- The CP9 runner's destination check ------------------------------------------------------------------


@pytest.mark.parametrize("model_key", [k for k, m in CATALOG.models.items()
                                       if m.destination not in ("fake", "ollama_local")])
def test_the_runner_refuses_every_cloud_model(model_key):
    with pytest.raises(EvaluationRefused, match="no cloud provider"):
        check_model(CATALOG, model_key, live_local=True, environ={})


def test_the_runner_needs_live_local_and_a_literal_loopback_address_for_ollama():
    with pytest.raises(EvaluationRefused, match="--live-local"):
        check_model(CATALOG, "ollama/llama3.2:3b", live_local=False, environ={})
    for url in ("http://localhost:11434/v1", "http://192.168.1.20:11434/v1"):
        with pytest.raises(EvaluationRefused, match="literal loopback"):
            check_model(CATALOG, "ollama/llama3.2:3b", live_local=True, environ={"OLLAMA_BASE_URL": url})
    assert check_model(CATALOG, "ollama/llama3.2:3b", live_local=True, environ={}) == "ollama_local"
    assert check_model(CATALOG, "fake/structured", live_local=False, environ={}) == "fake"
    with pytest.raises(EvaluationRefused):
        check_model(CATALOG, "fake/structured", live_local=True, environ={})
    with pytest.raises(EvaluationRefused, match="unknown model"):
        check_model(CATALOG, "ollama/not-in-the-catalog", live_local=True, environ={})
