"""The test-only network tripwire blocks external traffic but not loopback."""

import socket
import threading

import pytest

from backend.tests import network_guard
from backend.tests.network_guard import ExternalNetworkBlocked


def test_guard_is_active_for_the_whole_session():
    assert network_guard.is_installed()


@pytest.mark.parametrize("address", [("8.8.8.8", 53), ("1.1.1.1", 443), ("2001:4860:4860::8888", 443)])
def test_external_connections_are_blocked(address):
    family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        with pytest.raises(ExternalNetworkBlocked):
            sock.connect(address)
        with pytest.raises(ExternalNetworkBlocked):
            sock.connect_ex(address)


def test_external_hostname_resolution_is_blocked():
    with pytest.raises(ExternalNetworkBlocked):
        socket.getaddrinfo("generativelanguage.googleapis.com", 443)
    with pytest.raises(ExternalNetworkBlocked):
        socket.create_connection(("api.groq.com", 443), timeout=1)


def test_loopback_server_still_works():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    received = []

    def accept():
        connection, _ = server.accept()
        received.append(connection.recv(5))
        connection.close()

    thread = threading.Thread(target=accept)
    thread.start()
    with socket.create_connection(("localhost", port), timeout=5) as client:
        client.sendall(b"hello")
    thread.join(timeout=5)
    server.close()

    assert received == [b"hello"]


def test_local_host_detection():
    assert network_guard.is_local_host("127.0.0.1")
    assert network_guard.is_local_host("127.5.0.9")
    assert network_guard.is_local_host("::1")
    assert network_guard.is_local_host("localhost")
    assert not network_guard.is_local_host("0.0.0.0")
    assert not network_guard.is_local_host("192.168.1.10")
    assert not network_guard.is_local_host("ollama.example.com")
