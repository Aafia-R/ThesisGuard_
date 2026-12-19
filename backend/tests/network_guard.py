"""
Test-only network tripwire.

While installed, any Python-level attempt to resolve a non-local hostname or
connect a socket to a non-loopback address raises ExternalNetworkBlocked.
Loopback (127.0.0.0/8, ::1, "localhost") and Unix sockets stay allowed, so
local test servers keep working. FastAPI's TestClient opens no sockets at all.

This is a TRIPWIRE against accidental external calls (e.g. a real AI API) in
tests, NOT a sandbox: C extensions with their own networking, child
processes and raw sockets are not covered. It is installed only by the test
suite (backend/tests/conftest.py) and never affects the running application.
"""

import ipaddress
import socket


class ExternalNetworkBlocked(RuntimeError):
    pass


_LOCAL_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}
_originals: dict = {}


def is_local_host(host) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", "ignore")
    host = str(host).strip().strip("[]").lower()
    if host in _LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


def _check(sock_family, address) -> None:
    if sock_family == getattr(socket, "AF_UNIX", object()):
        return
    if isinstance(address, tuple) and address and is_local_host(address[0]):
        return
    raise ExternalNetworkBlocked(f"tests may not open external network connections ({address!r})")


def install() -> None:
    if _originals:
        return
    _originals["connect"] = socket.socket.connect
    _originals["connect_ex"] = socket.socket.connect_ex
    _originals["getaddrinfo"] = socket.getaddrinfo

    def guarded_connect(self, address):
        _check(self.family, address)
        return _originals["connect"](self, address)

    def guarded_connect_ex(self, address):
        _check(self.family, address)
        return _originals["connect_ex"](self, address)

    def guarded_getaddrinfo(host, *args, **kwargs):
        if not is_local_host(host):
            raise ExternalNetworkBlocked(f"tests may not resolve external hostnames ({host!r})")
        return _originals["getaddrinfo"](host, *args, **kwargs)

    socket.socket.connect = guarded_connect
    socket.socket.connect_ex = guarded_connect_ex
    socket.getaddrinfo = guarded_getaddrinfo


def uninstall() -> None:
    if not _originals:
        return
    socket.socket.connect = _originals.pop("connect")
    socket.socket.connect_ex = _originals.pop("connect_ex")
    socket.getaddrinfo = _originals.pop("getaddrinfo")


def is_installed() -> bool:
    return bool(_originals)
