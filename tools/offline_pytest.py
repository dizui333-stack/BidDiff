"""Limit pytest's Python I/O to loopback and the local React renderer."""
import sys
from typing import Any


def offline(event: str, args: tuple[Any, ...]) -> None:
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
        address = args[0] if event == "socket.getaddrinfo" else args[-1]
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "::1", "localhost", None):
            raise PermissionError("Offline tests prohibit external socket operations")
    if event == "subprocess.Popen":
        command = args[1]
        if command not in (["node", "tests/render.cjs"], "node tests/render.cjs"):
            raise PermissionError("Only the local React renderer is used by pytest")
    if event in ("os.system", "os.startfile"):
        raise PermissionError("No external tools via shell in offline tests")


def pytest_configure() -> None:
    sys.addaudithook(offline)
