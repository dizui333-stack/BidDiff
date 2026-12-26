import pytest
from tools.offline_pytest import offline


def test_offline_guard_rejects_remote_addresses_and_non_render_commands():
    offline("socket.connect", (None, ("127.0.0.1", 123)))
    offline("subprocess.Popen", ("node", ["node", "tests/render.cjs"]))
    for event, args in [
        ("socket.connect", (None, ("example.invalid", 443))),
        ("socket.getaddrinfo", ("example.invalid", 443)),
        ("subprocess.Popen", ("tool", "tool telemetry")),
    ]:
        with pytest.raises(PermissionError):
            offline(event, args)
