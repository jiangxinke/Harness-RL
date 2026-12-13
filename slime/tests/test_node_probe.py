"""The node probe must run before any optional training imports are available."""

import socket
import sys

import pytest

from slime.ray import node_probe

NUM_GPUS = 0


@pytest.fixture
def spec(tmp_path, monkeypatch):
    for key in ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME"):
        monkeypatch.delenv(key, raising=False)
    marker = tmp_path / "output"
    marker.write_text("shared")
    return dict(python=sys.version_info[:2], executable=sys.executable, paths={}, versions={},
                output_marker=str(marker), output_token="shared", multiple_hosts=True)


def test_probe_checks_only_caller_selected_modules(spec):
    spec["imports"] = ["json", "missing_harness_example"]
    errors = node_probe.node_visibility(spec)["errors"]
    assert len(errors) == 1 and "missing_harness_example" in errors[0]


@pytest.mark.parametrize("selector,usable", [("^=eth0", True), ("^eth0", False), ("=lo", False)])
def test_exact_exclusion_does_not_drop_another_interface(spec, monkeypatch, selector, usable):
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", selector)
    monkeypatch.setattr(socket, "if_nameindex", lambda: [(1, "lo"), (2, "eth0"), (3, "eth01")])
    assert (not node_probe.node_visibility(spec)["errors"]) is usable


@pytest.mark.parametrize("port", [0, 12345])
def test_adapter_binds_once_with_correct_address_family(spec, monkeypatch, port):
    calls = []

    class FakeSocket:
        def __init__(self, family, kind):
            assert family == socket.AF_INET6

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def bind(self, address):
            calls.append(address)

    monkeypatch.setattr(socket, "socket", FakeSocket)
    spec["adapter"] = ("::1", port)
    assert not node_probe.node_visibility(spec)["errors"]
    assert calls == [("::1", port)]
