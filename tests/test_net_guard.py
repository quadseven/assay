"""Unit tests for suites/loom_gates/adapters/net_guard.py and its container packaging."""

from __future__ import annotations

import importlib.util
import io
import socket
import subprocess
import sys
import tarfile
from pathlib import Path

import lg_corpus as corpus
import lg_replay as replay
import pytest

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS_DIR = ROOT / "suites" / "loom_gates" / "adapters"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_block_network_refuses_all_six_socket_methods_and_restores_cleanly(monkeypatch):
    """block_network() raises OSError on all six blocked socket methods and restores cleanly."""
    net_guard = _load_module(ADAPTERS_DIR / "net_guard.py", "lg_test_net_guard")
    patched = (
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
        (socket.socket, "sendto"),
        (socket.socket, "sendmsg"),
        (socket, "create_connection"),
        (socket, "getaddrinfo"),
    )
    originals = [(owner, name, getattr(owner, name)) for owner, name in patched]
    for owner, name, orig in originals:
        monkeypatch.setattr(owner, name, orig)

    net_guard.block_network()

    with pytest.raises(OSError, match="network is off in the loom gates replay"):
        socket.create_connection(("192.0.2.1", 80))
    with pytest.raises(OSError, match="network is off in the loom gates replay"):
        socket.getaddrinfo("example.com", 80)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for method_name, args in (
            ("connect", (("192.0.2.1", 80),)),
            ("connect_ex", (("192.0.2.1", 80),)),
            ("sendto", (b"x", ("192.0.2.1", 80))),
            ("sendmsg", ([b"x"],)),
        ):
            with pytest.raises(OSError, match="network is off in the loom gates replay"):
                getattr(sock, method_name)(*args)
    finally:
        sock.close()

    monkeypatch.undo()
    for owner, name, orig in originals:
        assert getattr(owner, name) is orig


def test_both_adapters_import_shared_block_network():
    """Both elder_adapter and loom_adapter import block_network from net_guard."""
    elder = _load_module(ADAPTERS_DIR / "elder_adapter.py", "lg_test_elder_shared")
    loom = _load_module(ADAPTERS_DIR / "loom_adapter.py", "lg_test_loom_shared")
    assert elder.block_network is loom.block_network
    assert elder.block_network.__module__ == "net_guard"


def test_payload_packs_net_guard_without_copying_tools_and_adapters_run_under_python_I(tmp_path, monkeypatch):
    """lg_replay.payload() includes harness/adapters/net_guard.py without copying tools/."""
    monkeypatch.setattr(replay, "_add_archive", lambda *_a, **_k: None)
    cases = corpus.load()[:1]
    raw = replay.payload(cases, {}, None)

    with tarfile.open(fileobj=io.BytesIO(raw), mode="r") as tar:
        names = set(tar.getnames())
        assert "harness/adapters/net_guard.py" in names
        assert not any(n == "tools" or n.startswith("tools/") or "/tools/" in n for n in names)
        member = tar.getmember("harness/adapters/net_guard.py")
        assert tar.extractfile(member).read() == (ADAPTERS_DIR / "net_guard.py").read_bytes()
        tar.extractall(tmp_path, filter="data")

    for script in ("elder_adapter.py", "loom_adapter.py"):
        proc = subprocess.run(
            [sys.executable, "-I", str(tmp_path / "harness" / "adapters" / script), "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
