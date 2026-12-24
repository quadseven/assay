"""Shared test helpers and capability probes for agentic_coding integration tests.

Pure unit tests in tests/test_agentic_coding_grade.py deliberately do not
import this module so they avoid running capability probes at import time.
"""

from __future__ import annotations

import errno
import socket
import sys
import threading
from pathlib import Path

_SUITE_DIR = str(Path(__file__).resolve().parent.parent / "suites" / "agentic_coding")
if _SUITE_DIR not in sys.path:
    sys.path.insert(0, _SUITE_DIR)

import containment_probe  # noqa: E402

# Capability, not presence: inside a lane sandbox the containment tool is
# on PATH and sockets import, but applying a nested sandbox and binding
# sockets are both refused, so presence guards let the tests below run and
# fail on an unmodified tree. The probes try the real operations once, at
# import; a test guarded by a probe skips with the probe's reason when the
# matching probe reports unusable, and runs unchanged when it reports
# usable.
SANDBOX_CAPABILITY = containment_probe.sandbox_capability()
SOCKET_CAPABILITY = containment_probe.socket_capability()

# Expected socket errors when a peer closes or resets its connection mid-stream.
_PEER_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
# Expected errnos when a listening socket is closed by close() during accept().
_SHUTDOWN_ACCEPT_ERRNOS = (errno.EBADF, errno.EINVAL, errno.ECONNABORTED)


def read_one_request(conn: socket.socket) -> bytes | None:
    """One HTTP request, the way a server reads it: the head, then exactly
    Content-Length bytes of body -- and then a look for the client's EOF.
    Go's net/http (Ollama) cancels a request whose client half-closes after
    sending it; the proxy's first version did exactly that, and every real
    call hung while the stub server here did not mind. None means the
    client left and a real server would not have answered."""
    import select

    got = b""
    while b"\r\n\r\n" not in got:
        chunk = conn.recv(65536)
        if not chunk:
            return None
        got += chunk
    head, _, body = got.partition(b"\r\n\r\n")
    length = 0
    for line in head.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":", 1)[1])
    while len(body) < length:
        chunk = conn.recv(65536)
        if not chunk:
            return None
        body += chunk
    readable, _, _ = select.select([conn], [], [], 0.2)
    if readable and not conn.recv(65536):
        return None
    return head + b"\r\n\r\n" + body


class StubModel:
    """A model server that records every request it is handed and answers
    each with a fixed streamed response. What the proxy lets through is
    read here; what it refuses never arrives; a client that half-closes is
    not answered at all, as Ollama would not."""

    def __init__(self, response: bytes = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"):
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.requests: list[bytes] = []
        self.abandoned = 0
        self.errors: list[OSError] = []
        self.response = response
        self._stop = threading.Event()

        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        import time

        while True:
            try:
                conn, _ = self.server.accept()
            except OSError as exc:
                if self._stop.is_set() and exc.errno in _SHUTDOWN_ACCEPT_ERRNOS:
                    return
                self.errors.append(exc)
                raise
            with conn:
                conn.settimeout(5)
                try:
                    got = read_one_request(conn)
                except _PEER_DISCONNECT_ERRORS:
                    got = None
                except OSError as exc:
                    self.errors.append(exc)
                    raise
                if got is None:
                    self.abandoned += 1
                    continue
                self.requests.append(got)
                # three writes with a pause: a response that streams; a
                # client gone mid-stream is a failed write, and the server
                # goes on serving
                try:
                    for piece in (self.response[:8], self.response[8:16], self.response[16:]):
                        conn.sendall(piece)
                        time.sleep(0.02)
                except _PEER_DISCONNECT_ERRORS:
                    self.abandoned += 1
                except OSError as exc:
                    self.errors.append(exc)
                    raise

    def close(self):
        self._stop.set()
        self.server.close()


class StallingModel:
    """A model server mid-prefill: it answers the head of a response and
    then goes quiet, the way a reasoning model does for minutes before its
    first token. It learns its client is gone the way Go's net/http does,
    by reading: EOF or a reset on the connection, never by a failed write,
    because it is not writing. `aborted` holds the moment it learned; a
    server that never learns is the orphaned generation."""

    def __init__(self):
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.aborted: list[float] = []
        self.timed_out: list[float] = []
        self.errors: list[OSError] = []
        self.give_up_at = 10.0
        self._stop = threading.Event()

        threading.Thread(target=self._serve, daemon=True).start()

    def _handle_connection(self, conn) -> None:
        """Read one request, stall mid-response, and record client abort or timeout."""
        import time

        with conn:
            conn.settimeout(5)
            try:
                if read_one_request(conn) is None:
                    return
            except _PEER_DISCONNECT_ERRORS:
                return
            except OSError as exc:
                self.errors.append(exc)
                raise
            started = time.monotonic()
            try:
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n")
                conn.settimeout(self.give_up_at)
                if not conn.recv(1):
                    self.aborted.append(time.monotonic() - started)
            except TimeoutError:
                # Client stayed connected past give_up_at without hanging up
                # (an orphaned generation); record separately from aborted.
                self.timed_out.append(time.monotonic() - started)
            except _PEER_DISCONNECT_ERRORS:
                self.aborted.append(time.monotonic() - started)
            except OSError as exc:
                self.errors.append(exc)
                raise

    def _serve(self):
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError as exc:
                if self._stop.is_set() and exc.errno in _SHUTDOWN_ACCEPT_ERRNOS:
                    return
                self.errors.append(exc)
                raise
            self._handle_connection(conn)

    def close(self):
        self._stop.set()
        self.server.close()


def live_proxy(tmp: str, upstream_port: int = 1, model: str = "m"):
    """A ModelProxy listening the way the runner listens on this platform."""
    import runner

    proxy = runner.ModelProxy("127.0.0.1", upstream_port, model=model)
    if sys.platform == "darwin":
        proxy.listen_tcp()
    else:
        proxy.listen_unix(Path(tmp) / "model.sock")
    return proxy


def raw_http(port: int, request: bytes, *, timeout: float = 5) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as c:
        c.sendall(request)
        got = b""
        try:
            while chunk := c.recv(65536):
                got += chunk
        except _PEER_DISCONNECT_ERRORS:
            # Peer may RST after sending a 403 or closing a pipelined
            # connection with unread bytes still in its receive buffer.
            return got
        return got


def unix_http(path: str, request: bytes, *, refuse_ok: bool = False, timeout: float = 5) -> bytes:
    """One request over a Unix socket, where the proxy may close first.

    Between attempts the proxy's Unix listener stays open (it is bound into
    the agent's box once per sweep, so unlike the TCP listener it is never
    closed and re-bound) and every connection accepted there is closed
    without being read. That close races the client's send, and the kernel
    reports the two orders differently: if the proxy's accept-and-close
    lands first, `sendall` raises BrokenPipeError; if the client's send
    lands first, the bytes sit in a buffer nobody reads and `recv` sees a
    clean EOF. Both are the same refusal, and asserting only the EOF form
    made the between-attempts probe fail whenever scheduling went the other
    way (seen once in CI and once locally on the same loaded day). With
    `refuse_ok` the send-side refusal also reads as b""; everywhere else
    the send must succeed, so a dead listener or a broken proxy still
    raises instead of passing.
    """
    with socket.socket(socket.AF_UNIX) as c:
        c.settimeout(timeout)
        c.connect(path)
        try:
            c.sendall(request)
        except (BrokenPipeError, ConnectionResetError):
            if not refuse_ok:
                raise
            return b""
        got = b""
        try:
            while chunk := c.recv(65536):
                got += chunk
        except _PEER_DISCONNECT_ERRORS:
            if not got and not refuse_ok:
                raise
            return got
        return got


def _task(root: Path, *, agent_script: str, hidden_test: str, planted: str = "") -> dict:
    """A one-task corpus under `root`: `mod.py` with its passing test, an
    agent shell script the attempt runs from the work tree (with `planted`
    beside it, the conftest it will install), and the hidden test the
    grader installs afterwards."""
    before = root / "before"
    before.mkdir(parents=True)
    (before / "mod.py").write_text("def f():\n    return 1\n")
    (before / "test_mod.py").write_text("from mod import f\n\n\ndef test_f():\n    assert callable(f)\n")
    (before / "agent.sh").write_text(agent_script)
    (before / "planted.py").write_text(planted)
    (root / "hidden_test.py").write_text(hidden_test)
    return {"name": "t", "dir": root, "instruction": "x", "allowed": ["mod.py"]}
