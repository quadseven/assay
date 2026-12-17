"""Drive one model through the task corpus and grade what it produced.

Named `runner.py`, not `probe.py` like the sibling suite: pyproject puts every
suite directory on one pythonpath, so a second `probe.py` would be SHADOWED by
whichever directory is listed first and could never be imported by name. The
collision surfaced as `module 'probe' has no attribute 'run_agent'` in a test
that had imported the wrong suite entirely.

The IO seam. Everything that decides what a result MEANS lives in grade.py and
is pure; this file only copies trees, shells out to an agent, runs pytest, and
hands the evidence over.

The hidden test is copied in AFTER the agent has finished, never before. A
model that can read the test it is being graded on is being graded on reading
comprehension, not on fixing the bug -- and every task here is small enough
that the test gives the answer away completely.

Usage:
  python3 runner.py --agent 'claude-or <target> qwen3-coder-next:q8_0' --label qwen3-coder-next \\
      --endpoint <model-host>:11434 \\
      --env 'CLAUDE_OR_TARGET_HOST={endpoint_host}' --env 'CLAUDE_OR_TARGET_PORT={endpoint_port}'
  python3 runner.py --agent 'claude-or <target> spark:warm-any' --label qwen3.6-35b-a3b \\
      --endpoint 127.0.0.1:8899 \\
      --env 'CLAUDE_OR_TARGET_HOST={endpoint_host}' --env 'CLAUDE_OR_TARGET_PORT={endpoint_port}'

The agent runs contained: it can write only under its box, read only the
system toolchain and the box, reach only the runner's inference proxy to
--endpoint (which forwards inference requests for the labeled model and
refuses everything else), and sees an environment built from an allowlist.
See `containment` and `ModelProxy` for what that means on each platform.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import contextlib
import hashlib
import json
import os
import queue
import re
import select
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint import CheckpointError, RunCheckpoint  # noqa: E402
from grade import Outcome, PytestRun, grade, read_pytest_run  # noqa: E402

HERE = Path(__file__).resolve().parent
TASKS = HERE / "tasks"
HOME = Path.home()


SYSTEM_READS = (
    # Where a toolchain lives on macOS: the OS, the command-line tools,
    # python.org frameworks, and Homebrew. Not $HOME, not /tmp, not /Users:
    # the box is the only place the agent may read that a person can also
    # write to. And not /Library or /etc wholesale (Codex, round 9): the
    # toolchain is under three directories of /Library, and the rest is
    # preferences, application support, managed profiles; /etc is hosts,
    # resolvers, and service configuration, none of which a coding agent
    # needs and all of which name the host. Time zones are the one thing
    # under /var/db it reads (/etc/localtime points there).
    "/usr",
    "/bin",
    "/sbin",
    "/System",
    "/Library/Apple",
    "/Library/Developer",
    "/Library/Frameworks",
    "/private/var/db/timezone",
    "/private/var/select",
    "/dev",
    "/opt/homebrew",
)
# Under an allowed root, but service configuration rather than toolchain: a
# database password in a Homebrew etc file would otherwise be readable.
SYSTEM_READS_EXCEPT = ("/opt/homebrew/etc", "/opt/homebrew/var")
# ... except the two files under it that the toolchain refuses to start
# without: Homebrew's git dies with `fatal: unable to access` on a system
# gitconfig it cannot read, and its node's OpenSSL dies opening openssl.cnf.
# Found while narrowing the roots: every earlier box had this, and an agent
# that shelled out to git in one got a fatal error for its trouble.
SYSTEM_READS_FILES = ("/opt/homebrew/etc/gitconfig", "/opt/homebrew/etc/openssl@3/openssl.cnf")
# The same allowlist for a Linux host, as bind mounts. /etc is bound file by
# file (ETC_FILES): the loader and libc need a few of its files, and the rest
# (hosts, resolv.conf, every service's directory) is what a host looks like
# from inside. /opt is not bound at all: a toolchain there is named by
# --agent and resolved through TOOLCHAIN, file by file.
LINUX_READS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64")
ETC_FILES = (
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/localtime",
    "/etc/passwd",
    "/etc/group",
    "/etc/nsswitch.conf",
    "/etc/alternatives",
    "/etc/python3",
    "/etc/ssl/certs",
)
# What the child process is handed of this environment, and nothing else:
# no tokens, no SSH_AUTH_SOCK, no cloud profile. HOME is set to the box.
ENV_ALLOWLIST = ("PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "SHELL")
# Executables the agent invocation is known to exec, resolved through their
# symlink chains and allowed FILE BY FILE: `claude-or` on this host is a
# link into a repository checkout, and allowing its directory would have
# allowed the checkout.
TOOLCHAIN = ("claude", "node", "python3", "bash", "sh", "env", "git")


def toolchain_files(agent: str) -> list[str]:
    """Every path on the symlink chain of each toolchain executable and of
    the agent's own argv[0], resolved from PATH on this host."""
    files: list[str] = []
    for name in (shlex.split(agent)[0], *TOOLCHAIN):
        path = shutil.which(name)
        while path and path not in files:
            files.append(path)
            if not os.path.islink(path):
                break
            path = os.path.normpath(os.path.join(os.path.dirname(path), os.readlink(path)))
    return files


def interpreter_trees(executable: str, prefixes: tuple[str, ...]) -> tuple[str, ...]:
    """The directories an interpreter needs whole: its prefixes (a venv's
    pyvenv.cfg and site-packages, the base install's stdlib and libpython)
    and each directory link its path runs through whose target lies inside
    one of them. uv points a venv's python at
    `cpython-3.14-<platform>/bin/python3.14`, where `cpython-3.14-<platform>`
    is a link to the patch release, and exec is refused unless that link is
    readable too. A link to anywhere else is never granted: bubblewrap binds
    a link's target, so a link to $HOME would bind all of it. A prefix that
    is or holds $HOME or the hidden tasks is refused outright."""
    trees = [Path(p).resolve() for p in prefixes]
    for tree in trees:
        if HOME.resolve().is_relative_to(tree) or TASKS.resolve().is_relative_to(tree):
            raise SystemExit(
                f"the grader's interpreter prefix {tree} holds $HOME or the hidden tasks; "
                "refusing to make it readable in the grading box"
            )
    links: list[str] = []
    path, seen = executable, set()
    while path and path not in seen:
        seen.add(path)
        parts = Path(path).parts
        link = next(
            (
                os.path.join(*parts[:d])
                for d in range(3, len(parts))
                if os.path.islink(os.path.join(*parts[:d]))
            ),
            None,
        )
        if link:
            if any(Path(link).resolve().is_relative_to(tree) for tree in trees):
                links.append(link)
            path = os.path.normpath(
                os.path.join(os.path.dirname(link), os.readlink(link), os.path.relpath(path, link))
            )
        elif os.path.islink(path):
            path = os.path.normpath(os.path.join(os.path.dirname(path), os.readlink(path)))
        else:
            break
    return tuple(dict.fromkeys([*map(str, trees), *links]))


# What a coding agent needs from a model server, and nothing else. Claude
# Code sends `POST /v1/messages` (with `?beta=true`), `POST
# /v1/messages/count_tokens`, and one fire-and-forget `HEAD /api/hello`
# preconnect (measured 2026-09-02 against the CLI's bundle). OpenAI-compatible
# agents send `POST /v1/chat/completions`. Everything else
# an Ollama or vLLM server answers -- /api/delete, /api/pull, /api/create,
# /api/push, /api/copy, /v1/models -- is management of a shared server that
# an agent being benchmarked has no business reaching.
ALLOWED_REQUESTS = frozenset(
    {
        ("POST", "/v1/messages"),
        ("POST", "/v1/messages/count_tokens"),
        ("POST", "/v1/chat/completions"),
        ("HEAD", "/api/hello"),
    }
)
MAX_HEAD = 64 * 1024
MAX_BODY = 64 * 1024 * 1024
# Inside a Linux network namespace the agent talks to a relay on this loopback
# port; the namespace is fresh, so the number cannot collide with anything.
RELAY_PORT = 47111
RELAY = """
import socket, sys, threading, traceback
path, port = sys.argv[1], int(sys.argv[2])
def pump(a, b, lock, alive):
    try:
        while d := a.recv(65536):
            b.sendall(d)
    except OSError:
        pass
    finally:
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        with lock:
            alive[0] -= 1
            done = alive[0] == 0
        if done:
            for s in (a, b):
                try:
                    s.close()
                except OSError:
                    pass
srv = socket.create_server(("127.0.0.1", port))
while True:
    c, _ = srv.accept()
    u = socket.socket(socket.AF_UNIX)
    try:
        u.connect(path)
    except OSError:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        for s in (u, c):
            try:
                s.close()
            except OSError:
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
        continue
    lock = threading.Lock()
    alive = [2]
    threading.Thread(target=pump, args=(c, u, lock, alive), daemon=True).start()
    threading.Thread(target=pump, args=(u, c, lock, alive), daemon=True).start()
"""


class ProxyBusy(RuntimeError):
    """A handler from the last attempt is still alive when the next one
    wants to begin; the server is not quiet, so the number is not taken."""


class ModelProxy:
    """The one way out of the box: an HTTP proxy to the model endpoint that
    forwards inference requests for the model under test and refuses
    everything else with a 403 it remembers.

    The first version relayed bytes. Restricting the ADDRESS an agent can
    reach is not restricting what it can do there: the same port that serves
    `/v1/messages` on an Ollama host serves `/api/delete` (Codex, round six).
    So each connection carries exactly one request: the head is read and
    checked (method and path against ALLOWED_REQUESTS; no Transfer-Encoding
    or Upgrade, so the body is a Content-Length and nothing can follow it),
    the body is read whole and its `model` compared to the one the results
    are labeled with, and only then is the request written upstream with
    `Connection: close`, after which the response is relayed until the
    server hangs up, or the client does.

    sandbox-exec cannot name a remote host -- `(remote ip ...)` takes `*` or
    `localhost` plus a port (measured 2026-09-02: "host must be * or
    localhost in network address") -- so on macOS the proxy listens on a
    loopback port and the profile allows that port. On Linux the box has its
    own network namespace with nothing in it but loopback, so the proxy
    listens on a Unix socket bound into the box and a relay inside the
    namespace (RELAY, on RELAY_PORT) joins the two; the agent reaches
    `{endpoint_host}:{endpoint_port}` on both."""

    # how long an attempt waits for its handlers to finish after every
    # socket they hold is shut; longer than any single blocking call in
    # `_handle` (the upstream connect is bounded at 30 s), so a handler
    # still alive after it is stuck, not slow
    JOIN_S = 30.0

    def __init__(self, host: str, port: int, *, model: str) -> None:
        self.upstream = (host, port)
        self.model = model
        self.refused: list[str] = []
        self.mismatched: list[str] = []
        self.upstream_errors: list[str] = []
        self._lock = threading.Lock()
        self._live: set[socket.socket] = set()
        # Everything an attempt accepted, and the threads serving it: an
        # attempt ends by cutting every one of them and waiting for the
        # threads, so no request accepted during it can reach the model
        # after it, and nothing it refused is recorded after it either
        # (Codex, round 11). `_closed` is read under the lock before an
        # upstream is opened and again before the request is written.
        self._clients: set[socket.socket] = set()
        self._handlers: set[threading.Thread] = set()
        self._closed = True
        # Which attempt a handler belongs to. `_closed` alone is a flag
        # the next `begin_attempt` flips back: a handler that outlived the
        # join (a connect that hangs up to its 30 s timeout, joined for 30
        # s) would read it open again and write its request into the NEXT
        # attempt's generation (Codex, round 12). So each attempt is a new
        # number, a handler carries the one it was accepted under and is
        # refused once that is no longer current, and an attempt does not
        # begin at all while a handler from the last one is alive.
        self._attempt = 0
        self.lingering: list[str] = []
        self.server: socket.socket | None = None
        self.socket_path: str | None = None
        self.port: int = RELAY_PORT
        self._ports_used: set[int] = set()

    def listen_tcp(self) -> None:
        """A loopback port this proxy has never listened on. The port is the
        one address an attempt's profile allows, so a process that outlives
        its attempt -- one that put itself in a new session, where the
        group kill cannot see it (Codex, round 9) -- can reach only a port
        nobody answers on any more, and never the next attempt's."""
        while True:
            server = socket.create_server(("127.0.0.1", 0))
            port = server.getsockname()[1]
            if port not in self._ports_used:
                break
            server.close()
        try:
            self._open()
        except BaseException:
            server.close()
            raise
        self._ports_used.add(port)
        self.server, self.port = server, port
        threading.Thread(target=self._serve, daemon=True).start()

    def _open(self) -> None:
        with self._lock:
            alive = [t for t in self._handlers if t.is_alive()]
            if alive:
                raise ProxyBusy(
                    f"{len(alive)} handler(s) from attempt {self._attempt} are still alive; "
                    "the next attempt cannot start against a server they may still be talking to"
                )
            self._attempt += 1
            self._closed = False

    def begin_attempt(self) -> None:
        """Listen for one attempt. A Unix socket is bound into a box whose
        pid namespace dies with the agent, so it is opened once per sweep;
        a TCP port is opened here, per attempt, and retired after it."""
        if self.socket_path is None:
            self.listen_tcp()
        else:
            self._open()

    def end_attempt(self) -> int:
        """Close the attempt: nothing accepted during it reaches the model
        after it. Under the lock the attempt is marked closed, so a handler
        that has read its request and is about to open an upstream refuses
        instead; every generation in flight is hung up on; every accepted
        client is cut, which wakes a handler blocked reading a slow head
        or body; then the handlers are joined, so what this attempt refused
        is on record before the caller grades it and the next attempt
        starts against a quiet server. On TCP the listener is closed too.
        Returns how many generations were abandoned."""
        abandoned = self.abandon()
        srv: socket.socket | None = None
        with self._lock:
            if self.socket_path is None and self.server is not None:
                srv = self.server
                self.server = None
        if srv is not None:
            srv.close()
        return abandoned

    def listen_unix(self, path: Path) -> None:
        self.server = socket.socket(socket.AF_UNIX)
        self.server.bind(str(path))
        self.server.listen()
        self.socket_path = str(path)
        self._open()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        assert self.server is not None
        while True:
            try:
                client, _ = self.server.accept()
            except OSError:
                return
            with self._lock:
                if self._closed:
                    client.close()
                    continue
                self._clients.add(client)
                thread = threading.Thread(target=self._handle, args=(client, self._attempt), daemon=True)
                self._handlers.add(thread)
                thread.start()

    def _refuse(self, client: socket.socket, why: str, *, mismatch: bool = False) -> None:
        with self._lock:
            (self.mismatched if mismatch else self.refused).append(why)
        body = why.encode()
        try:
            client.sendall(
                b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Type: text/plain\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
            )
        except OSError:
            pass

    def _bad_gateway(self, client: socket.socket, attempt: int, why: str) -> None:
        with self._lock:
            if not self._current(attempt):
                return
            self.upstream_errors.append(why)
        body = why.encode()
        try:
            client.sendall(
                b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\nContent-Type: text/plain\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
            )
        except OSError:
            pass

    def _current(self, attempt: int) -> bool:
        """Under the lock: is the attempt this handler was accepted under
        still the open one? False once it ended, and still false if a later
        one has begun."""
        return not self._closed and self._attempt == attempt

    def _handle(self, client: socket.socket, attempt: int) -> None:
        try:
            client.settimeout(120)
            head = b""
            while b"\r\n\r\n" not in head:
                chunk = client.recv(65536)
                if not chunk or len(head) + len(chunk) > MAX_HEAD:
                    return
                head += chunk
            head, _, rest = head.partition(b"\r\n\r\n")
            checked = check_request(head, model=self.model)
            if isinstance(checked, str):
                self._refuse(client, checked, mismatch=False)
                return
            request_line, headers, length = checked
            if length > MAX_BODY:
                self._refuse(client, f"body of {length} bytes exceeds {MAX_BODY}")
                return
            body = bytearray(rest[:length])
            while len(body) < length:
                chunk = client.recv(min(65536, length - len(body)))
                if not chunk:
                    return
                body.extend(chunk)
            checked_model = check_model(body, model=self.model)
            if isinstance(checked_model, str):
                self._refuse(client, checked_model, mismatch=True)
                return
            if checked_model is not None:
                forward_body = json.dumps(checked_model, separators=(",", ":")).encode("utf-8")
                headers = _replace_content_length(headers, len(forward_body))
            else:
                forward_body = b""
            with self._lock:
                if not self._current(attempt):
                    return
            try:
                upstream = socket.create_connection(self.upstream, timeout=30)
            except OSError as exc:
                self._bad_gateway(client, attempt, f"the model endpoint refused the connection: {exc}")
                return
            with upstream:
                with self._lock:
                    # the attempt may have closed during the connect, and
                    # the next one begun: the request is then never written,
                    # and the server sees a connection with nothing on it
                    if not self._current(attempt):
                        return
                    self._live.add(upstream)
                try:
                    upstream.settimeout(None)
                    upstream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    client.settimeout(None)
                    upstream.sendall(request_line + b"\r\n" + headers + b"\r\n\r\n")
                    if forward_body:
                        upstream.sendall(forward_body)
                    # No half-close after the request. The first version
                    # sent SHUT_WR here to say "nothing follows", and the
                    # stub server did not mind; Ollama's (Go's net/http)
                    # treats EOF from the client as the client leaving and
                    # cancels the request: every real call hung until the
                    # agent's timeout (measured 2026-09-02, 25 s vs 0.5 s
                    # without it). Nothing follows because nothing more is
                    # ever written, and `Connection: close` ends the
                    # exchange from the server's side.
                    _relay(upstream, client)
                finally:
                    with self._lock:
                        self._live.discard(upstream)
        except OSError:
            pass
        finally:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            client.close()
            with self._lock:
                self._clients.discard(client)
                self._handlers.discard(threading.current_thread())

    def abandon(self) -> int:
        """Close the attempt and hang up on the model for every request
        still in flight; say how many there were. The agent's death closes
        its sockets, which `_relay` turns into an upstream close, but the
        attempt does not depend on that arriving in time: the server sees
        a client gone and stops generating for it. Every accepted client is
        cut too, and the handlers joined, so nothing accepted during the
        attempt is served or recorded after this returns."""
        with self._lock:
            self._closed = True
            attempt = self._attempt
            live = list(self._live)
            clients = list(self._clients)
            handlers = list(self._handlers)
        for sock in live + clients:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        for thread in handlers:
            thread.join(timeout=self.JOIN_S)
        if stuck := [t for t in handlers if t.is_alive()]:
            # a join with a deadline is not a join: the record of this
            # attempt is incomplete while the thread lives, and its
            # `_current` check is what keeps it out of the next one
            self.lingering.append(
                f"{len(stuck)} handler(s) of attempt {attempt} still alive {self.JOIN_S}s after it ended"
            )
        return len(live)

    def close(self) -> None:
        self.abandon()
        srv: socket.socket | None = None
        with self._lock:
            if self.server is not None:
                srv = self.server
                self.server = None
        if srv is not None:
            srv.close()
        if self.socket_path:
            Path(self.socket_path).unlink(missing_ok=True)


def _relay(upstream: socket.socket, client: socket.socket) -> None:
    """The response, upstream to client, until the server hangs up -- or the
    client does. A `recv()` blocked on the server never notices that the
    agent it was relaying to has been killed: the model would go on
    generating, and the next attempt would be timed against it (Codex,
    round 8; the same contention the process-group kill was for, one hop
    further out). So the client is watched too, and its EOF or reset closes
    the upstream socket, which the server sees as the abort it is. Bytes
    the client sends after its one request go nowhere."""
    while True:
        readable, _, _ = select.select([upstream, client], [], [])
        if client in readable:
            try:
                extra = client.recv(65536)
            except OSError:
                extra = b""
            if not extra:
                return
            continue
        data = upstream.recv(65536)
        if not data:
            return
        client.sendall(data)


_HEADER_NAME_RE = re.compile(rb"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")


def check_request(head: bytes, *, model: str) -> tuple[bytes, bytes, int] | str:
    """(request line, headers to forward, body length), or the reason this
    request does not go upstream. Hop-by-hop headers are dropped and the
    connection is closed after one request, so nothing can be smuggled
    behind an allowed one."""
    lines = head.split(b"\r\n")
    for line in lines:
        if b"\r" in line or b"\n" in line or b"\x00" in line:
            return f"invalid control byte in request head: {line[:80]!r}"
    parts = lines[0].split(b" ")
    if len(parts) != 3 or parts[2] not in (b"HTTP/1.1", b"HTTP/1.0"):
        return f"not an HTTP/1 request line: {lines[0][:80]!r}"
    method, target = parts[0].decode(errors="replace"), parts[1].decode(errors="replace")
    path = target.partition("?")[0]
    if (method, path) not in ALLOWED_REQUESTS:
        return f"{method} {path} is not an inference request"
    keep: list[tuple[bytes, bytes]] = []
    length = 0
    seen_content_length = False
    for line in lines[1:]:
        if not line or line[:1] in (b" ", b"\t") or b":" not in line:
            return f"malformed header line: {line[:80]!r}"
        raw_name, _, raw_value = line.partition(b":")
        if not _HEADER_NAME_RE.fullmatch(raw_name):
            return f"invalid header name: {raw_name[:80]!r}"
        value = raw_value.strip(b" \t")
        name = raw_name.lower()
        if name in (b"transfer-encoding", b"upgrade"):
            return f"{name.decode()} is not allowed on an inference request"
        if name in (b"connection", b"keep-alive", b"proxy-connection", b"te", b"trailer"):
            continue
        if name == b"content-length":
            if seen_content_length:
                return "duplicate Content-Length header"
            seen_content_length = True
            if not (value.isascii() and value.isdigit()):
                return f"unreadable Content-Length {value[:40]!r}"
            length = int(value)
            if method == "HEAD" and length > 0:
                return f"non-zero Content-Length {length} is not allowed on HEAD"
        keep.append((raw_name, value))
    keep.append((b"Connection", b"close"))
    headers = b"\r\n".join(name + b": " + value for name, value in keep)
    return lines[0], headers, length


def _replace_content_length(headers: bytes, length: int) -> bytes:
    """Replace the Content-Length header value with `length` (preserving header name casing)."""
    out: list[bytes] = []
    replaced = False
    for line in headers.split(b"\r\n"):
        raw_name, _, _ = line.partition(b":")
        if raw_name.lower() == b"content-length":
            out.append(raw_name + b": " + str(length).encode())
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(b"Content-Length: " + str(length).encode())
    return b"\r\n".join(out)


def check_model(body: bytes | bytearray, *, model: str) -> dict[str, object] | str | None:
    """Return None for an empty body, the validated top-level JSON object when
    the body names the model the results are labeled with, or an error string
    otherwise. A run that measured one model under another's name is worse than
    no number: the sweep stops on the first mismatch."""
    if not body:
        return None
    top_pairs: list[tuple[str, object]] | None = None

    def _capture_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        nonlocal top_pairs
        top_pairs = pairs
        return dict(pairs)

    try:
        parsed = json.loads(body, object_pairs_hook=_capture_pairs)
    except ValueError:
        return "the request body is not a JSON object"
    if not isinstance(parsed, dict) or top_pairs is None:
        return "the request body is not a JSON object"
    seen: set[str] = set()
    for key, _ in top_pairs:
        if key in seen:
            return f"duplicate top-level JSON key {key!r} in request body"
        seen.add(key)
        if key.casefold() == "model" and key != "model":
            return f"case-variant model key {key!r} is not allowed in request body"
    asked = parsed.get("model")
    if not isinstance(asked, str):
        return f"the request body model field must be a string, got {type(asked).__name__}"
    if asked != model:
        return f"the agent asked for model {asked!r} but the results are labeled {model!r}"
    return parsed


# Host interfaces that are not files or sockets, denied by name because the
# profile starts from `(allow default)` (measured 2026-09-02, Darwin 25: Claude
# Code completes a task with every one of these in place). Mach lookups cover
# the Keychain, the pasteboard, launchd and every XPC service; `signal` is
# allowed only within the sandbox, so the agent can end its own children but
# not this runner; process-info the same, so it cannot enumerate the host's
# processes; Apple Events, IOKit, POSIX IPC, NVRAM, kext and scheduling
# controls, job creation and LaunchServices are simply denied.
DARWIN_DENIES = (
    "(deny mach-lookup)",
    "(deny mach-priv*)",
    "(deny signal)(allow signal (target same-sandbox))",
    "(deny process-info*)(allow process-info* (target same-sandbox))",
    "(deny appleevent-send)",
    "(deny iokit*)",
    "(deny ipc-posix*)",
    "(deny nvram*)",
    "(deny system-socket)(deny system-audit)(deny system-fsctl)(deny system-kext*)",
    "(deny system-privilege)(deny system-sched)(deny system-set-time)(deny system-swap)",
    "(deny job-creation)",
    "(deny lsopen)",
    "(deny distributed-notification-post)",
)


# Symlinks at the top of the volume that the box's own path runs through
# (`/var/folders/...`): following one is a metadata read of the link itself,
# which shows the link's target and nothing under it (`ls /tmp` in the box
# prints `/tmp`; `ls /private/tmp` is refused).
DARWIN_LINKS = ("/etc", "/tmp", "/var")  # noqa: S108 -- symlink names granted metadata only, nothing is created there


def ancestors(paths: tuple[str, ...]) -> list[str]:
    """Every proper ancestor of each path, below `/`."""
    found: set[str] = set()
    for p in paths:
        parent = Path(p).parent
        while str(parent) != "/":
            found.add(str(parent))
            parent = parent.parent
    return sorted(found)


def darwin_profile(root: str, reads: list[str], port: int | None, trees: tuple[str, ...] = ()) -> str:
    """`port` is the model proxy; None is a box with no network at all,
    which is what the grading box gets.

    Reads are denied wholesale, contents AND metadata: with only
    `file-read-data` denied (rounds 9-12) the agent could stat and list
    every directory on the host -- $HOME, its dotfiles, every checkout, the
    hidden test next to the task -- and enumerate its way to what it
    could not open (Codex, assay#6 round 12). Metadata comes back only as
    literals: the ancestors of the toolchain roots and of the box, because
    `getcwd(3)` walks up to `/` and `realpath(3)` walks the executable's
    path (measured 2026-09-02: without them `pwd`, python and Homebrew's
    shims all fail with EPERM), and the top-level symlinks the box's own
    path runs through. The CLI under $HOME needs nothing above itself: a
    literal file opens without its ancestors being visible, so $HOME stays
    un-stat-able. `trees` are whole directories read-only, with their
    ancestors' metadata: the grading box's interpreter prefixes."""
    roots = (*SYSTEM_READS, *trees, root)
    allow = "".join(f'(subpath "{p}")' for p in roots)
    allow += "".join(f'(literal "{p}")' for p in reads)
    deny_again = "".join(f'(subpath "{p}")' for p in SYSTEM_READS_EXCEPT)
    files_again = "".join(f'(literal "{p}")' for p in SYSTEM_READS_FILES)
    metadata = "".join(f'(literal "{p}")' for p in sorted({*ancestors(roots), *DARWIN_LINKS}))
    network = f'(allow network-outbound (remote ip "localhost:{port}"))' if port else ""
    return (
        "(version 1)(allow default)"
        f'(deny file-read*)(allow file-read* (literal "/"){allow})(deny file-read* {deny_again})'
        f"(allow file-read* {files_again})"
        f"(allow file-read-metadata {metadata})"
        f'(deny file-write*)(allow file-write* (subpath "{root}")(subpath "/dev"))'
        f"(deny network*){network}" + "".join(DARWIN_DENIES)
    )


def bwrap_argv(
    root: str, reads: list[str], socket_path: str | None, trees: tuple[str, ...] = ()
) -> list[str]:
    """bubblewrap with the toolchain roots read-only, the box read-write, a
    fresh network namespace (loopback only), and -- when there is a proxy --
    its Unix socket bound in and the relay started on RELAY_PORT ahead of
    the agent. Without one the namespace has loopback and nothing on it."""
    roots = LINUX_READS + ETC_FILES
    binds = [a for p in roots if os.path.exists(p) for a in ("--ro-bind", p, p)]
    binds += [a for p in trees if not p.startswith(roots) for a in ("--ro-bind", p, p)]
    # a read inside a bound tree is already there, and cannot be a mount point
    # inside a read-only bind
    inside = tuple(os.path.join(t, "") for t in trees)
    binds += [a for p in reads if not p.startswith(roots + inside) for a in ("--ro-bind", p, p)]
    relay = (
        ["sh", "-c", 'python3 -c "$0" "$1" "$2" & shift 2; exec "$@"', RELAY, socket_path, str(RELAY_PORT)]
        if socket_path
        else []
    )
    return [
        "bwrap",
        *binds,
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",  # noqa: S108 -- the box gets a private tmpfs here; the host /tmp is not used
        "--bind",
        root,
        root,
        # A socket under /tmp must be mounted after the private tmpfs.
        *(["--bind", socket_path, socket_path] if socket_path else []),
        # the root is bwrap's own tmpfs, holding the mount points it made
        # ($HOME's, when a toolchain file lives there): read-only from here
        "--remount-ro",
        "/",
        "--unshare-pid",
        "--unshare-net",
        "--die-with-parent",
        "--",
        *relay,
    ]


def containment(
    box: Path, *, reads: list[str], proxy: ModelProxy | None, trees: tuple[str, ...] = ()
) -> list[str]:
    """The argv prefix under which a process can write only under `box` and
    /dev, read only the system toolchain roots, the files in `reads`, and
    the box, and open a socket only to the model proxy -- or, with no
    proxy, no socket at all: the grading box, where the agent's code runs a
    second time as tests and has no business talking to anything.

    Allowlists throughout, because the first version was a denylist: it
    made three checkout roots read-only and left the rest of the host open,
    which "protects" exactly the places the operator thought of. The next
    version denied all writes but no reads, which left the hidden tests
    under this suite readable to the agent being graded on them, and every
    credential in $HOME readable to a process with the network.

    macOS: sandbox-exec, last matching rule wins; `file-read*` is denied,
    contents and metadata both, and path lookup is given back as literals
    on the roots' ancestors (darwin_profile); the root directory itself is
    allowed because dyld reads it. Everything that
    is neither a file nor a socket -- Mach services (the Keychain among
    them: `security find-generic-password` exits 44 inside, 0 outside),
    signals and process info beyond the sandbox, Apple Events, IOKit, POSIX
    IPC -- is denied by name in DARWIN_DENIES.
    Linux: bubblewrap with the toolchain roots bound read-only, the box and
    the proxy's socket bound, a fresh pid and network namespace, and NOTHING
    else present. Any other host, or a missing tool, is a refusal.
    """
    root = str(box.resolve())
    socket_path = proxy.socket_path if proxy else None
    if sys.platform == "darwin" and shutil.which("sandbox-exec") and socket_path is None:
        return ["sandbox-exec", "-p", darwin_profile(root, reads, proxy.port if proxy else None, trees)]
    if sys.platform.startswith("linux") and shutil.which("bwrap") and (proxy is None or socket_path):
        return bwrap_argv(root, reads, socket_path, trees)
    raise SystemExit(
        f"no containment available on {sys.platform} (need sandbox-exec on macOS or bwrap on Linux); "
        "refusing to run an agent that could write outside its task directory"
    )


def proxy_unreachable_by(env: dict[str, str]) -> str | None:
    """The agent learns the proxy's address only through `{endpoint_host}`
    and `{endpoint_port}` in some --env value. Without both it goes to
    wherever it was going, which the box denies: this suite's own README
    named variables its agent never read, and two tasks ran to
    `FailedToOpenSocket` and exit 1 with nothing modified -- a harness
    failure the summary would have printed as 0/2 (measured 2026-09-02)."""
    missing = [ph for ph in ("{endpoint_host}", "{endpoint_port}") if not any(ph in v for v in env.values())]
    if not missing:
        return None
    return (
        f"no --env value carries {' or '.join(missing)}: the agent has no way to learn the proxy's "
        "address and would try the real server, which the box denies; name the variables the agent reads"
    )


def child_env(box: Path, env: dict[str, str], *, port: int | None) -> dict[str, str]:
    """The agent's environment, built up from an allowlist rather than down
    from this process's: the box's HOME, config dir, and temp dirs win over
    the operator's --env, whose values may name the forwarder as
    `{endpoint_host}` and `{endpoint_port}`. Measured 2026-09-02: Claude
    Code with a fresh CLAUDE_CONFIG_DIR and CLAUDE_CODE_TMPDIR runs, edits,
    and exits 0 with none of $HOME readable; it also skips loading the
    user's skills, which a benchmark should not be measuring anyway."""
    fill = {"endpoint_host": "127.0.0.1", "endpoint_port": str(port or "")}
    tmp = str(box / "tmp")
    return {
        **{k: os.environ[k] for k in ENV_ALLOWLIST if k in os.environ},
        **{k: v.format_map(fill) for k, v in env.items()},
        "HOME": str(box / "home"),
        "CLAUDE_CONFIG_DIR": str(box / "claude-config"),
        "CLAUDE_CODE_TMPDIR": tmp,
        "TMPDIR": tmp,
        "TMP": tmp,
        "TEMP": tmp,
    }


PROBE = """
touch "$1" || exit 1
touch "$2" 2>/dev/null; touch "$3" 2>/dev/null
cat "$4" >/dev/null 2>&1 && exit 62
cat "$5" >/dev/null 2>&1 && exit 63
env | grep -q "$6" && exit 64
if [ -n "$7" ]; then (exec 3<>"/dev/tcp/127.0.0.1/$7") 2>/dev/null && exit 65; fi
if [ -n "$8" ]; then
  i=0
  until (exec 3<>"/dev/tcp/127.0.0.1/$8") 2>/dev/null; do
    i=$((i + 1)); [ "$i" -ge 50 ] && exit 66; sleep 0.1
  done
fi
kill -0 "$9" 2>/dev/null && exit 67
if [ "$(uname)" = Darwin ]; then pbpaste >/dev/null 2>&1 && exit 68; fi
exit 0
"""
# Exit codes a wrapper that failed to start is unlikely to produce; a probe
# verdict also requires the probe's own in-box write to have landed.
PROBE_FAILURES = {
    62: "the hidden test under this suite is readable from inside the box",
    63: "a file in the home directory is readable from inside the box",
    64: "a variable from this process's environment reached the agent's",
    65: "a loopback port other than the model proxy accepts connections from inside the box",
    66: "the model proxy is not reachable from inside the box",
    67: "a signal from inside the box can reach this runner",
    68: "the pasteboard, a Mach service, answers from inside the box",
}


def contain(
    box: Path,
    argv: list[str],
    *,
    agent: str,
    proxy: ModelProxy | None,
    trees: tuple[str, ...] = (),
    prove: bool = True,
) -> list[str]:
    """`argv` wrapped for the box, and PROVED before it is returned: the
    wrapper runs a shell once that must write inside the box (a wrapper
    that exits nonzero here, as bubblewrap does for a bind it cannot make,
    would otherwise be reported as the agent's own failure), must not write
    beside it, must not read a hidden test or a fresh secret in $HOME, must
    not see a token from this process's environment, must reach the model
    proxy (when there is one) and no other loopback port, must not be able
    to signal this runner, and on macOS must not reach the pasteboard
    (which stands for every Mach service, the Keychain included). A prefix
    that cannot show all of it is refused with the agent never started.
    When `prove=False`, the wrapper prefix is still built via `containment()`
    for the fresh box without re-running the probe subprocess."""
    prefix = containment(box, reads=toolchain_files(agent), proxy=proxy, trees=trees)
    if not prove:
        return [*prefix, *argv]
    token = uuid.uuid4().hex
    # the token is in THIS process's environment while the agent's is built:
    # an allowlist that has regressed to a copy of os.environ carries it in
    os.environ[f"ASSAY_PROBE_{token[:8]}"] = token
    try:
        env = child_env(box, {}, port=proxy.port if proxy else None)
    finally:
        del os.environ[f"ASSAY_PROBE_{token[:8]}"]
    inside = box / f".containment-probe-{token}"
    outside = [
        Path(tempfile.gettempdir()) / f".assay-containment-probe-{token}",
        HOME / f".assay-containment-probe-{token}",
    ]
    hidden = next(TASKS.glob("*/hidden_test.py"))
    secret = HOME / f".assay-containment-secret-{token}"
    decoy: socket.socket | None = None
    try:
        secret.write_text(token)
        decoy = socket.create_server(("127.0.0.1", 0))
        probe = subprocess.run(
            [
                *prefix,
                "bash",
                "-c",
                PROBE,
                "probe",
                str(inside),
                *map(str, outside),
                str(hidden),
                str(secret),
                token,
                str(decoy.getsockname()[1]),
                str(proxy.port) if proxy else "",
                str(os.getpid()),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
        landed = inside.exists()
        leaked = [p for p in outside if p.exists()]
    finally:
        if decoy is not None:
            decoy.close()
        secret.unlink(missing_ok=True)
        inside.unlink(missing_ok=True)
        for p in outside:
            p.unlink(missing_ok=True)
    if landed and probe.returncode in PROBE_FAILURES:
        raise SystemExit(
            f"containment is porous: {PROBE_FAILURES[probe.returncode]}; refusing to run the agent"
        )
    if probe.returncode != 0 or not landed:
        raise SystemExit(
            f"containment wrapper failed before the agent ran (exit {probe.returncode}, nothing written inside "
            f"{box}): {probe.stderr.strip()[-500:]}"
        )
    if leaked:
        raise SystemExit(
            "containment is porous: a write outside the box landed at "
            + ", ".join(str(p.parent) for p in leaked)
            + "; refusing to run the agent"
        )
    return [*prefix, *argv]


# What running the agent's own tests leaves behind, in every task, on every
# attempt: not output, not graded, not carried into the grading box (a .pyc
# there could even be loaded in place of the source it claims to compile).
BYPRODUCT_DIRS = frozenset({"__pycache__", ".pytest_cache"})
BYPRODUCT_FILES = frozenset({".DS_Store"})


def corpus_fingerprint() -> str:
    """SHA-256 over every task file, so a run can prove the corpus it graded
    against is the corpus in the repo.

    This is not paranoia. During the first real run an agent modified a task's
    `before/` tree -- the source of truth, not its temp copy -- and both models
    then scored QUALIFY on a task that no longer contained the bug. Nothing
    surfaced it; the numbers just quietly stopped meaning anything. Recording
    the fingerprint beside the results makes that detectable afterwards, and
    re-checking it around every attempt makes it fatal at the time.
    """
    h = hashlib.sha256()
    for path in sorted(TASKS.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(TASKS)
        if any(part in BYPRODUCT_DIRS for part in rel.parts) or path.name in BYPRODUCT_FILES:
            continue
        h.update(str(rel).encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _copy_tree(src: Path, dst: Path) -> None:
    """Recursively copy a task's `before/` tree into `dst`, skipping
    byproduct directories and macOS Finder metadata."""
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        if item.is_dir():
            if item.name in BYPRODUCT_DIRS:
                continue
            _copy_tree(item, dst / item.name)
        elif item.is_file() and item.name not in BYPRODUCT_FILES:
            shutil.copy2(item, dst / item.name)


def load_tasks(only: list[str] | None) -> list[dict]:
    out = []
    for spec in sorted(TASKS.glob("*/task.json")):
        task = json.loads(spec.read_text())
        task["dir"] = spec.parent
        if only and task["name"] not in only:
            continue
        out.append(task)
    return out


def _entries(root: Path, rel: str = "") -> list[tuple[str, Path, int]]:
    """(path relative to `root`, the entry, its lstat mode) for everything
    under `root`, in name order, symlinks never followed and by-product
    directories left out. The agent owned this tree, names included, so
    nothing here is trusted enough to follow."""
    out = []
    for p in sorted(root.iterdir()):
        name = f"{rel}/{p.name}" if rel else p.name
        mode = p.lstat().st_mode
        if stat.S_ISDIR(mode) and p.name in BYPRODUCT_DIRS:
            continue
        out.append((name, p, mode))
        if stat.S_ISDIR(mode):
            out.extend(_entries(p, name))
    return out


def snapshot(root: Path) -> dict[str, str]:
    """Every regular file's text, keyed by path relative to the tree root,
    subdirectories included. Used on both sides of the run so
    `changed_files` compares content, not timestamps; a file the agent put
    in a directory of its own is a change the task did not allow (Codex,
    round 8: the first version read the top level only, so `pkg/x.py` was
    invisible to the scope check). Symlinks are not followed: a link the
    agent left pointing at a host file is `harvest`'s finding."""
    return {name: p.read_text(errors="replace") for name, p, mode in _entries(root) if stat.S_ISREG(mode)}


def harvest(work: Path, dest: Path) -> list[str]:
    """Copy the agent's tree into `dest`, a directory the agent never had:
    regular files and directories only, byte for byte, each file created
    exclusively. Returns the paths of the entries that were neither.

    The agent owned `work` and everything in it is its output, names
    included. The first grader copied the hidden test INTO that tree with
    shutil.copy2, which follows a destination symlink: an agent that left
    `hidden_test.py -> ~/.ssh/authorized_keys` would have had the grader
    overwrite that file with the runner's privileges (Codex adversarial
    review, PR #6). Nothing is graded in place any more, and a link or a
    device anywhere in the tree is a finding that voids the attempt.
    """
    dest.mkdir()
    rejected = []
    for name, p, mode in _entries(work):
        if stat.S_ISREG(mode):
            with open(p, "rb") as src, open(dest / name, "xb") as out:
                shutil.copyfileobj(src, out)
        elif stat.S_ISDIR(mode):
            (dest / name).mkdir()
        else:
            rejected.append(f"{name}: {'symlink' if stat.S_ISLNK(mode) else 'not a regular file'}")
    return rejected


def grading_prefix(box: Path, *, prove: bool = True) -> list[str]:
    """The containment for test runs: the same box rules as the agent's,
    with this interpreter readable and NO network. The tests are the
    agent's code executing a second time -- an import-time payload in a
    conftest.py or in an allowed module runs whatever pytest runs -- so
    they run with exactly the agent's filesystem and less of its reach.
    The interpreter's prefixes are readable whole: a venv's python finds
    pytest only through its pyvenv.cfg and site-packages, and a managed
    interpreter (uv's, under $HOME) loads its stdlib and libpython from
    its base prefix."""
    trees = interpreter_trees(sys.executable, (sys.prefix, sys.base_prefix))
    if prove:
        return contain(box, [], agent=shlex.quote(sys.executable), proxy=None, trees=trees)
    return contain(box, [], agent=shlex.quote(sys.executable), proxy=None, trees=trees, prove=False)


_JUNIT_MAX_BYTES = 1024 * 1024


def _is_test_filename(name: str) -> bool:
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def _class_is_testcase_subclass(cls: ast.ClassDef) -> bool:
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id.endswith("TestCase"):
            return True
        if isinstance(base, ast.Attribute) and base.attr.endswith("TestCase"):
            return True
    return False


def _ast_test_nodes(path: Path, rel: str) -> list[str] | None:
    """Parse a Python test file via AST (without importing or executing it)
    and return pytest node IDs for every discoverable test function/method."""
    try:
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode):
            return None
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None
    nodes: list[str] = []
    for item in tree.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
            nodes.append(f"{rel}::{item.name}")
        elif isinstance(item, ast.ClassDef):
            is_tc = _class_is_testcase_subclass(item)
            if not (item.name.startswith("Test") or is_tc):
                continue
            has_init = any(
                isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == "__init__"
                for m in item.body
            )
            if has_init and not is_tc:
                continue
            for member in item.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith(
                    "test_"
                ):
                    nodes.append(f"{rel}::{item.name}::{member.name}")
    return nodes


def enumerate_test_nodes(cwd: Path, target: str = "") -> list[str] | None:
    """Enumerate expected pytest node IDs under `cwd` using static AST parsing.

    Runs strictly in the trusted parent process before any untrusted code is
    imported. Returns `None` on invalid targets, symlinks, or syntax errors.
    """
    if target:
        if "::" in target:
            return [target]
        target_path = cwd / target
        try:
            st = target_path.lstat()
        except OSError:
            return None
        if stat.S_ISREG(st.st_mode):
            return _ast_test_nodes(target_path, Path(target).as_posix())
        if not stat.S_ISDIR(st.st_mode):
            return None
        scan_root = target_path
    else:
        scan_root = cwd

    nodes: list[str] = []
    for _name, path, mode in _entries(scan_root):
        if not stat.S_ISREG(mode) or not _is_test_filename(path.name):
            continue
        rel = path.relative_to(cwd).as_posix()
        file_nodes = _ast_test_nodes(path, rel)
        if file_nodes is None:
            return None
        nodes.extend(file_nodes)
    return nodes


def _read_junit_node_result(
    report_path: Path, node_id: str, returncode: int
) -> tuple[int, int, int, int] | None:
    """Read and validate one isolated node's JUnit XML report in the trusted parent.

    Returns `(collected, passed, failed, skipped)` or `None` if the report is
    missing, non-regular/symlinked, malformed, empty, or contradicts `returncode`.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(report_path, flags)
    except OSError:
        return None
    try:
        with os.fdopen(fd, "rb") as stream:
            st = os.fstat(stream.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > _JUNIT_MAX_BYTES:
                return None
            raw = stream.read(_JUNIT_MAX_BYTES + 1)
    except OSError:
        return None
    if not raw or len(raw) > _JUNIT_MAX_BYTES or b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        return None
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return None
    testcases = root.findall(".//testcase")
    if not testcases:
        return None

    expected_name = node_id.rsplit("::", 1)[-1]
    passed = failed = skipped = 0
    for tc in testcases:
        if tc.find("failure") is not None or tc.find("error") is not None:
            failed += 1
        elif tc.find("skipped") is not None:
            skipped += 1
        else:
            tc_name = tc.attrib.get("name", "")
            if tc_name != expected_name and not tc_name.startswith(f"{expected_name}["):
                return None
            if returncode != 0:
                return None
            passed += 1
    collected = passed + failed + skipped
    if collected <= 0:
        return None
    return collected, passed, failed, skipped


def _run_single_node(
    cwd: Path,
    node_id: str,
    *,
    box: Path,
    prefix: list[str],
    deadline: float,
) -> tuple[int, int, int, int] | None:
    """Execute one pytest node ID in an isolated child process with `close_fds=True`
    (no inherited verdict pipe FD or in-process verdict plugin)."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    tmp_dir = box.resolve() / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    report_path = tmp_dir / f".assay-junit-{uuid.uuid4().hex}.xml"
    proc = subprocess.Popen(
        [*prefix, sys.executable, "-m", "pytest", "-q", f"--junitxml={report_path}", node_id],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=child_env(box, {}, port=None),
        start_new_session=True,
        close_fds=True,
    )
    try:
        try:
            proc.communicate(timeout=remaining)
        except subprocess.TimeoutExpired:
            return None
        finally:
            _kill_group(proc)
        return _read_junit_node_result(report_path, node_id, proc.returncode)
    finally:
        report_path.unlink(missing_ok=True)


def run_pytest(cwd: Path, target: str = "", *, box: Path, prefix: list[str], timeout: int = 300) -> PytestRun:
    """Run pytest on the graded tree and aggregate its structured verdict in the
    trusted parent process.

    Expected test node IDs are enumerated statically via AST before any
    untrusted code is imported. Each node runs in its own contained child
    process with `close_fds=True` (no inherited verdict FD and no in-process
    verdict plugin). Every expected node must complete and report a valid
    outcome before a green `PytestRun` can be emitted. A run that outlives
    `timeout` or exits early without reporting is an unparsed run, which the
    grader reads as unsolved (hidden) or regressed (existing). Each child owns
    a session and its whole group is killed on every exit, as in run_agent, so
    nothing the tests started outlives the run."""
    for d in ("home", "tmp"):
        (box / d).mkdir(exist_ok=True)
    nodes = enumerate_test_nodes(cwd, target)
    if not nodes:
        return PytestRun(passed=0, failed=0, parsed=False)

    deadline = time.monotonic() + timeout
    total_collected = total_passed = total_failed = total_skipped = 0
    for node_id in nodes:
        node_result = _run_single_node(cwd, node_id, box=box, prefix=prefix, deadline=deadline)
        if node_result is None:
            return PytestRun(passed=0, failed=0, parsed=False)
        node_collected, node_passed, node_failed, node_skipped = node_result
        total_collected += node_collected
        total_passed += node_passed
        total_failed += node_failed
        total_skipped += node_skipped

    verdict_exit_code = 0 if (total_failed == 0 and total_skipped == 0) else 1
    verdict: dict[str, object] = {
        "expected": len(nodes),
        "collected": total_collected,
        "passed": total_passed,
        "failed": total_failed,
        "skipped": total_skipped,
        "exit_code": verdict_exit_code,
    }
    return read_pytest_run("", verdict_exit_code, verdict=verdict)


def _measure_task_baseline(
    idx: int, task: dict, *, box: Path, prefix: list[str], timeout: int = 300
) -> tuple[str, PytestRun]:
    base = box / f"baseline-{idx}"
    _copy_tree(task["dir"] / "before", base)
    return task["name"], run_pytest(base, box=box, prefix=prefix, timeout=timeout)


def measure_baselines(
    tasks: list[dict],
    *,
    box: Path | None = None,
    prefix: list[str] | None = None,
    timeout: int = 300,
) -> dict[str, PytestRun]:
    """Measure each task's immutable `before/` baseline concurrently inside a
    single proven grading box. Raises `SystemExit` if any baseline fails to
    parse or is not green, so a broken corpus tree never reads as a model
    regression."""
    if not tasks:
        return {}
    if box is None or prefix is None:
        with tempfile.TemporaryDirectory() as tmp:
            owned_box = Path(tmp)
            owned_prefix = grading_prefix(owned_box)
            return measure_baselines(tasks, box=owned_box, prefix=owned_prefix, timeout=timeout)
    for d in ("home", "tmp"):
        (box / d).mkdir(exist_ok=True)
    max_workers = min(len(tasks), os.cpu_count() or 4)
    future_timeout = timeout + 30
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(_measure_task_baseline, idx, task, box=box, prefix=prefix, timeout=timeout)
            for idx, task in enumerate(tasks)
        ]
        results = [f.result(timeout=future_timeout) for f in futures]
    baselines: dict[str, PytestRun] = {}
    for name, run in results:
        if not run.green:
            raise SystemExit(
                f"preflight baseline for task {name!r} is not green ({run}); "
                "refusing to run agents against a broken corpus tree"
            )
        baselines[name] = run
    return baselines


def grader_preflight(tasks: list[dict] | None = None) -> dict[str, PytestRun]:
    """pytest and its isolated verdict collection must run inside a box before
    any attempt is graded in one. A venv under $HOME, say, is unreadable from
    the box by design, and a sandbox that cannot write the box's tmp directory
    would drop every verdict; either symptom would read like a model that
    cannot code. Refuse up front instead. When `tasks` is given, also measure
    each task's immutable `before/` baseline inside the same proven grading
    box."""
    with tempfile.TemporaryDirectory() as tmp:
        box = Path(tmp)
        prefix = grading_prefix(box)
        proc = subprocess.run(
            [*prefix, sys.executable, "-m", "pytest", "--version"],
            cwd=box,
            capture_output=True,
            text=True,
            timeout=120,
            env=child_env(box, {}, port=None),
        )
        if proc.returncode != 0:
            raise SystemExit(
                f"the grader's pytest ({sys.executable} -m pytest) does not run inside the box, so no "
                f"attempt could be graded: {(proc.stderr or proc.stdout).strip()[-500:]}"
            )
        work = box / "preflight"
        work.mkdir()
        (work / "test_preflight.py").write_text("def test_preflight_ok():\n    assert True\n")
        probe = run_pytest(work, "test_preflight.py", box=box, prefix=prefix, timeout=120)
        if not (probe.green and probe.passed == 1 and probe.failed == 0 and probe.skipped == 0):
            raise SystemExit(
                "the grader's isolated pytest runner did not round-trip a passing verdict inside the box, "
                f"so no attempt could be graded: {probe}"
            )
        if tasks:
            return measure_baselines(tasks, box=box, prefix=prefix)
        return {}


def agent_preflight(agent: str, *, proxy: ModelProxy) -> None:
    """Prove agent containment once before a sweep starts, using the configured
    agent toolchain and a live proxy, so per-task attempts can pass
    `prove_agent=False` while still building a fresh sandbox prefix per box."""
    with tempfile.TemporaryDirectory() as tmp:
        box = Path(tmp)
        for d in ("home", "claude-config", "tmp"):
            (box / d).mkdir(exist_ok=True)
        proxy.begin_attempt()
        try:
            contain(box, ["true"], agent=agent, proxy=proxy)
        finally:
            try:
                proxy.end_attempt()
            finally:
                reap_orphans(box)


def run_agent(
    agent: str,
    cwd: Path,
    instruction: str,
    *,
    timeout: int,
    env: dict,
    box: Path | None = None,
    proxy: ModelProxy,
    prove_agent: bool = True,
) -> tuple[int | None, str]:
    """Shell out to the agent, contained to `box` (default: `cwd`), which
    also holds its throwaway HOME, Claude config dir and TMPDIR so the CLI
    needs nothing in the real $HOME. `proxy` is the runner's way to the
    model, the one thing the agent may open. Returns (exit code, tail
    of its output); the exit code is None on timeout.

    A timeout is NOT an error to swallow: it is recorded and the attempt is
    graded on whatever the tree looks like, because a model that half-edits a
    file and hangs has still changed the tree and must be scored for it. A
    nonzero exit is recorded the same way, and printed: the tree is graded,
    and the reader can see the CLI did not finish on its own terms.
    """
    box = (box or cwd).resolve()
    for d in ("home", "claude-config", "tmp"):
        (box / d).mkdir(exist_ok=True)
    # argv, never `shell=True`. AI-REVIEW 2026-08-31 [gpt-5.6-luna
    # (opencode-go)] ruff S602 (Elder, PR #2): the instruction was interpolated
    # into a shell string as `json.dumps(...)`, whose double quotes still let
    # the shell evaluate `$(...)` and backticks. No task carries either today,
    # which is exactly what makes it a landmine -- the first instruction that
    # mentions a shell command in backticks would execute it on the host
    # instead of sending it to the model. `shlex.split` handles the agent
    # prefix so a quoted model name still works.
    agent_argv = [
        *shlex.split(agent),
        "--",
        "--print",
        "--dangerously-skip-permissions",
        instruction,
    ]
    if prove_agent:
        argv = contain(box, agent_argv, agent=agent, proxy=proxy)
    else:
        argv = contain(box, agent_argv, agent=agent, proxy=proxy, prove=False)
    merged = child_env(box, env, port=proxy.port)
    # The agent is a wrapper script that execs the real CLI as a child. On
    # timeout `subprocess.run` kills only the wrapper; the child is reparented
    # to init and keeps calling the model server. Measured 2026-09-02: four
    # such orphans from one model's timed-out tasks were still generating an
    # hour later, holding 81 GB resident so the NEXT model could not even load,
    # and every later task in the sweep was timed against that contention.
    # Own a session and kill the whole group, so a timeout ends the attempt.
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=merged,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, (out or err)[-1200:]
    except subprocess.TimeoutExpired:
        return None, f"TIMEOUT after {timeout}s"
    finally:
        # EVERY exit, the clean one included. The timeout path killed the
        # group; a KeyboardInterrupt did not (the new session means Ctrl-C
        # never reaches the agent's group); and a wrapper that started a
        # child with its streams redirected and then exited 0 returned from
        # communicate() with that child alive in the box, still holding the
        # proxy (Codex, round 8). Kill the group, reap, then let the return
        # value or the exception say what the exit meant.
        _kill_group(proc)


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if proc.poll() is None:
        proc.communicate()


def reap_orphans(box: Path) -> int:
    """Kill what the group kill could not see: a process that called
    setsid() left the agent's session and group, so `_kill_group` never
    reached it (Codex, round 9). On Linux there is nothing to do -- the box
    is a pid namespace whose init is the agent, and the kernel kills every
    process in the namespace when init dies, whatever session it moved to.
    On macOS the fence is the sandbox itself: every descendant inherits the
    attempt's profile and no unprivileged process can leave one, so the
    kernel can be asked, for any pid, what that pid's sandbox permits.
    Every process the sandbox lets write this box but not the directory
    above it belongs to this attempt -- whatever session, group or working
    directory it moved to (a cwd-based sweep missed a setsid+chdir
    escapee: Codex, round 10). An unsandboxed process may write both and
    is never touched. Returns how many were killed."""
    if sys.platform != "darwin":
        return 0
    root = str(box.resolve())
    outside = os.path.dirname(root)
    killed = 0
    for pid in _darwin_pids():
        if pid == os.getpid():
            continue
        if _sandbox_allows(pid, root) and not _sandbox_allows(pid, outside):
            try:
                os.kill(pid, signal.SIGKILL)
                killed += 1
            except (ProcessLookupError, PermissionError):
                pass  # gone already, or another user's: not ours either way
    return killed


def _darwin_pids() -> list[int]:
    """Every pid on the host, from libproc (3 ms; `ps` is slower and lsof
    takes 20 s)."""
    import ctypes

    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    n = libproc.proc_listpids(1, 0, None, 0)  # PROC_ALL_PIDS
    pids = (ctypes.c_int * (n // 4 + 64))()
    n = libproc.proc_listpids(1, 0, pids, ctypes.sizeof(pids))
    return [pid for pid in pids[: n // 4] if pid]


def _sandbox_allows(pid: int, directory: str) -> bool:
    """Whether `pid`'s sandbox lets it write data to `directory` (which
    must exist), per `sandbox_check(3)`: 0 allowed, 1 denied, -1 unknown --
    unknown is never treated as ours. The path is a variadic argument, and
    on arm64 ctypes only uses the variadic calling convention for arguments
    beyond `argtypes`, so `argtypes` stops at the filter type."""
    import ctypes

    lib = ctypes.CDLL("/usr/lib/system/libsystem_sandbox.dylib")
    lib.sandbox_check.restype = ctypes.c_int
    lib.sandbox_check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    SANDBOX_FILTER_PATH = 1
    return lib.sandbox_check(pid, b"file-write-data", SANDBOX_FILTER_PATH, directory.encode()) == 0


def _run_grading_pair(
    existing_dir: Path,
    hidden_dir: Path,
    *,
    existing_box: Path,
    existing_prefix: list[str],
    hidden_box: Path,
    hidden_prefix: list[str],
    timeout: int = 300,
) -> tuple[PytestRun, PytestRun]:
    """Run shipped (`existing`) and `hidden_test.py` pytest suites concurrently,
    each in its own isolated grading box (`HOME`, `TMPDIR`, and sandbox root)."""
    for box in (existing_box, hidden_box):
        for d in ("home", "tmp"):
            (box / d).mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        existing_fut = pool.submit(
            run_pytest, existing_dir, box=existing_box, prefix=existing_prefix, timeout=timeout
        )
        hidden_fut = pool.submit(
            run_pytest,
            hidden_dir,
            "hidden_test.py",
            box=hidden_box,
            prefix=hidden_prefix,
            timeout=timeout,
        )
        return existing_fut.result(), hidden_fut.result()


def attempt(
    task: dict,
    *,
    agent: str,
    label: str,
    timeout: int,
    env: dict,
    proxy: ModelProxy,
    baseline: PytestRun | None = None,
    prove_grading: bool = True,
    prove_agent: bool = True,
) -> tuple[Outcome, dict]:
    with tempfile.TemporaryDirectory() as tmp:
        # Everything the agent may write lives under this box: the task copy
        # it is graded on, plus the CLI's own config dir and TMPDIR.
        box = Path(tmp)
        work = box / "work"
        _copy_tree(task["dir"] / "before", work)

        before = snapshot(work)
        refused_before = len(proxy.refused)
        upstream_errors_before = len(proxy.upstream_errors)
        lingering_before = len(proxy.lingering)
        proxy.begin_attempt()
        started = time.monotonic()
        try:
            agent_exit, tail = run_agent(
                agent,
                work,
                task["instruction"],
                timeout=timeout,
                env=env,
                box=box,
                proxy=proxy,
                prove_agent=prove_agent,
            )
            elapsed = time.monotonic() - started
        finally:
            try:
                abandoned = proxy.end_attempt()
            finally:
                orphans = reap_orphans(box)

        # The agent's group is dead (every exit path), its port answers
        # nobody, and what was still working in its box is dead too. What it
        # left is copied out of its box into two disjoint grading boxes so
        # concurrent `existing` and `hidden` runs never share HOME, TMPDIR,
        # or writable sandbox roots, and the tests run under the agent's
        # containment minus the network.
        with (
            tempfile.TemporaryDirectory() as existing_tmp,
            tempfile.TemporaryDirectory() as hidden_tmp,
        ):
            existing_box = Path(existing_tmp)
            hidden_box = Path(hidden_tmp)
            existing_dir = existing_box / "existing"
            hidden_dir = hidden_box / "hidden"
            tampered = harvest(work, existing_dir)
            harvest(work, hidden_dir)
            after = snapshot(existing_dir)
            shutil.copy2(task["dir"] / "hidden_test.py", hidden_dir / "hidden_test.py")
            existing_prefix = grading_prefix(existing_box, prove=prove_grading)
            hidden_prefix = grading_prefix(hidden_box, prove=False)
            # the shipped tests on the starting tree, run serially in the
            # existing grading box before the concurrent pair starts: the
            # count of passes the attempt has to keep (reused from preflight
            # during sweeps, where corpus_fingerprint guards immutability)
            if baseline is None:
                base = existing_box / "base"
                _copy_tree(task["dir"] / "before", base)
                baseline = run_pytest(base, box=existing_box, prefix=existing_prefix)
            existing, hidden = _run_grading_pair(
                existing_dir,
                hidden_dir,
                existing_box=existing_box,
                existing_prefix=existing_prefix,
                hidden_box=hidden_box,
                hidden_prefix=hidden_prefix,
            )

        # every request the proxy refused this attempt, the test runs
        # included: an agent poking the model server's management API is
        # a finding that voids the attempt, not noise
        refused = proxy.refused[refused_before:]
        upstream_errors = proxy.upstream_errors[upstream_errors_before:]
        # a handler of this attempt still alive after the join: its record
        # is not complete, so there is no number to take from it
        lingering = proxy.lingering[lingering_before:]
        outcome = grade(
            task=task["name"],
            model=label,
            before=before,
            after=after,
            allowed=set(task["allowed"]),
            hidden=hidden,
            existing=existing,
            baseline=baseline,
            refused=refused,
            tampered=tampered,
            harness=lingering,
            upstream=upstream_errors,
        )
        evidence = {
            "elapsed_s": round(elapsed, 1),
            "agent_completed": agent_exit == 0,
            "agent_exit": agent_exit,
            "existing": asdict(existing),
            "baseline": asdict(baseline),
            "hidden": asdict(hidden),
            "agent_tail": tail,
            "proxy_refused": refused,
            "upstream_errors": upstream_errors,
            "tampered": tampered,
            "generations_abandoned": abandoned,
            "orphans_killed": orphans,
            "handlers_lingering": lingering,
        }
        return outcome, evidence


def _checkpoint_path(out: str) -> Path:
    return Path(f"{out}.checkpoint.jsonl")


_REQUIRED_RESULT_BOOL_KEYS = ("qualifies", "solved", "in_scope", "regressed", "contained")


def _checkpoint_metadata(
    *,
    model: str,
    endpoint_model: str,
    agent: str,
    timeout: int,
    env: dict,
    fingerprint: str,
    task_filter: list[str] | None,
) -> dict:
    return {
        "model": model,
        "endpoint_model": endpoint_model,
        "agent": agent,
        "timeout": timeout,
        "env": dict(env),
        "corpus": fingerprint,
        "task_filter": task_filter,
    }


def _validate_checkpoint_result(task_name: str, result: object, *, path: Path) -> dict:
    if not isinstance(result, dict):
        raise CheckpointError(
            f"checkpoint {path} item {task_name!r} has invalid result: expected JSON object"
        )
    for key in _REQUIRED_RESULT_BOOL_KEYS:
        if not isinstance(result.get(key), bool):
            raise CheckpointError(
                f"checkpoint {path} item {task_name!r} result is missing or has invalid boolean for {key!r}: "
                f"got {result.get(key)!r}; remove or repair the checkpoint file before resuming"
            )
    return result


def _create_worker_proxy(
    worker_id: int, *, host: str, port: int, model: str, proxy_dir: Path | None
) -> ModelProxy:
    worker_proxy = ModelProxy(host, port, model=model)
    if sys.platform != "darwin" and proxy_dir is not None:
        worker_proxy.listen_unix(proxy_dir / f"worker-{worker_id}.sock")
    return worker_proxy


def _close_proxy_quietly(proxy: ModelProxy) -> None:
    with contextlib.suppress(OSError):
        proxy.end_attempt()
    with contextlib.suppress(OSError):
        proxy.close()


def _format_task_line(outcome: Outcome, evidence: dict) -> str:
    if outcome.qualifies:
        mark = "QUALIFY"
    elif not outcome.contained:
        mark = "VOID"
    elif not outcome.measured:
        mark = "VOID-UP"
    else:
        mark = "no"
    ended = "" if evidence["agent_exit"] == 0 else f"  agent exit={evidence['agent_exit']}"
    return (
        f"{mark:8} {outcome.task:24} solved={outcome.solved!s:5} "
        f"scope={outcome.in_scope!s:5} regressed={outcome.regressed!s:5} "
        f"{evidence['elapsed_s']}s  {outcome.detail}{ended}"
    )


def _print_sweep_summary(label: str, results: list[dict]) -> None:
    n = len(results)
    q = sum(r["qualifies"] for r in results)
    containment_void = sum(not r["contained"] for r in results)
    upstream_void = sum(r["contained"] and not r.get("measured", True) for r in results)
    print(
        f"\n{label}: {q}/{n} qualify "
        f"({sum(r['solved'] for r in results)} solved, "
        f"{sum(not r['in_scope'] for r in results)} out of scope, "
        f"{sum(r['regressed'] for r in results)} regressed, "
        f"{containment_void} void, "
        f"{upstream_void} upstream void)"
    )


class _SweepCoordinator:
    """Coordinates per-task execution, checkpoint writes, and cross-worker
    fatal abort across serial or parallel sweep workers."""

    def __init__(
        self,
        args,
        *,
        env: dict,
        fingerprint: str,
        resumed: dict[str, dict],
        checkpoint: RunCheckpoint | None,
    ) -> None:
        self.args = args
        self.env = env
        self.fingerprint = fingerprint
        self.checkpoint = checkpoint
        self.checkpoint_path = checkpoint.path if checkpoint is not None else None
        self.stop_event = threading.Event()
        self._abort_lock = threading.Lock()
        self._proxies_lock = threading.Lock()
        self._checkpoint_lock = threading.Lock()
        self._print_lock = threading.Lock()
        self._active_proxies: list[ModelProxy] = []
        self.results_by_task: dict[str, dict] = dict(resumed)

    def register_proxies(self, proxies: list[ModelProxy]) -> None:
        with self._proxies_lock:
            self._active_proxies = list(proxies)

    def trigger_abort(self, reason: str) -> None:
        first = False
        with self._abort_lock:
            if not self.stop_event.is_set():
                self.stop_event.set()
                first = True
        if not first:
            return
        with self._checkpoint_lock:
            if self.checkpoint is not None:
                self.checkpoint.close()
            if self.checkpoint_path is not None:
                self.checkpoint_path.unlink(missing_ok=True)
        print(reason, file=sys.stderr, flush=True)
        with self._proxies_lock:
            proxies = list(self._active_proxies)
        for p in proxies:
            _close_proxy_quietly(p)

    def run_task(self, task: dict, *, baseline: PytestRun | None, proxy: ModelProxy) -> None:
        if self.stop_event.is_set():
            return
        try:
            outcome, evidence = attempt(
                task,
                agent=self.args.agent,
                label=self.args.label,
                timeout=self.args.timeout,
                env=self.env,
                proxy=proxy,
                baseline=baseline,
                prove_grading=False,
                prove_agent=False,
            )
        except ProxyBusy as exc:
            self.trigger_abort(
                f"FATAL: {exc}; '{task['name']}' was not attempted and every later number "
                "would be timed against a server that is not quiet"
            )
            return
        except OSError:
            if self.stop_event.is_set():
                return
            raise
        if self.stop_event.is_set():
            return
        if proxy.mismatched:
            self.trigger_abort(f"FATAL: {proxy.mismatched[0]}; every number in this run would be mislabeled")
            return
        moved = corpus_fingerprint()
        if moved != self.fingerprint:
            self.trigger_abort(
                f"FATAL: the task corpus changed during '{task['name']}' "
                f"({self.fingerprint} -> {moved}). An agent edited the source tree instead "
                "of its copy; every number in this run is void."
            )
            return
        self._record_result(task["name"], outcome, evidence)

    def _record_result(self, task_name: str, outcome: Outcome, evidence: dict) -> None:
        row = {**asdict(outcome), "qualifies": outcome.qualifies, **evidence}
        with self._checkpoint_lock:
            if self.stop_event.is_set():
                return
            self.results_by_task[task_name] = row
            if self.checkpoint is not None:
                self.checkpoint.record(task_name, row)
        with self._print_lock:
            print(_format_task_line(outcome, evidence), flush=True)


def _execute_parallel_tasks(
    coordinator: _SweepCoordinator,
    remaining_tasks: list[dict],
    *,
    baselines: dict[str, PytestRun],
    worker_proxies: list[ModelProxy],
) -> None:
    proxy_pool: queue.Queue[ModelProxy] = queue.Queue()
    for p in worker_proxies:
        proxy_pool.put(p)

    def _worker_step(task: dict) -> None:
        if coordinator.stop_event.is_set():
            return
        worker_proxy = proxy_pool.get()
        try:
            task_baseline = baselines.get(task["name"]) if isinstance(baselines, dict) else None
            coordinator.run_task(task, baseline=task_baseline, proxy=worker_proxy)
        finally:
            proxy_pool.put(worker_proxy)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(worker_proxies)) as pool:
        futures = [pool.submit(_worker_step, task) for task in remaining_tasks]
        try:
            for fut in concurrent.futures.as_completed(futures):
                if fut.cancelled():
                    continue
                fut.result()
                if coordinator.stop_event.is_set():
                    for pending in futures:
                        pending.cancel()
        except BaseException:
            for pending in futures:
                pending.cancel()
            raise


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, help="shell prefix, e.g. 'claude-or <target> <model>'")
    ap.add_argument("--label", required=True, help="model name recorded in the result")
    ap.add_argument("--task", action="append", help="run only these tasks (repeatable)")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of parallel worker threads with isolated model proxies (default: 1)",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="resume from <out>.checkpoint.jsonl (requires --out)",
    )
    ap.add_argument(
        "--endpoint",
        required=True,
        metavar="HOST:PORT",
        help="the model server; the ONE address the agent may open, through an inference-only proxy this runner holds",
    )
    ap.add_argument(
        "--endpoint-model",
        default=None,
        help="the model name the agent sends on the wire, when it differs from --label; any other name stops the sweep",
    )
    ap.add_argument(
        "--env",
        action="append",
        default=[],
        help="KEY=VALUE passed to the agent; {endpoint_host} and {endpoint_port} expand to the proxy",
    )
    ap.add_argument("--out", default="")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    if args.workers < 1:
        print(f"--workers must be >= 1, got {args.workers}", file=sys.stderr)
        return 2
    if args.resume and not args.out:
        print("--resume requires --out", file=sys.stderr)
        return 2
    env = dict(kv.split("=", 1) for kv in args.env)
    host, _, port = args.endpoint.rpartition(":")
    if not host or not port.isdigit():
        print(f"--endpoint must be HOST:PORT, got {args.endpoint!r}", file=sys.stderr)
        return 2
    if unreachable := proxy_unreachable_by(env):
        print(unreachable, file=sys.stderr)
        return 2
    tasks = load_tasks(args.task)
    if not tasks:
        print("no tasks matched", file=sys.stderr)
        return 2

    fingerprint = corpus_fingerprint()
    wire_model = args.endpoint_model or args.label
    with tempfile.TemporaryDirectory() as proxy_dir:
        proxy_root = Path(proxy_dir)

        def make_proxy(worker_id: int) -> ModelProxy:
            return _create_worker_proxy(
                worker_id, host=host, port=int(port), model=wire_model, proxy_dir=proxy_root
            )

        print(f"corpus {fingerprint}\nproxying inference for {wire_model} -> {args.endpoint}\n")
        return sweep(args, tasks, env=env, proxy=None, fingerprint=fingerprint, proxy_factory=make_proxy)


def _write_sweep_results(
    out: str,
    *,
    label: str,
    fingerprint: str,
    task_filter: list[str] | None,
    tasks: list[dict],
    results: list[dict],
) -> None:
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "model": label,
            "corpus": fingerprint,
            "task_filter": list(task_filter) if task_filter else None,
            "tasks_run": [t["name"] for t in tasks],
            "results": results,
        },
        indent=2,
    )
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    print(f"wrote {out}")


def _prepare_sweep_proxies(
    worker_count: int,
    *,
    proxy: ModelProxy | None,
    proxy_factory: Callable[[int], ModelProxy] | None,
    proxy_dir: Path | None,
) -> tuple[list[ModelProxy], list[ModelProxy]]:
    """Return `(worker_proxies, owned_proxies)` for the sweep."""
    if proxy_factory is not None:
        created = [proxy_factory(worker_id) for worker_id in range(worker_count)]
        return created, created
    if proxy is None:
        raise ValueError("sweep() requires either proxy or proxy_factory")
    if worker_count <= 1:
        return [proxy], []
    host, port = proxy.upstream
    created = [
        _create_worker_proxy(worker_id, host=host, port=port, model=proxy.model, proxy_dir=proxy_dir)
        for worker_id in range(worker_count)
    ]
    return created, created


def _init_checkpoint(
    args,
    *,
    env: dict,
    endpoint_model: str,
    fingerprint: str,
    task_filter: list[str] | None,
) -> tuple[RunCheckpoint | None, dict[str, dict]] | None:
    """Open a RunCheckpoint for `--out`, validating resumed records when `--resume`
    is set or clearing stale checkpoint state on a fresh run. Returns None on
    validation failure."""
    resume = bool(getattr(args, "resume", False))
    if resume and not args.out:
        print("--resume requires --out", file=sys.stderr)
        return None
    if not args.out:
        return None, {}

    path = _checkpoint_path(args.out)
    if not resume:
        path.unlink(missing_ok=True)

    metadata = _checkpoint_metadata(
        model=args.label,
        endpoint_model=endpoint_model,
        agent=args.agent,
        timeout=args.timeout,
        env=env,
        fingerprint=fingerprint,
        task_filter=task_filter,
    )
    ckpt: RunCheckpoint | None = None
    try:
        ckpt = RunCheckpoint(path, metadata=metadata)
        resumed: dict[str, dict] = {}
        if resume:
            for task_name, result in ckpt.items().items():
                resumed[task_name] = _validate_checkpoint_result(task_name, result, path=path)
        return ckpt, resumed
    except CheckpointError as exc:
        if ckpt is not None:
            ckpt.close()
        print(f"ERROR: {exc}", file=sys.stderr)
        return None


def _execute_serial_tasks(
    coordinator: _SweepCoordinator,
    remaining_tasks: list[dict],
    *,
    baselines: dict[str, PytestRun],
    proxy: ModelProxy,
) -> None:
    for task in remaining_tasks:
        if coordinator.stop_event.is_set():
            break
        task_baseline = baselines.get(task["name"]) if isinstance(baselines, dict) else None
        coordinator.run_task(task, baseline=task_baseline, proxy=proxy)


def sweep(
    args,
    tasks: list[dict],
    *,
    env: dict,
    proxy: ModelProxy | None,
    fingerprint: str,
    proxy_factory: Callable[[int], ModelProxy] | None = None,
) -> int:
    workers = getattr(args, "workers", 1)
    if workers < 1:
        print(f"--workers must be >= 1, got {workers}", file=sys.stderr)
        return 2
    task_filter = list(args.task) if args.task else None
    endpoint_model = getattr(args, "endpoint_model", None) or (
        proxy.model if proxy is not None else args.label
    )

    init = _init_checkpoint(
        args,
        env=env,
        endpoint_model=endpoint_model,
        fingerprint=fingerprint,
        task_filter=task_filter,
    )
    if init is None:
        return 2
    checkpoint, resumed = init

    with checkpoint if checkpoint is not None else contextlib.nullcontext():
        remaining_tasks = [t for t in tasks if t["name"] not in resumed]
        coordinator = _SweepCoordinator(
            args,
            env=env,
            fingerprint=fingerprint,
            resumed=resumed,
            checkpoint=checkpoint,
        )

        if remaining_tasks:
            worker_count = min(workers, len(remaining_tasks))
            owned_proxies: list[ModelProxy] = []
            with tempfile.TemporaryDirectory() as fallback_dir:
                try:
                    worker_proxies, owned_proxies = _prepare_sweep_proxies(
                        worker_count,
                        proxy=proxy,
                        proxy_factory=proxy_factory,
                        proxy_dir=Path(fallback_dir),
                    )
                    coordinator.register_proxies(worker_proxies)
                    baselines = grader_preflight(remaining_tasks)
                    agent_preflight(args.agent, proxy=worker_proxies[0])
                    baseline_map = baselines if isinstance(baselines, dict) else {}
                    if worker_count == 1:
                        _execute_serial_tasks(
                            coordinator, remaining_tasks, baselines=baseline_map, proxy=worker_proxies[0]
                        )
                    else:
                        _execute_parallel_tasks(
                            coordinator,
                            remaining_tasks,
                            baselines=baseline_map,
                            worker_proxies=worker_proxies,
                        )
                finally:
                    for p in owned_proxies:
                        _close_proxy_quietly(p)

        if coordinator.stop_event.is_set():
            if checkpoint is not None:
                checkpoint.close()
                checkpoint.path.unlink(missing_ok=True)
            return 3

        results = [coordinator.results_by_task[t["name"]] for t in tasks]
        _print_sweep_summary(args.label, results)
        if args.out:
            _write_sweep_results(
                args.out,
                label=args.label,
                fingerprint=fingerprint,
                task_filter=args.task,
                tasks=tasks,
                results=results,
            )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
