"""Inference-only HTTP proxy and request/model validation for agentic_coding."""

from __future__ import annotations

import json
import re
import select
import socket
import sys
import threading
from pathlib import Path

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from provenance import (  # noqa: E402
    DecodingConfig,
    apply_openai_decoding,
    degrade_decoding_config,
    detect_unsupported_decoding_params,
)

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
_GENERATION_REQUESTS = frozenset(
    {
        ("POST", "/v1/messages"),
        ("POST", "/v1/chat/completions"),
    }
)
_FALLBACK_STATUS_CODES = frozenset({400, 422})
_MAX_ERROR_BODY = 64 * 1024
_MAX_DECODING_ATTEMPTS = 3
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

_HEADER_NAME_RE = re.compile(rb"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_HOP_BY_HOP_HEADERS = frozenset({b"connection", b"keep-alive", b"proxy-connection", b"te", b"trailer"})
_FORBIDDEN_HEADERS = frozenset({b"transfer-encoding", b"upgrade"})


class ProxyBusy(RuntimeError):
    """A handler from the last attempt is still alive when the next one
    wants to begin; the server is not quiet, so the number is not taken."""


def _read_request_head(client: socket.socket) -> tuple[bytes, bytes] | None:
    """Read HTTP request head bytes up to `\\r\\n\\r\\n`, returning `(head, rest)`
    or `None` on EOF or oversize head."""
    head = b""
    while b"\r\n\r\n" not in head:
        chunk = client.recv(65536)
        if not chunk or len(head) + len(chunk) > MAX_HEAD:
            return None
        head += chunk
    raw_head, _, rest = head.partition(b"\r\n\r\n")
    return raw_head, rest


def _read_request_body(client: socket.socket, rest: bytes, length: int) -> bytearray | None:
    """Read exactly `length` bytes of body into a `bytearray`, returning `None`
    if the client disconnects early."""
    body = bytearray(rest[:length])
    while len(body) < length:
        chunk = client.recv(min(65536, length - len(body)))
        if not chunk:
            return None
        body.extend(chunk)
    return body


def _parse_response_status(raw_head: bytes) -> int | None:
    """Extract the 3-digit HTTP status code from a response head, or None."""
    status_line = raw_head.split(b"\r\n", 1)[0]
    parts = status_line.split(b" ", 2)
    if len(parts) < 2 or not parts[0].startswith(b"HTTP/"):
        return None
    if len(parts[1]) == 3 and parts[1].isdigit():
        return int(parts[1])
    return None


def _read_upstream_head(upstream: socket.socket) -> tuple[bytes, bool]:
    """Read upstream HTTP response bytes until `\\r\\n\\r\\n`, EOF, or MAX_HEAD."""
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = upstream.recv(65536)
        if not chunk:
            return buf, False
        buf += chunk
        if len(buf) > MAX_HEAD:
            return buf, b"\r\n\r\n" in buf
    return buf, True


def _read_error_tail(upstream: socket.socket, initial: bytes) -> bytes:
    """Read the rest of a short HTTP 400/422 error body up to _MAX_ERROR_BODY."""
    body = bytearray(initial)
    while len(body) < _MAX_ERROR_BODY:
        chunk = upstream.recv(min(65536, _MAX_ERROR_BODY - len(body)))
        if not chunk:
            break
        body.extend(chunk)
    return bytes(body)


def _is_generation_request(request_line: bytes) -> bool:
    """Return True when the HTTP request line targets a text-generation endpoint."""
    parts = request_line.split(b" ")
    if len(parts) < 2:
        return False
    method = parts[0].decode(errors="replace")
    path = parts[1].decode(errors="replace").partition("?")[0]
    return (method, path) in _GENERATION_REQUESTS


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

    def __init__(
        self,
        host: str,
        port: int,
        *,
        model: str,
        decoding: DecodingConfig | None = None,
    ) -> None:
        self.upstream = (host, port)
        self.model = model
        self._decoding: DecodingConfig | None = decoding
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

    @property
    def decoding(self) -> DecodingConfig | None:
        """Return the current effective decoding configuration for proxied calls."""
        with self._lock:
            return self._decoding

    def _degrade_decoding(self, status_code: int, body_text: str) -> bool:
        """Degrade active decoding settings when upstream rejects seed or temperature."""
        rejected = detect_unsupported_decoding_params(status_code, body_text)
        if not rejected:
            return False
        with self._lock:
            current = self._decoding
            if current is None:
                return False
            active = {
                name
                for name in rejected
                if (name == "seed" and current.seed_applied)
                or (name == "temperature" and current.temperature_applied)
            }
            if not active:
                return False
            summary = f"HTTP {status_code}: {body_text[:200]}"
            self._decoding = degrade_decoding_config(current, unsupported_params=active, reason=summary)
            return True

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

    def _read_and_validate_request(
        self, client: socket.socket
    ) -> tuple[bytes, bytes, dict[str, object] | None, bool] | None:
        """Read and validate one HTTP request from `client`.

        Returns `(request_line, headers, checked_model, is_generation)` ready
        to send upstream, or `None` if the request was incomplete or refused.
        """
        head_parts = _read_request_head(client)
        if head_parts is None:
            return None
        head, rest = head_parts
        checked = check_request(head, model=self.model)
        if isinstance(checked, str):
            self._refuse(client, checked, mismatch=False)
            return None
        request_line, headers, length = checked
        if length > MAX_BODY:
            self._refuse(client, f"body of {length} bytes exceeds {MAX_BODY}")
            return None
        body = _read_request_body(client, rest, length)
        if body is None:
            return None
        checked_model = check_model(body, model=self.model)
        if isinstance(checked_model, str):
            self._refuse(client, checked_model, mismatch=True)
            return None
        return request_line, headers, checked_model, _is_generation_request(request_line)

    def _open_upstream(self, client: socket.socket, attempt: int) -> socket.socket | None:
        """Open and register an upstream TCP connection for `attempt`."""
        with self._lock:
            if not self._current(attempt):
                return None
        try:
            upstream = socket.create_connection(self.upstream, timeout=30)
        except OSError as exc:
            self._bad_gateway(client, attempt, f"the model endpoint refused the connection: {exc}")
            return None
        with self._lock:
            # the attempt may have closed during the connect, and
            # the next one begun: the request is then never written,
            # and the server sees a connection with nothing on it
            if not self._current(attempt):
                upstream.close()
                return None
            self._live.add(upstream)
        return upstream

    def _forward_to_upstream(
        self,
        client: socket.socket,
        attempt: int,
        request_line: bytes,
        headers: bytes,
        forward_body: bytes,
    ) -> None:
        """Open an upstream connection for `attempt`, send the validated request,
        and relay the response back to `client`."""
        upstream = self._open_upstream(client, attempt)
        if upstream is None:
            return
        with upstream:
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

    def _forward_generation_once(
        self,
        client: socket.socket,
        attempt: int,
        request_line: bytes,
        headers: bytes,
        body_obj: dict[str, object],
        decoding: DecodingConfig,
    ) -> bool:
        """Send one decoding-pinned generation request; return True to retry after fallback."""
        pinned = apply_openai_decoding(body_obj, decoding)
        forward_body = json.dumps(pinned, separators=(",", ":")).encode("utf-8")
        pinned_headers = _replace_content_length(headers, len(forward_body))
        upstream = self._open_upstream(client, attempt)
        if upstream is None:
            return False
        with upstream:
            try:
                upstream.settimeout(None)
                upstream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                client.settimeout(None)
                upstream.sendall(request_line + b"\r\n" + pinned_headers + b"\r\n\r\n")
                upstream.sendall(forward_body)
                buf, has_sep = _read_upstream_head(upstream)
                raw_head, _, remainder = buf.partition(b"\r\n\r\n")
                status = _parse_response_status(raw_head) if has_sep else None
                if status in _FALLBACK_STATUS_CODES:
                    err_body = _read_error_tail(upstream, remainder)
                    if self._degrade_decoding(status, err_body.decode("utf-8", errors="replace")):
                        return True
                    client.sendall(raw_head + b"\r\n\r\n" + err_body)
                    return False
                if buf:
                    client.sendall(buf)
                if has_sep:
                    _relay(upstream, client)
                return False
            finally:
                with self._lock:
                    self._live.discard(upstream)

    def _handle(self, client: socket.socket, attempt: int) -> None:
        try:
            client.settimeout(120)
            validated = self._read_and_validate_request(client)
            if validated is None:
                return
            request_line, headers, checked_model, is_generation = validated
            if is_generation and checked_model is not None and self.decoding is not None:
                for _ in range(_MAX_DECODING_ATTEMPTS):
                    current = self.decoding
                    if current is None or not self._forward_generation_once(
                        client, attempt, request_line, headers, checked_model, current
                    ):
                        break
                return
            if checked_model is not None:
                forward_body = json.dumps(checked_model, separators=(",", ":")).encode("utf-8")
                headers = _replace_content_length(headers, len(forward_body))
            else:
                forward_body = b""
            self._forward_to_upstream(client, attempt, request_line, headers, forward_body)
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


def _validate_request_line(line: bytes) -> str | tuple[str, str]:
    """Validate an HTTP/1.x request line against `ALLOWED_REQUESTS`.

    Returns `(method, path)` on success or a refusal reason string.
    """
    parts = line.split(b" ")
    if len(parts) != 3 or parts[2] not in (b"HTTP/1.1", b"HTTP/1.0"):
        return f"not an HTTP/1 request line: {line[:80]!r}"
    method, target = parts[0].decode(errors="replace"), parts[1].decode(errors="replace")
    path = target.partition("?")[0]
    if (method, path) not in ALLOWED_REQUESTS:
        return f"{method} {path} is not an inference request"
    return method, path


def _parse_content_length(value: bytes, *, method: str, seen_content_length: bool) -> int | str:
    """Validate a single Content-Length header value."""
    if seen_content_length:
        return "duplicate Content-Length header"
    if not (value.isascii() and value.isdigit()):
        return f"unreadable Content-Length {value[:40]!r}"
    length = int(value)
    if method == "HEAD" and length > 0:
        return f"non-zero Content-Length {length} is not allowed on HEAD"
    return length


def _parse_header_line(
    line: bytes, *, method: str, seen_content_length: bool
) -> tuple[tuple[bytes, bytes] | None, int | None] | str:
    """Validate one HTTP header line.

    Returns `(header_pair_or_none, content_length_or_none)` on success, or an
    error string if the header is malformed or forbidden.
    """
    if not line or line[:1] in (b" ", b"\t") or b":" not in line:
        return f"malformed header line: {line[:80]!r}"
    raw_name, _, raw_value = line.partition(b":")
    if not _HEADER_NAME_RE.fullmatch(raw_name):
        return f"invalid header name: {raw_name[:80]!r}"
    value = raw_value.strip(b" \t")
    name = raw_name.lower()
    if name in _FORBIDDEN_HEADERS:
        return f"{name.decode()} is not allowed on an inference request"
    if name in _HOP_BY_HOP_HEADERS:
        return None, None
    if name == b"content-length":
        parsed_len = _parse_content_length(value, method=method, seen_content_length=seen_content_length)
        if isinstance(parsed_len, str):
            return parsed_len
        return (raw_name, value), parsed_len
    return (raw_name, value), None


def check_request(head: bytes, *, model: str) -> tuple[bytes, bytes, int] | str:
    """(request line, headers to forward, body length), or the reason this
    request does not go upstream. Hop-by-hop headers are dropped and the
    connection is closed after one request, so nothing can be smuggled
    behind an allowed one."""
    lines = head.split(b"\r\n")
    for line in lines:
        if b"\r" in line or b"\n" in line or b"\x00" in line:
            return f"invalid control byte in request head: {line[:80]!r}"
    req_line = _validate_request_line(lines[0])
    if isinstance(req_line, str):
        return req_line
    method, _path = req_line
    keep: list[tuple[bytes, bytes]] = []
    length = 0
    seen_content_length = False
    for line in lines[1:]:
        parsed = _parse_header_line(line, method=method, seen_content_length=seen_content_length)
        if isinstance(parsed, str):
            return parsed
        header_pair, parsed_len = parsed
        if parsed_len is not None:
            seen_content_length = True
            length = parsed_len
        if header_pair is not None:
            keep.append(header_pair)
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
