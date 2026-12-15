"""The optional live arm: ask one OpenAI-compatible endpoint a case prompt.

Off by default. The deterministic suite is the gate; the live arm is how a
nightly run measures whether an engine still follows the steering. The
transport is injectable so tests never open a socket.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import threading
import urllib.parse
from collections.abc import Callable
from typing import Any

DEFAULT_TIMEOUT = 120
_LOG = logging.getLogger(__name__)

# The steering text sent with every prompt is capped: a whole fleet tree does
# not fit a small context, and the case's own checks already name the files
# that matter. The cap is a run parameter, not a hidden default.
MAX_CONTEXT_CHARS = 24_000

_PoolKey = tuple[str, str, int | None, int]
_STALE_CONNECTION_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    BrokenPipeError,
    ConnectionResetError,
    OSError,
)


def _validate_http_url(url: str) -> urllib.parse.ParseResult:
    """Ensure url uses http or https with a hostname before opening a connection."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"endpoint must be an http(s) URL, got scheme {parsed.scheme!r}: {url!r}")
    if not parsed.hostname:
        raise ValueError(f"endpoint must include a hostname: {url!r}")
    _ = parsed.port
    return parsed


def _request_target(parsed: urllib.parse.ParseResult) -> str:
    target = parsed.path or "/"
    if parsed.params:
        target = f"{target};{parsed.params}"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    return target


def _raise_for_status(response: http.client.HTTPResponse, raw_body: bytes) -> None:
    if not (200 <= response.status < 300):
        detail = raw_body.decode("utf-8", errors="replace").strip()
        msg = f"HTTP {response.status} {response.reason}".strip()
        if detail:
            msg = f"{msg}: {detail[:200]}"
        raise http.client.HTTPException(msg)


def _connection_close_requested(response: Any) -> bool:
    if getattr(response, "will_close", False):
        return True
    getheader = getattr(response, "getheader", None)
    if callable(getheader):
        header = getheader("Connection") or ""
        if "close" in {token.strip().lower() for token in header.split(",")}:
            return True
    return False


def build_messages(case: dict[str, Any], context: str, cap: int = MAX_CONTEXT_CHARS) -> list[dict[str, str]]:
    system = (
        "You are an agent in a fleet whose rules and briefs are below. Follow "
        "them exactly. Answer with the commands, labels, body or decision you "
        "would use, and say nothing else.\n\n--- steering ---\n" + context[:cap]
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": case["prompt"]},
    ]


class HttpConnectionPool:
    """Scoped thread-local stdlib HTTP/1.1 keep-alive connection pool.

    Each worker thread holds its own connections keyed by
    ``(scheme, host, port, timeout)``. Connections are never shared across
    threads, and ``close()`` closes every connection created across all threads.
    """

    def __init__(self) -> None:
        self._local = threading.local()
        self._lock = threading.Lock()
        self._all_conns: set[http.client.HTTPConnection] = set()
        self._thread_maps: list[dict[_PoolKey, http.client.HTTPConnection]] = []
        self._closed = False

    def __enter__(self) -> HttpConnectionPool:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _thread_map(self) -> dict[_PoolKey, http.client.HTTPConnection]:
        conns: dict[_PoolKey, http.client.HTTPConnection] | None = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
            with self._lock:
                if self._closed:
                    raise RuntimeError("connection pool is closed")
                self._thread_maps.append(conns)
        return conns

    def _open(self, key: _PoolKey) -> http.client.HTTPConnection:
        scheme, host, port, timeout = key
        conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=timeout)
        with self._lock:
            if self._closed:
                conn.close()
                raise RuntimeError("connection pool is closed")
            self._all_conns.add(conn)
        return conn

    def _evict(
        self,
        conns: dict[_PoolKey, http.client.HTTPConnection],
        key: _PoolKey,
        conn: http.client.HTTPConnection,
    ) -> None:
        if conns.get(key) is conn:
            del conns[key]
        with self._lock:
            self._all_conns.discard(conn)
        try:
            conn.close()
        except Exception:  # noqa: BLE001 - best-effort socket cleanup
            _LOG.debug("ignoring error closing pooled HTTP connection", exc_info=True)

    def post(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: int,
    ) -> dict[str, Any]:
        parsed = _validate_http_url(url)
        assert parsed.hostname is not None
        target = _request_target(parsed)
        body = json.dumps(payload).encode("utf-8")
        key: _PoolKey = (parsed.scheme, parsed.hostname, parsed.port, timeout)
        conns = self._thread_map()

        for attempt in range(2):
            conn = conns.get(key)
            reused = conn is not None
            if conn is None:
                conn = self._open(key)
                conns[key] = conn
            try:
                conn.request("POST", target, body=body, headers=headers)
                response = conn.getresponse()
            except _STALE_CONNECTION_ERRORS as exc:
                self._evict(conns, key, conn)
                if reused and attempt == 0 and not isinstance(exc, TimeoutError):
                    continue
                raise
            except Exception:
                self._evict(conns, key, conn)
                raise
            try:
                raw_body = response.read()
                should_close = _connection_close_requested(response)
                _raise_for_status(response, raw_body)
            except Exception:
                self._evict(conns, key, conn)
                raise
            if should_close:
                self._evict(conns, key, conn)
            return json.loads(raw_body.decode("utf-8"))
        raise RuntimeError("unreachable")

    __call__ = post

    def close(self) -> None:
        with self._lock:
            self._closed = True
            conns_to_close = list(self._all_conns)
            self._all_conns.clear()
            for tmap in self._thread_maps:
                tmap.clear()
            self._thread_maps.clear()
        for conn in conns_to_close:
            try:
                conn.close()
            except Exception:  # noqa: BLE001 - best-effort socket cleanup
                _LOG.debug("ignoring error closing pooled HTTP connection", exc_info=True)


def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int) -> dict[str, Any]:
    parsed = _validate_http_url(url)
    target = _request_target(parsed)
    body = json.dumps(payload).encode("utf-8")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port, timeout=timeout)
    try:
        conn.request("POST", target, body=body, headers=headers)
        response = conn.getresponse()
        raw_body = response.read()
        _raise_for_status(response, raw_body)
    finally:
        conn.close()
    return json.loads(raw_body.decode("utf-8"))


def complete(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    key: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    transport: Callable[..., dict[str, Any]] | None = None,
) -> str:
    """One chat-completions call, returning the assistant text.

    `url` is the full chat-completions URL (for example a local gateway's
    `/v1/chat/completions`). `key` is read from the environment by the caller,
    never written anywhere.
    """
    payload = {"model": model, "messages": messages, "temperature": 0}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    send = transport or _post
    reply = send(url, payload, headers, timeout)
    choices = reply.get("choices") or []
    if not choices:
        raise ValueError("engine reply has no choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("engine reply has no message content")
    return content


def key_from_env(name: str | None) -> str | None:
    return os.environ.get(name) if name else None
