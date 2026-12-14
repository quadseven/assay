"""The optional live arm: ask one OpenAI-compatible endpoint a case prompt.

Off by default. The deterministic suite is the gate; the live arm is how a
nightly run measures whether an engine still follows the steering. The
transport is injectable so tests never open a socket.
"""

from __future__ import annotations

import http.client
import json
import os
import urllib.parse
from collections.abc import Callable
from typing import Any

DEFAULT_TIMEOUT = 120

# The steering text sent with every prompt is capped: a whole fleet tree does
# not fit a small context, and the case's own checks already name the files
# that matter. The cap is a run parameter, not a hidden default.
MAX_CONTEXT_CHARS = 24_000


def _validate_http_url(url: str) -> urllib.parse.ParseResult:
    """Ensure url uses http or https with a hostname before opening a connection."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"endpoint must be an http(s) URL, got scheme {parsed.scheme!r}: {url!r}")
    if not parsed.hostname:
        raise ValueError(f"endpoint must include a hostname: {url!r}")
    _ = parsed.port
    return parsed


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


def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int) -> dict[str, Any]:
    parsed = _validate_http_url(url)
    target = parsed.path or "/"
    if parsed.params:
        target = f"{target};{parsed.params}"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    body = json.dumps(payload).encode("utf-8")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port, timeout=timeout)
    try:
        conn.request("POST", target, body=body, headers=headers)
        response = conn.getresponse()
        raw_body = response.read()
        if not (200 <= response.status < 300):
            detail = raw_body.decode("utf-8", errors="replace").strip()
            msg = f"HTTP {response.status} {response.reason}".strip()
            if detail:
                msg = f"{msg}: {detail[:200]}"
            raise http.client.HTTPException(msg)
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
