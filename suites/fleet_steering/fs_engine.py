"""The optional live arm: ask one OpenAI-compatible endpoint a case prompt.

Off by default. The deterministic suite is the gate; the live arm is how a
nightly run measures whether an engine still follows the steering. The
transport is injectable so tests never open a socket.
"""

from __future__ import annotations

import contextvars
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fs_defaults import DEFAULT_TIMEOUT

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from http_client import HttpClientPool, post_json  # noqa: E402
from provenance import (  # noqa: E402
    DecodingConfig,
    call_with_decoding_fallback,
    make_decoding_config,
)

# The steering text sent with every prompt is capped: a whole fleet tree does
# not fit a small context, and the case's own checks already name the files
# that matter. The cap is a run parameter, not a hidden default.
MAX_CONTEXT_CHARS = 24_000

HttpConnectionPool = HttpClientPool

_ACTIVE_DECODING: contextvars.ContextVar[DecodingConfig | None] = contextvars.ContextVar(
    "_fleet_steering_active_decoding", default=None
)
_EFFECTIVE_DECODING_SINK: contextvars.ContextVar[Callable[[DecodingConfig], None] | None] = (
    contextvars.ContextVar("_fleet_steering_effective_decoding_sink", default=None)
)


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


def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int | float) -> dict[str, Any]:
    return post_json(url, payload, headers=headers, timeout=timeout)


def complete(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    key: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    transport: Callable[..., dict[str, Any]] | None = None,
    *,
    decoding: DecodingConfig | None = None,
) -> str:
    """One chat-completions call, returning the assistant text.

    `url` is the full chat-completions URL (for example a local gateway's
    `/v1/chat/completions`). `key` is read from the environment by the caller,
    never written anywhere.
    """
    active_decoding = decoding if decoding is not None else (_ACTIVE_DECODING.get() or make_decoding_config())
    base_payload = {"model": model, "messages": messages}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    send = transport or _post
    reply, effective_decoding = call_with_decoding_fallback(
        lambda req: send(url, req, headers, timeout),
        base_payload,
        active_decoding,
        api="openai",
    )
    sink = _EFFECTIVE_DECODING_SINK.get()
    if sink is not None:
        sink(effective_decoding)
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
