"""Shared HTTP URL validation helpers for evaluation suites."""

from __future__ import annotations

import urllib.parse


def validate_http_url(url: str) -> urllib.parse.ParseResult:
    """Ensure ``url`` uses http or https with a non-empty hostname and valid port."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"refusing non-http(s) endpoint; must be an http(s) URL, got scheme {parsed.scheme!r}: {url!r}"
        )
    if not parsed.hostname:
        raise ValueError(f"endpoint must include a hostname: {url!r}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"endpoint has invalid port: {url!r}") from exc
    if port is not None and port == 0:
        raise ValueError(f"endpoint port must be between 1 and 65535, got {port}: {url!r}")
    return parsed
