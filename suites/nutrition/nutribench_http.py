"""Shared persistent httpx.Client pool for the NutriBench suite.

Provides thread-safe lazy initialization and process-exit cleanup of a single
pooled `httpx.Client` reused across the local Ollama runners, cloud runner,
promptfoo provider, and Open Food Facts retriever.
"""

from __future__ import annotations

import atexit
import threading

import httpx

_HTTP_CLIENT_LOCK = threading.Lock()
_HTTP_CLIENT: httpx.Client | None = None
_HTTP_CLIENT_ATEXIT_REGISTERED = False


def get_http_client() -> httpx.Client:
    """Return a shared persistent httpx.Client for connection pooling."""
    global _HTTP_CLIENT, _HTTP_CLIENT_ATEXIT_REGISTERED
    with _HTTP_CLIENT_LOCK:
        if _HTTP_CLIENT is None or getattr(_HTTP_CLIENT, "is_closed", False):
            _HTTP_CLIENT = httpx.Client()
            if not _HTTP_CLIENT_ATEXIT_REGISTERED:
                atexit.register(close_http_client)
                _HTTP_CLIENT_ATEXIT_REGISTERED = True
        return _HTTP_CLIENT


def close_http_client() -> None:
    """Close and clear the shared httpx.Client, if open."""
    global _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        client = _HTTP_CLIENT
        _HTTP_CLIENT = None
    if client is not None and not getattr(client, "is_closed", False):
        client.close()
