"""Shared HTTP URL validation, httpx client pooling, and bounded retry helpers."""

from __future__ import annotations

import atexit
import email.utils
import logging
import math
import random
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC
from typing import Any, Protocol, TypeVar

import httpx

_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")

TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class _RetryPolicyLike(Protocol):
    max_attempts: int

    def is_retryable_status(self, status_code: int | None) -> bool: ...

    def compute_delay(
        self,
        attempt: int,
        *,
        retry_after: str | float | int | None = None,
        rand_fn: Callable[[], float] | None = None,
        now: float | None = None,
    ) -> float: ...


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


class HTTPStatusError(httpx.HTTPError):
    """Non-2xx HTTP error carrying status code, reason phrase, and optional Retry-After."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        reason_phrase: str = "",
        retry_after: str | None = None,
        response: httpx.Response | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.reason_phrase = reason_phrase
        self.retry_after = retry_after
        self.response = response


def parse_retry_after(
    value: str | float | int | None,
    *,
    now: float | None = None,
) -> float | None:
    """Parse an HTTP Retry-After header value (seconds or HTTP-date) into delay seconds.

    Returns a non-negative finite float, or None if the value is missing or invalid.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        return max(0.0, numeric) if math.isfinite(numeric) else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        numeric = float(text)
    except ValueError:
        pass
    else:
        return max(0.0, numeric) if math.isfinite(numeric) else None
    try:
        dt = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    current = time.time() if now is None else now
    delta = dt.timestamp() - current
    return max(0.0, delta) if math.isfinite(delta) else None


def extract_retry_after(resp: object) -> str | None:
    """Extract the Retry-After header from an HTTP response object, if present."""
    headers = getattr(resp, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        return headers.get("Retry-After")
    getheader = getattr(resp, "getheader", None)
    if callable(getheader):
        return getheader("Retry-After")
    return None


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff retry policy for transient HTTP/network faults."""

    max_attempts: int = 4
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    jitter_ratio: float = 0.25
    retryable_status_codes: frozenset[int] = TRANSIENT_HTTP_STATUS_CODES

    def is_retryable_status(self, status_code: int | None) -> bool:
        """Return True iff ``status_code`` is a transient HTTP status worth retrying."""
        return status_code is not None and status_code in self.retryable_status_codes

    def compute_delay(
        self,
        attempt: int,
        *,
        retry_after: str | float | int | None = None,
        rand_fn: Callable[[], float] | None = None,
        now: float | None = None,
    ) -> float:
        """Compute bounded backoff delay in seconds after a 1-indexed failed attempt."""
        parsed_retry_after = parse_retry_after(retry_after, now=now)
        if parsed_retry_after is not None:
            return min(max(0.0, parsed_retry_after), self.max_delay_s)
        exp_delay = min(self.base_delay_s * (2 ** max(0, attempt - 1)), self.max_delay_s)
        if self.jitter_ratio <= 0:
            return exp_delay
        rand = random.random if rand_fn is None else rand_fn
        factor = 1.0 + (2.0 * rand() - 1.0) * self.jitter_ratio
        return min(max(0.0, exp_delay * factor), self.max_delay_s)


DEFAULT_RETRY_POLICY = RetryPolicy()
NO_RETRY_POLICY = RetryPolicy(max_attempts=1)


def is_retryable_http_error(
    exc: Exception,
    policy: _RetryPolicyLike,
) -> tuple[bool, str | float | int | None]:
    """Classify whether an HTTP or transport exception is retryable under ``policy``."""
    if isinstance(exc, HTTPStatusError):
        if policy.is_retryable_status(exc.status_code):
            return True, exc.retry_after
        return False, None
    if isinstance(exc, httpx.HTTPStatusError):
        resp = exc.response
        status_code = getattr(resp, "status_code", None)
        if policy.is_retryable_status(status_code):
            return True, extract_retry_after(resp)
        return False, None
    if isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
            OSError,
        ),
    ):
        return True, None
    return False, None


def run_with_retry(
    operation: Callable[[], _T],
    *,
    is_retryable: Callable[[Exception], tuple[bool, str | float | int | None]],
    policy: _RetryPolicyLike = DEFAULT_RETRY_POLICY,
    sleep_fn: Callable[[float], None] | None = None,
    rand_fn: Callable[[], float] | None = None,
    on_retry: Callable[[int, Exception, float], None] | None = None,
) -> _T:
    """Execute ``operation`` with bounded retries on transient exceptions."""
    sleep = time.sleep if sleep_fn is None else sleep_fn
    attempts = max(1, policy.max_attempts)
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            retryable, retry_after = is_retryable(exc)
            if not retryable or attempt >= attempts:
                raise
            delay = policy.compute_delay(attempt, retry_after=retry_after, rand_fn=rand_fn)
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            if delay > 0:
                sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def _raise_for_status(resp: httpx.Response) -> None:
    if not (200 <= resp.status_code < 300):
        detail = resp.content.decode("utf-8", errors="replace").strip()
        msg = f"HTTP {resp.status_code} {resp.reason_phrase}".strip()
        if detail:
            msg = f"{msg}: {detail[:200]}"
        raise HTTPStatusError(
            msg,
            status_code=resp.status_code,
            reason_phrase=resp.reason_phrase,
            retry_after=extract_retry_after(resp),
            response=resp,
        )


def _prepare_headers(
    headers: Mapping[str, str] | None,
    *,
    has_json_body: bool,
) -> dict[str, str]:
    req_headers = dict(headers) if headers else {}
    if has_json_body and not any(k.lower() == "content-type" for k in req_headers):
        req_headers["Content-Type"] = "application/json"
    return req_headers


def request_json(
    method: str,
    url: str,
    *,
    payload: Any = None,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = None,
    client: httpx.Client | None = None,
    retry_policy: _RetryPolicyLike = NO_RETRY_POLICY,
    sleep_fn: Callable[[float], None] | None = None,
    rand_fn: Callable[[], float] | None = None,
    on_retry: Callable[[int, Exception, float], None] | None = None,
) -> Any:
    """Send an HTTP JSON request to a validated http(s) URL via httpx with optional bounded retry."""
    validate_http_url(url)
    req_headers = _prepare_headers(headers, has_json_body=payload is not None)

    def _send(active_client: httpx.Client) -> Any:
        def _attempt() -> Any:
            resp = active_client.request(
                method,
                url,
                json=payload,
                params=params,
                headers=req_headers,
                timeout=timeout,
            )
            _raise_for_status(resp)
            return resp.json()

        return run_with_retry(
            _attempt,
            is_retryable=lambda exc: is_retryable_http_error(exc, retry_policy),
            policy=retry_policy,
            sleep_fn=sleep_fn,
            rand_fn=rand_fn,
            on_retry=on_retry,
        )

    if client is not None:
        return _send(client)
    with httpx.Client() as one_shot:
        return _send(one_shot)


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = None,
    client: httpx.Client | None = None,
    retry_policy: _RetryPolicyLike = NO_RETRY_POLICY,
    sleep_fn: Callable[[float], None] | None = None,
    rand_fn: Callable[[], float] | None = None,
    on_retry: Callable[[int, Exception, float], None] | None = None,
) -> dict[str, Any]:
    """POST a JSON payload to a validated http(s) URL via httpx."""
    return request_json(
        "POST",
        url,
        payload=payload,
        headers=headers,
        timeout=timeout,
        client=client,
        retry_policy=retry_policy,
        sleep_fn=sleep_fn,
        rand_fn=rand_fn,
        on_retry=on_retry,
    )


def get_json(
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = None,
    client: httpx.Client | None = None,
    retry_policy: _RetryPolicyLike = NO_RETRY_POLICY,
    sleep_fn: Callable[[float], None] | None = None,
    rand_fn: Callable[[], float] | None = None,
    on_retry: Callable[[int, Exception, float], None] | None = None,
) -> Any:
    """GET a JSON response from a validated http(s) URL via httpx."""
    return request_json(
        "GET",
        url,
        params=params,
        headers=headers,
        timeout=timeout,
        client=client,
        retry_policy=retry_policy,
        sleep_fn=sleep_fn,
        rand_fn=rand_fn,
        on_retry=on_retry,
    )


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
        try:
            client.close()
        except (OSError, httpx.HTTPError):
            _LOG.debug("ignoring error closing shared HTTP client", exc_info=True)


class HttpClientPool:
    """Scoped, thread-safe httpx.Client connection pool with JSON request helpers."""

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        limits: httpx.Limits | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {}
        if transport is not None:
            kwargs["transport"] = transport
        if limits is not None:
            kwargs["limits"] = limits
        self._client = httpx.Client(**kwargs)

    @property
    def is_closed(self) -> bool:
        return bool(getattr(self._client, "is_closed", False))

    def __enter__(self) -> HttpClientPool:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def post(
        self,
        url: str,
        payload: dict[str, Any],
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        *,
        retry_policy: _RetryPolicyLike = NO_RETRY_POLICY,
    ) -> dict[str, Any]:
        return post_json(
            url,
            payload,
            headers=headers,
            timeout=timeout,
            client=self._client,
            retry_policy=retry_policy,
        )

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        retry_policy: _RetryPolicyLike = NO_RETRY_POLICY,
    ) -> Any:
        return get_json(
            url,
            params=params,
            headers=headers,
            timeout=timeout,
            client=self._client,
            retry_policy=retry_policy,
        )

    __call__ = post

    def close(self) -> None:
        if not self.is_closed:
            try:
                self._client.close()
            except (OSError, httpx.HTTPError):
                _LOG.debug("ignoring error closing pooled HTTP client", exc_info=True)
