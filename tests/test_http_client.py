"""Unit tests for ``tools/http_client.py`` URL validation, pooling, and retries."""

from __future__ import annotations

import logging

import http_client
import httpx
import pytest

VALID_HTTP_URLS = [
    ("http://localhost:11434", "http", "localhost", 11434, ""),
    ("https://example.com", "https", "example.com", None, ""),
    ("HTTP://EXAMPLE.COM", "http", "example.com", None, ""),
    ("HTTPS://example.com:8443/v1/chat?trace=1", "https", "example.com", 8443, "/v1/chat"),
    ("http://192.0.2.10:1/health", "http", "192.0.2.10", 1, "/health"),
    ("https://192.0.2.10:65535/api", "https", "192.0.2.10", 65535, "/api"),
    ("http://[::1]:8080/v1", "http", "::1", 8080, "/v1"),
]

BAD_SCHEME_URLS = [
    ("file:///tmp/canary.json", "file"),
    ("file:///tmp/canary.json#", "file"),
    ("FILE:///tmp/canary.json", "file"),
    ("ftp://example.com/api", "ftp"),
    ("data:application/json,{}", "data"),
    ("javascript:alert(1)", "javascript"),
    ("", ""),
    ("//example.com/api", ""),
    ("localhost:11434", "localhost"),
]

MISSING_HOST_URLS = [
    "http://",
    "https://",
    "http:///api/generate",
    "https:///v1/chat/completions",
    "http://:8080/api",
]

INVALID_PORT_URLS = [
    ("http://example.com:0", "between 1 and 65535"),
    ("https://example.com:0/v1", "between 1 and 65535"),
    ("http://example.com:65536", "invalid port"),
    ("http://example.com:99999/v1", "invalid port"),
    ("http://example.com:-1", "invalid port"),
    ("http://example.com:abc", "invalid port"),
    ("http://example.com:8080 /v1", "invalid port"),
]


@pytest.mark.parametrize(("url", "scheme", "host", "port", "path"), VALID_HTTP_URLS)
def test_validate_http_url_accepts_valid_urls(url, scheme, host, port, path):
    """Valid http and https URLs return their parsed components."""
    parsed = http_client.validate_http_url(url)
    assert parsed.scheme == scheme
    assert parsed.hostname == host
    assert parsed.port == port
    assert parsed.path == path


@pytest.mark.parametrize(("url", "expected_scheme"), BAD_SCHEME_URLS)
def test_validate_http_url_rejects_bad_schemes(url, expected_scheme):
    """Non-HTTP(S) schemes and scheme-less values raise ValueError."""
    with pytest.raises(ValueError, match=f"got scheme {expected_scheme!r}"):
        http_client.validate_http_url(url)


@pytest.mark.parametrize("url", MISSING_HOST_URLS)
def test_validate_http_url_rejects_missing_hostname(url):
    """HTTP(S) URLs without a hostname raise ValueError."""
    with pytest.raises(ValueError, match="must include a hostname"):
        http_client.validate_http_url(url)


@pytest.mark.parametrize(("url", "pattern"), INVALID_PORT_URLS)
def test_validate_http_url_rejects_invalid_ports(url, pattern):
    """Zero, out-of-range, negative, and non-numeric ports raise ValueError."""
    with pytest.raises(ValueError, match=pattern):
        http_client.validate_http_url(url)


def test_retry_policy_backoff_and_retry_after_parsing():
    """RetryPolicy computes bounded exponential backoff, jitter, and Retry-After delays."""
    policy = http_client.RetryPolicy(max_attempts=4, base_delay_s=0.5, max_delay_s=8.0, jitter_ratio=0.25)

    assert policy.compute_delay(1, rand_fn=lambda: 0.5) == pytest.approx(0.5)
    assert policy.compute_delay(2, rand_fn=lambda: 0.5) == pytest.approx(1.0)
    assert policy.compute_delay(1, rand_fn=lambda: 0.0) == pytest.approx(0.375)
    assert policy.compute_delay(1, rand_fn=lambda: 1.0) == pytest.approx(0.625)

    assert policy.compute_delay(1, retry_after="2.5") == pytest.approx(2.5)
    assert policy.compute_delay(1, retry_after="120") == pytest.approx(8.0)
    assert http_client.parse_retry_after("Wed, 21 Oct 2015 07:28:10 GMT", now=1445412480.0) == pytest.approx(
        10.0
    )
    assert http_client.parse_retry_after("not-a-date") is None
    assert http_client.parse_retry_after(float("nan")) is None
    assert http_client.parse_retry_after(True) is None


@pytest.mark.parametrize(
    ("failure_kind", "retry_after"),
    [
        (429, "1.5"),
        (500, None),
        (502, None),
        (503, "2"),
        (504, None),
        ("timeout", None),
        ("connect_error", None),
    ],
)
def test_post_json_retries_transient_errors_and_honors_retry_after(failure_kind, retry_after):
    """post_json retries transient status codes and transport errors with Retry-After support."""
    sleeps: list[float] = []
    retry_events: list[tuple[int, float]] = []
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            if failure_kind == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            if failure_kind == "connect_error":
                raise httpx.ConnectError("connection reset", request=request)
            hdrs = {"Retry-After": retry_after} if retry_after else {}
            return httpx.Response(failure_kind, content=b"try again", headers=hdrs, request=request)
        return httpx.Response(200, json={"ok": True}, request=request)

    policy = http_client.RetryPolicy(max_attempts=3, base_delay_s=0.25, max_delay_s=5.0, jitter_ratio=0.0)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        data = http_client.post_json(
            "https://example.com/v1/chat",
            {"model": "m"},
            timeout=5.0,
            client=client,
            retry_policy=policy,
            sleep_fn=sleeps.append,
            on_retry=lambda attempt, _exc, delay: retry_events.append((attempt, delay)),
        )

    assert data == {"ok": True}
    assert attempts == 2
    expected_delay = float(retry_after) if retry_after is not None else 0.25
    assert sleeps == [pytest.approx(expected_delay)]
    assert retry_events == [(1, pytest.approx(expected_delay))]


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
def test_post_json_does_not_retry_non_retryable_status_codes(status_code):
    """Non-retryable 4xx responses raise HTTPStatusError immediately without sleeping."""
    sleeps: list[float] = []
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            status_code,
            content=b"client error",
            headers={"Retry-After": "1"},
            request=request,
        )

    policy = http_client.RetryPolicy(max_attempts=4, base_delay_s=0.1, jitter_ratio=0.0)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(http_client.HTTPStatusError, match=f"HTTP {status_code}") as exc_info:
            http_client.post_json(
                "https://example.com/v1/chat",
                {"model": "m"},
                timeout=5.0,
                client=client,
                retry_policy=policy,
                sleep_fn=sleeps.append,
            )

    assert exc_info.value.status_code == status_code
    assert attempts == 1
    assert sleeps == []


def test_get_json_exhausts_bounded_retries_and_raises():
    """get_json stops after policy.max_attempts and surfaces the final error."""
    sleeps: list[float] = []
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, content=b"unavailable", request=request)

    policy = http_client.RetryPolicy(max_attempts=3, base_delay_s=0.5, max_delay_s=4.0, jitter_ratio=0.0)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(http_client.HTTPStatusError, match="HTTP 503"):
            http_client.get_json(
                "https://example.com/search",
                params={"q": "yogurt"},
                timeout=5.0,
                client=client,
                retry_policy=policy,
                sleep_fn=sleeps.append,
            )

    assert attempts == 3
    assert sleeps == [pytest.approx(0.5), pytest.approx(1.0)]


def test_http_client_pool_reuses_single_client_and_closes_on_exit():
    """HttpClientPool reuses one underlying httpx.Client across requests and closes on exit."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"n": len(seen)}, request=request)

    pool = http_client.HttpClientPool(transport=httpx.MockTransport(handler))
    with pool:
        assert pool.is_closed is False
        r1 = pool.post("https://example.com/v1/chat", {"a": 1}, {"X-Test": "1"}, 5)
        r2 = pool.get("https://example.com/v1/health", params={"ok": "1"}, timeout=5)
        assert r1 == {"n": 1}
        assert r2 == {"n": 2}
    assert pool.is_closed is True
    assert len(seen) == 2
    assert seen[0].headers["content-type"] == "application/json"
    assert seen[0].headers["x-test"] == "1"
    assert str(seen[1].url) == "https://example.com/v1/health?ok=1"


def test_http_client_pool_validates_url_before_sending():
    """Invalid URLs fail fast without invoking the underlying transport."""

    def forbid(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request dispatched: {request.url}")

    with http_client.HttpClientPool(transport=httpx.MockTransport(forbid)) as pool:
        with pytest.raises(ValueError, match="got scheme 'file'"):
            pool.post("file:///tmp/canary.json", {}, {}, 5)
        with pytest.raises(ValueError, match="must include a hostname"):
            pool.get("http:///api")


def test_http_client_pool_logs_close_errors_at_debug(caplog):
    """Closing errors on a pooled client are logged at DEBUG rather than crashing cleanup."""

    class _FailingClient:
        is_closed = False

        def close(self) -> None:
            raise OSError("socket already closed")

    pool = http_client.HttpClientPool()
    pool.close()
    pool._client = _FailingClient()  # type: ignore[assignment]

    with caplog.at_level(logging.DEBUG, logger=http_client.__name__):
        pool.close()

    assert len(caplog.records) == 1
    assert "ignoring error closing pooled HTTP client" in caplog.records[0].message


def test_shared_singleton_get_and_close_http_client(monkeypatch):
    """get_http_client reuses a single httpx.Client until close_http_client is called."""
    http_client.close_http_client()
    created: list[httpx.Client] = []
    real_client = httpx.Client

    def make_client() -> httpx.Client:
        client = real_client(transport=httpx.MockTransport(lambda req: httpx.Response(200, request=req)))
        created.append(client)
        return client

    monkeypatch.setattr(http_client.httpx, "Client", make_client)
    try:
        first = http_client.get_http_client()
        second = http_client.get_http_client()
        assert first is second
        assert len(created) == 1
        http_client.close_http_client()
        assert first.is_closed is True
        third = http_client.get_http_client()
        assert third is not first
        assert len(created) == 2
    finally:
        http_client.close_http_client()
