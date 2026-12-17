"""Unit tests for ``tools/http_client.py`` URL validation."""

from __future__ import annotations

import http_client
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
