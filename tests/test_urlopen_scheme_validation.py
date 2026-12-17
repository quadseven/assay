"""URL scheme validation and http.client POST behavior across evaluation modules.

Every configurable endpoint must be http or https with a hostname so that
file:// (including fragment-suffixed bypasses like file:///path#), ftp://,
data:, empty-scheme, missing-host, and mixed-case non-HTTP URLs cannot read
local files or open unexpected transports.
"""

from __future__ import annotations

import asyncio
import http.client
import importlib.util
import json
import sys
from pathlib import Path

import fs_engine
import httpx
import nutribench_core
import nutribench_provider
import nutribench_runner
import nutribench_runner_cot
import nutribench_runner_rag
import pytest
import rq_runner

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_suite_module(name: str, rel_path: str):
    """Load a suite module by path when two suites share a filename."""
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


persona_chat_probe = _load_suite_module("persona_chat_probe_validation", "suites/persona_chat/probe.py")
spark_serving_probe = _load_suite_module("spark_serving_probe_validation", "suites/spark_serving/probe.py")

BAD_SCHEME_CASES = [
    ("file:///tmp/canary.json", "file"),
    ("file:///tmp/canary.json#", "file"),
    ("FILE:///tmp/canary.json", "file"),
    ("FiLe:///tmp/canary.json#", "file"),
    ("ftp://example.com/api", "ftp"),
    ("FTP://example.com/api", "ftp"),
    ("data:application/json,{}", "data"),
    ("DATA:text/plain,hello", "data"),
    ("", ""),
    ("//example.com/api", ""),
    ("localhost:11434", "localhost"),
]

MISSING_HOST_CASES = [
    "http://",
    "https://",
    "http:///api/generate",
    "https:///v1/chat/completions",
]

INVALID_PORT_CASES = [
    "http://example.com:0",
    "http://example.com:65536",
    "https://example.com:abc",
]

VALID_ENDPOINTS = [
    ("http://localhost:11434", "http", "localhost", 11434, ""),
    ("https://example.com", "https", "example.com", None, ""),
    ("HTTP://example.com", "http", "example.com", None, ""),
    ("HTTPS://example.com:8443", "https", "example.com", 8443, ""),
    ("http://example.com:8080/prefix", "http", "example.com", 8080, "/prefix"),
]


class _FakeResponse:
    def __init__(self, status: int, reason: str, body: bytes):
        self.status = status
        self.reason = reason
        self._body = body

    def read(self) -> bytes:
        return self._body


def _forbid_connections(monkeypatch):
    def _forbid(*_args, **_kwargs):
        raise AssertionError("http.client connection must not be opened for a rejected URL")

    monkeypatch.setattr(http.client, "HTTPConnection", _forbid)
    monkeypatch.setattr(http.client, "HTTPSConnection", _forbid)


def _install_fake_connections(monkeypatch, *, status: int = 200, reason: str = "OK", response_body: bytes):
    records: list[dict] = []

    def _make_conn_cls(scheme: str):
        class _FakeConnection:
            def __init__(self, host, port=None, timeout=None):
                self.record = {
                    "scheme": scheme,
                    "host": host,
                    "port": port,
                    "timeout": timeout,
                    "closed": False,
                }
                records.append(self.record)

            def request(self, method, url, body=None, headers=None):
                self.record["method"] = method
                self.record["target"] = url
                self.record["body"] = body
                self.record["headers"] = dict(headers or {})

            def getresponse(self):
                return _FakeResponse(status, reason, response_body)

            def close(self):
                self.record["closed"] = True

        return _FakeConnection

    monkeypatch.setattr(http.client, "HTTPConnection", _make_conn_cls("http"))
    monkeypatch.setattr(http.client, "HTTPSConnection", _make_conn_cls("https"))
    return records


def _ollama_ok_bytes(payload: dict) -> bytes:
    return json.dumps({"response": json.dumps(payload)}).encode("utf-8")


def _forbid_httpx_client(monkeypatch):
    def _forbid(*_args, **_kwargs):
        raise AssertionError("pooled httpx client must not be used for a rejected URL")

    monkeypatch.setattr(nutribench_runner, "get_http_client", _forbid)


def _install_fake_httpx_transport(
    monkeypatch, *, status: int = 200, reason: str = "OK", response_body: bytes
):
    records: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        records.append(
            {
                "scheme": request.url.scheme,
                "host": request.url.host,
                "port": request.url.port,
                "method": request.method,
                "target": request.url.raw_path.decode("ascii"),
                "body": request.content,
                "headers": dict(request.headers),
            }
        )
        return httpx.Response(
            status_code=status,
            content=response_body,
            extensions={"reason_phrase": reason.encode("ascii")},
            request=request,
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(nutribench_runner, "get_http_client", lambda: client)
    return records, client


# --- suites/fleet_steering/fs_engine.py ---


@pytest.mark.parametrize(("bad_url", "expected_scheme"), BAD_SCHEME_CASES)
def test_fs_engine_post_rejects_non_http_schemes(monkeypatch, bad_url, expected_scheme):
    _forbid_connections(monkeypatch)
    with pytest.raises(ValueError, match=f"got scheme {expected_scheme!r}"):
        fs_engine._post(bad_url, {"model": "test"}, {}, timeout=5)


@pytest.mark.parametrize("bad_url", MISSING_HOST_CASES)
def test_fs_engine_post_rejects_missing_hostname(monkeypatch, bad_url):
    _forbid_connections(monkeypatch)
    with pytest.raises(ValueError, match="must include a hostname"):
        fs_engine._post(bad_url, {"model": "test"}, {}, timeout=5)


@pytest.mark.parametrize("bad_url", INVALID_PORT_CASES)
def test_fs_engine_post_rejects_invalid_port(monkeypatch, bad_url):
    """fs_engine._post rejects invalid ports before opening a connection."""
    _forbid_connections(monkeypatch)
    with pytest.raises(ValueError, match="port"):
        fs_engine._post(bad_url, {"model": "test"}, {}, timeout=5)


def test_fs_engine_complete_blocks_local_file_canary(tmp_path):
    canary = tmp_path / "canary.json"
    canary.write_text(
        json.dumps({"choices": [{"message": {"content": "SECRET-CANARY"}}]}),
        encoding="utf-8",
    )
    for url in (f"file://{canary}", f"file://{canary}#"):
        with pytest.raises(ValueError, match="got scheme 'file'"):
            fs_engine.complete(url, "test-model", [{"role": "user", "content": "ping"}])


@pytest.mark.parametrize(("base_url", "scheme", "host", "port", "prefix"), VALID_ENDPOINTS)
def test_fs_engine_post_allows_http_and_https(monkeypatch, base_url, scheme, host, port, prefix):
    body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
    records = _install_fake_connections(monkeypatch, response_body=body)
    target = f"{base_url}/v1/chat/completions?trace=1"
    out = fs_engine.complete(target, "test-model", [{"role": "user", "content": "ping"}], key="tok")
    assert out == "ok"
    assert len(records) == 1
    rec = records[0]
    assert rec["scheme"] == scheme
    assert rec["host"] == host
    assert rec["port"] == port
    assert rec["method"] == "POST"
    assert rec["target"] == f"{prefix}/v1/chat/completions?trace=1"
    assert rec["headers"]["Authorization"] == "Bearer tok"
    assert rec["closed"] is True


def test_fs_engine_post_raises_and_closes_on_non_2xx(monkeypatch):
    records = _install_fake_connections(
        monkeypatch, status=502, reason="Bad Gateway", response_body=b"upstream down"
    )
    with pytest.raises(http.client.HTTPException, match="HTTP 502 Bad Gateway: upstream down"):
        fs_engine._post("https://example.com:8443/v1/chat/completions", {"model": "m"}, {}, timeout=5)
    assert len(records) == 1
    assert records[0]["closed"] is True


def test_fs_engine_complete_preserves_injectable_transport(monkeypatch):
    _forbid_connections(monkeypatch)
    calls: list[tuple[str, dict, dict, int]] = []

    def fake_transport(url, payload, headers, timeout):
        calls.append((url, payload, headers, timeout))
        return {"choices": [{"message": {"content": "from-transport"}}]}

    out = fs_engine.complete(
        "http://example.com/v1/chat/completions",
        "test-model",
        [{"role": "user", "content": "ping"}],
        transport=fake_transport,
    )
    assert out == "from-transport"
    assert len(calls) == 1


# --- suites/nutrition/nutribench_provider.py ---


@pytest.mark.parametrize(("bad_url", "expected_scheme"), BAD_SCHEME_CASES)
def test_nutribench_provider_ollama_call_rejects_non_http_schemes(monkeypatch, bad_url, expected_scheme):
    _forbid_httpx_client(monkeypatch)
    with pytest.raises(ValueError, match=f"got scheme {expected_scheme!r}"):
        nutribench_provider._ollama_call(base_url=bad_url, model="test-model", meal="1 apple")


@pytest.mark.parametrize("bad_url", MISSING_HOST_CASES)
def test_nutribench_provider_ollama_call_rejects_missing_hostname(monkeypatch, bad_url):
    _forbid_httpx_client(monkeypatch)
    with pytest.raises(ValueError, match="must include a hostname"):
        nutribench_provider._ollama_call(base_url=bad_url, model="test-model", meal="1 apple")


def test_nutribench_provider_call_api_blocks_local_file_canary(tmp_path):
    canary = tmp_path / "canary_ollama.json"
    canary.write_text(json.dumps({"response": "SECRET-CANARY"}), encoding="utf-8")
    for base_url in (f"file://{canary}", f"file://{canary}#"):
        res = nutribench_provider.call_api(
            "",
            {"config": {"kind": "ollama", "base_url": base_url, "model": "test-model"}},
            {"vars": {"meal_description": "1 apple"}},
        )
        assert "error" in res
        assert "got scheme 'file'" in res["error"]
        assert "SECRET-CANARY" not in str(res)


@pytest.mark.parametrize(("base_url", "scheme", "host", "port", "prefix"), VALID_ENDPOINTS)
def test_nutribench_provider_ollama_call_allows_http_and_https(
    monkeypatch, base_url, scheme, host, port, prefix
):
    records, client = _install_fake_httpx_transport(
        monkeypatch,
        response_body=_ollama_ok_bytes({"energy": 95, "protein": 0.5, "carb": 25, "fat": 0.3}),
    )
    try:
        text, elapsed = nutribench_provider._ollama_call(
            base_url=base_url, model="test-model", meal="1 apple"
        )
    finally:
        client.close()
    assert json.loads(text)["energy"] == 95
    assert elapsed >= 0
    assert len(records) == 1
    rec = records[0]
    assert rec["scheme"] == scheme
    assert rec["host"] == host
    assert rec["port"] == port
    assert rec["target"] == f"{prefix}/api/generate"


def test_nutribench_provider_call_api_returns_error_on_non_2xx(monkeypatch):
    monkeypatch.setattr(nutribench_core.time, "sleep", lambda _: None)
    records, client = _install_fake_httpx_transport(
        monkeypatch, status=500, reason="Internal Server Error", response_body=b"model error"
    )
    try:
        res = nutribench_provider.call_api(
            "",
            {"config": {"kind": "ollama", "base_url": "http://localhost:11434", "model": "test-model"}},
            {"vars": {"meal_description": "1 apple"}},
        )
    finally:
        client.close()
    assert "error" in res
    assert "HTTP 500 Internal Server Error" in res["error"]
    assert len(records) == nutribench_core.DEFAULT_RETRY_POLICY.max_attempts


# --- suites/nutrition/nutribench_runner.py, _cot.py, _rag.py ---


def _invoke_runner(mod):
    if mod is nutribench_runner:
        return mod.ollama_generate_nb(model="test-model", meal_description="1 apple")
    if mod is nutribench_runner_cot:
        return mod.ollama_generate_cot(model="test-model", meal_description="1 apple")
    if mod is nutribench_runner_rag:
        return mod.ollama_generate_rag(model="test-model", meal_description="1 apple", candidates=[])
    raise AssertionError(f"unexpected runner module: {mod}")


RUNNER_MODULES = [
    pytest.param(nutribench_runner, id="base"),
    pytest.param(nutribench_runner_cot, id="cot"),
    pytest.param(nutribench_runner_rag, id="rag"),
]


@pytest.mark.parametrize("mod", RUNNER_MODULES)
@pytest.mark.parametrize(("bad_url", "expected_scheme"), BAD_SCHEME_CASES)
def test_nutribench_runners_reject_non_http_schemes(monkeypatch, mod, bad_url, expected_scheme):
    monkeypatch.setattr(mod, "OLLAMA_BASE_URL", bad_url)
    _forbid_httpx_client(monkeypatch)
    with pytest.raises(ValueError, match=f"got scheme {expected_scheme!r}"):
        _invoke_runner(mod)


@pytest.mark.parametrize("mod", RUNNER_MODULES)
@pytest.mark.parametrize("bad_url", MISSING_HOST_CASES)
def test_nutribench_runners_reject_missing_hostname(monkeypatch, mod, bad_url):
    monkeypatch.setattr(mod, "OLLAMA_BASE_URL", bad_url)
    _forbid_httpx_client(monkeypatch)
    with pytest.raises(ValueError, match="must include a hostname"):
        _invoke_runner(mod)


@pytest.mark.parametrize("mod", RUNNER_MODULES)
@pytest.mark.parametrize("bad_url", INVALID_PORT_CASES)
def test_nutribench_runners_reject_invalid_port(monkeypatch, mod, bad_url):
    """NutriBench runners reject invalid ports before touching httpx."""
    monkeypatch.setattr(mod, "OLLAMA_BASE_URL", bad_url)
    _forbid_httpx_client(monkeypatch)
    with pytest.raises(ValueError, match="port"):
        _invoke_runner(mod)


@pytest.mark.parametrize("mod", RUNNER_MODULES)
def test_nutribench_runners_block_local_file_canary(monkeypatch, tmp_path, mod):
    canary = tmp_path / "canary_ollama.json"
    canary.write_text(
        json.dumps({"response": '{"energy": 1, "protein": 1, "carb": 1, "fat": 1}'}),
        encoding="utf-8",
    )
    for base_url in (f"file://{canary}", f"file://{canary}#"):
        monkeypatch.setattr(mod, "OLLAMA_BASE_URL", base_url)
        with pytest.raises(ValueError, match="got scheme 'file'"):
            _invoke_runner(mod)


@pytest.mark.parametrize("mod", RUNNER_MODULES)
@pytest.mark.parametrize(("base_url", "scheme", "host", "port", "prefix"), VALID_ENDPOINTS)
def test_nutribench_runners_allow_http_and_https(monkeypatch, mod, base_url, scheme, host, port, prefix):
    payload = {"energy": 95, "protein": 0.5, "carb": 25, "fat": 0.3}
    if mod is nutribench_runner_cot:
        payload = {"reasoning": "1 apple", **payload}

    records, client = _install_fake_httpx_transport(monkeypatch, response_body=_ollama_ok_bytes(payload))
    monkeypatch.setattr(mod, "OLLAMA_BASE_URL", base_url)
    try:
        parsed, elapsed, raw = _invoke_runner(mod)
    finally:
        client.close()
    assert parsed == payload
    assert elapsed >= 0
    assert json.loads(raw) == payload
    assert len(records) == 1
    rec = records[0]
    assert rec["scheme"] == scheme
    assert rec["host"] == host
    assert rec["port"] == port
    assert rec["target"] == f"{prefix}/api/generate"


@pytest.mark.parametrize("mod", RUNNER_MODULES)
def test_nutribench_runners_return_http_error_on_non_2xx(monkeypatch, mod):
    monkeypatch.setattr(nutribench_core.time, "sleep", lambda _: None)
    records, client = _install_fake_httpx_transport(
        monkeypatch, status=503, reason="Service Unavailable", response_body=b"overloaded"
    )
    monkeypatch.setattr(mod, "OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        parsed, elapsed, raw = _invoke_runner(mod)
    finally:
        client.close()
    assert parsed is None
    assert elapsed >= 0
    assert raw.startswith("http_error: HTTP 503 Service Unavailable: overloaded")
    assert len(records) == nutribench_core.DEFAULT_RETRY_POLICY.max_attempts


# --- suites/persona_chat/probe.py ---


def _forbid_httpx_transport() -> httpx.MockTransport:
    """Return a MockTransport that fails if any HTTP request is dispatched."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"httpx request must not be sent for rejected URL: {request.url}")

    return httpx.MockTransport(handler)


@pytest.mark.parametrize(("bad_url", "expected_scheme"), BAD_SCHEME_CASES)
def test_persona_chat_probe_rejects_non_http_schemes(bad_url, expected_scheme):
    """persona_chat/probe.ask rejects non-HTTP(S) schemes before sending a request."""
    with httpx.Client(transport=_forbid_httpx_transport()) as client:
        with pytest.raises(ValueError, match=f"got scheme {expected_scheme!r}"):
            persona_chat_probe.ask(bad_url, "test-model", "hi", client=client)


@pytest.mark.parametrize("bad_url", MISSING_HOST_CASES)
def test_persona_chat_probe_rejects_missing_hostname(bad_url):
    """persona_chat/probe.ask rejects URLs without a hostname before sending a request."""
    with httpx.Client(transport=_forbid_httpx_transport()) as client:
        with pytest.raises(ValueError, match="must include a hostname"):
            persona_chat_probe.ask(bad_url, "test-model", "hi", client=client)


@pytest.mark.parametrize("bad_url", INVALID_PORT_CASES)
def test_persona_chat_probe_rejects_invalid_port(bad_url):
    """persona_chat/probe.ask rejects invalid ports before sending a request."""
    with httpx.Client(transport=_forbid_httpx_transport()) as client:
        with pytest.raises(ValueError, match="port"):
            persona_chat_probe.ask(bad_url, "test-model", "hi", client=client)


# --- suites/spark_serving/probe.py ---


@pytest.mark.parametrize(("bad_url", "expected_scheme"), BAD_SCHEME_CASES)
def test_spark_serving_post_rejects_non_http_schemes(bad_url, expected_scheme):
    """spark_serving/probe._post rejects non-HTTP(S) schemes before sending a request."""
    with httpx.Client(transport=_forbid_httpx_transport()) as client:
        with pytest.raises(ValueError, match=f"got scheme {expected_scheme!r}"):
            spark_serving_probe._post(bad_url, {"model": "m"}, client=client)


@pytest.mark.parametrize("bad_url", MISSING_HOST_CASES)
def test_spark_serving_post_rejects_missing_hostname(bad_url):
    """spark_serving/probe._post rejects URLs without a hostname."""
    with httpx.Client(transport=_forbid_httpx_transport()) as client:
        with pytest.raises(ValueError, match="must include a hostname"):
            spark_serving_probe._post(bad_url, {"model": "m"}, client=client)


@pytest.mark.parametrize("bad_url", INVALID_PORT_CASES)
def test_spark_serving_post_rejects_invalid_port(bad_url):
    """spark_serving/probe._post rejects invalid ports before sending a request."""
    with httpx.Client(transport=_forbid_httpx_transport()) as client:
        with pytest.raises(ValueError, match="port"):
            spark_serving_probe._post(bad_url, {"model": "m"}, client=client)


@pytest.mark.parametrize("bad_url", ["file:///tmp/canary.json", "http://", "http://example.com:99999"])
def test_spark_serving_probe_rejects_invalid_base_url(bad_url):
    """spark_serving/probe.probe validates base_url before opening a client."""
    with pytest.raises(ValueError):
        spark_serving_probe.probe(bad_url, "test-model", trials=1, contracts=("json_object",))


# --- suites/review_quality/rq_runner.py ---


@pytest.mark.parametrize(("bad_url", "expected_scheme"), BAD_SCHEME_CASES)
def test_rq_runner_call_rejects_non_http_schemes(monkeypatch, bad_url, expected_scheme):
    """rq_runner.call rejects non-HTTP(S) URLs before dispatching an async request."""
    monkeypatch.setattr(rq_runner, "URL", bad_url)

    async def _run():
        async with httpx.AsyncClient(transport=_forbid_httpx_transport()) as client:
            await rq_runner.call(client, "k", "m", {}, "diff")

    with pytest.raises(ValueError, match=f"got scheme {expected_scheme!r}"):
        asyncio.run(_run())


@pytest.mark.parametrize("bad_url", MISSING_HOST_CASES)
def test_rq_runner_call_rejects_missing_hostname(monkeypatch, bad_url):
    """rq_runner.call rejects URLs without a hostname before dispatching an async request."""
    monkeypatch.setattr(rq_runner, "URL", bad_url)

    async def _run():
        async with httpx.AsyncClient(transport=_forbid_httpx_transport()) as client:
            await rq_runner.call(client, "k", "m", {}, "diff")

    with pytest.raises(ValueError, match="must include a hostname"):
        asyncio.run(_run())


@pytest.mark.parametrize("bad_url", INVALID_PORT_CASES)
def test_rq_runner_call_rejects_invalid_port(monkeypatch, bad_url):
    """rq_runner.call rejects invalid ports before dispatching an async request."""
    monkeypatch.setattr(rq_runner, "URL", bad_url)

    async def _run():
        async with httpx.AsyncClient(transport=_forbid_httpx_transport()) as client:
            await rq_runner.call(client, "k", "m", {}, "diff")

    with pytest.raises(ValueError, match="port"):
        asyncio.run(_run())


@pytest.mark.parametrize("bad_url", ["file:///tmp/canary.json", "http://", "http://example.com:99999"])
def test_rq_runner_main_rejects_invalid_base_url(monkeypatch, bad_url):
    """rq_runner.main validates --base-url before mutating global URL or loading corpus."""
    original_url = rq_runner.URL
    monkeypatch.setattr("sys.argv", ["rq_runner.py", "--base-url", bad_url, "--models", "m"])
    with pytest.raises(ValueError):
        rq_runner.main()
    assert rq_runner.URL == original_url
