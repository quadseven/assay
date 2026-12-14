"""URL scheme validation before urllib.request.urlopen across evaluation modules.

Every configurable endpoint handed to urllib must be http or https so that
file:// (including fragment-suffixed bypasses like file:///path#), ftp://,
data:, empty-scheme, and mixed-case non-HTTP URLs cannot read local files.
"""

from __future__ import annotations

import io
import json

import fs_engine
import nutribench_provider
import nutribench_runner
import nutribench_runner_cot
import nutribench_runner_rag
import pytest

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

VALID_BASE_URLS = [
    "http://localhost:11434",
    "https://example.com",
    "HTTP://example.com",
    "HTTPS://example.com",
]


def _forbid_urlopen(*_args, **_kwargs):
    raise AssertionError("urlopen must not be called for a rejected URL scheme")


def _fake_ollama_response(payload: dict) -> io.BytesIO:
    return io.BytesIO(json.dumps({"response": json.dumps(payload)}).encode("utf-8"))


# --- suites/fleet_steering/fs_engine.py ---


@pytest.mark.parametrize(("bad_url", "expected_scheme"), BAD_SCHEME_CASES)
def test_fs_engine_post_rejects_non_http_schemes(monkeypatch, bad_url, expected_scheme):
    monkeypatch.setattr(fs_engine.urllib.request, "urlopen", _forbid_urlopen)
    with pytest.raises(ValueError, match=f"got scheme {expected_scheme!r}"):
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


@pytest.mark.parametrize("base_url", VALID_BASE_URLS)
def test_fs_engine_post_allows_http_and_https(monkeypatch, base_url):
    seen: list[str] = []

    def fake_urlopen(req, *, timeout):
        seen.append(req.full_url)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8"))

    monkeypatch.setattr(fs_engine.urllib.request, "urlopen", fake_urlopen)
    target = f"{base_url}/v1/chat/completions"
    out = fs_engine.complete(target, "test-model", [{"role": "user", "content": "ping"}])
    assert out == "ok"
    assert seen == [target]


def test_fs_engine_complete_preserves_injectable_transport(monkeypatch):
    monkeypatch.setattr(fs_engine.urllib.request, "urlopen", _forbid_urlopen)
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
    monkeypatch.setattr(nutribench_provider.urllib.request, "urlopen", _forbid_urlopen)
    with pytest.raises(ValueError, match=f"got scheme {expected_scheme!r}"):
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


@pytest.mark.parametrize("base_url", VALID_BASE_URLS)
def test_nutribench_provider_ollama_call_allows_http_and_https(monkeypatch, base_url):
    seen: list[str] = []

    def fake_urlopen(req, *, timeout):
        seen.append(req.full_url)
        return _fake_ollama_response({"energy": 95, "protein": 0.5, "carb": 25, "fat": 0.3})

    monkeypatch.setattr(nutribench_provider.urllib.request, "urlopen", fake_urlopen)
    text, elapsed = nutribench_provider._ollama_call(base_url=base_url, model="test-model", meal="1 apple")
    assert json.loads(text)["energy"] == 95
    assert elapsed >= 0
    assert seen == [f"{base_url}/api/generate"]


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
    monkeypatch.setattr(mod.urllib.request, "urlopen", _forbid_urlopen)
    with pytest.raises(ValueError, match=f"got scheme {expected_scheme!r}"):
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
@pytest.mark.parametrize("base_url", VALID_BASE_URLS)
def test_nutribench_runners_allow_http_and_https(monkeypatch, mod, base_url):
    seen: list[str] = []
    payload = {"energy": 95, "protein": 0.5, "carb": 25, "fat": 0.3}
    if mod is nutribench_runner_cot:
        payload = {"reasoning": "1 apple", **payload}

    def fake_urlopen(req, *, timeout):
        seen.append(req.full_url)
        return _fake_ollama_response(payload)

    monkeypatch.setattr(mod, "OLLAMA_BASE_URL", base_url)
    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
    parsed, elapsed, raw = _invoke_runner(mod)
    assert parsed == payload
    assert elapsed >= 0
    assert json.loads(raw) == payload
    assert seen == [f"{base_url}/api/generate"]
