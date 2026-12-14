"""Tests for the NutriBench cloud runner and provider (HTTP client reuse and LLMObs opt-in)."""

from __future__ import annotations

import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer

import nutribench_provider as provider_mod
import nutribench_runner_cloud as cloud_runner
import pytest


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self._content = content

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"choices": [{"message": {"content": self._content}}]}


class _RecordingClient:
    def __init__(self, contents: list[str] | None = None) -> None:
        self._contents = list(contents or ['{"energy": 400, "protein": 30, "carb": 40, "fat": 12}'])
        self.calls: list[dict] = []
        self.closed = False

    @property
    def is_closed(self) -> bool:
        return self.closed

    def post(self, url: str, *, headers: dict, json: dict, timeout: float) -> _FakeResponse:
        idx = min(len(self.calls), len(self._contents) - 1)
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _FakeResponse(self._contents[idx])

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> _RecordingClient:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


@pytest.fixture(autouse=True)
def _reset_shared_http_client():
    cloud_runner.close_http_client()
    cloud_runner._LLMOBS = None
    provider_mod._DD_INIT_LOGGED = False
    yield
    cloud_runner.close_http_client()
    cloud_runner._LLMOBS = None
    provider_mod._DD_INIT_LOGGED = False


def test_cloud_generate_reuses_injected_client_across_calls_and_retry():
    client = _RecordingClient(
        contents=[
            "not valid json",
            '{"energy": 500, "protein": 40, "carb": 45, "fat": 15}',
            '{"energy": 300, "protein": 20, "carb": 35, "fat": 8}',
        ]
    )
    provider = cloud_runner.PROVIDERS["openai"]

    parsed1, _, _ = cloud_runner.cloud_generate(
        provider=provider,
        model=provider.default_model,
        api_key="test-key",
        meal_description="chicken and rice",
        client=client,
    )
    parsed2, _, _ = cloud_runner.cloud_generate(
        provider=provider,
        model=provider.default_model,
        api_key="test-key",
        meal_description="oatmeal with berries",
        client=client,
    )

    assert parsed1 == {"energy": 500, "protein": 40, "carb": 45, "fat": 15}
    assert parsed2 == {"energy": 300, "protein": 20, "carb": 35, "fat": 8}
    assert len(client.calls) == 3
    assert client.closed is False


def test_cloud_generate_uses_shared_client_and_closes_cleanly(monkeypatch):
    created: list[_RecordingClient] = []

    def make_client() -> _RecordingClient:
        c = _RecordingClient()
        created.append(c)
        return c

    monkeypatch.setattr(cloud_runner.httpx, "Client", make_client)
    provider = cloud_runner.PROVIDERS["openai"]

    for meal in ("toast and eggs", "greek yogurt"):
        parsed, _, _ = cloud_runner.cloud_generate(
            provider=provider,
            model=provider.default_model,
            api_key="test-key",
            meal_description=meal,
        )
        assert parsed is not None

    assert len(created) == 1
    assert len(created[0].calls) == 2
    assert created[0].closed is False

    cloud_runner.close_http_client()
    assert created[0].closed is True


def test_cloud_runner_main_reuses_one_client_and_closes_on_exit(monkeypatch, capsys):
    created: list[_RecordingClient] = []

    def make_client() -> _RecordingClient:
        c = _RecordingClient()
        created.append(c)
        return c

    monkeypatch.setattr(cloud_runner.httpx, "Client", make_client)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(
        cloud_runner,
        "load_split",
        lambda split, max_rows: [
            {"meal_description": f"meal {i}", "energy": 400.0, "protein": 30.0, "carb": 40.0, "fat": 12.0}
            for i in range(3)
        ],
    )
    monkeypatch.setattr(
        sys, "argv", ["nutribench_runner_cloud.py", "--provider", "openai", "--max-rows", "3"]
    )

    assert cloud_runner.main() == 0
    assert len(created) == 1
    assert len(created[0].calls) == 3
    assert created[0].closed is True
    assert "parse rate: 100.0%  (3/3)" in capsys.readouterr().out


def test_provider_cloud_call_reuses_shared_client_across_rows(monkeypatch):
    created: list[_RecordingClient] = []

    def make_client() -> _RecordingClient:
        c = _RecordingClient(contents=[json.dumps({"energy": 410, "protein": 31, "carb": 42, "fat": 11})])
        created.append(c)
        return c

    monkeypatch.setattr(cloud_runner.httpx, "Client", make_client)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    options = {"config": {"kind": "cloud", "provider": "openai", "model": "gpt-4o-mini"}}
    res1 = provider_mod.call_api("", options, {"vars": {"meal_description": "salad bowl"}})
    res2 = provider_mod.call_api("", options, {"vars": {"meal_description": "salmon fillet"}})

    assert "error" not in res1
    assert "error" not in res2
    assert len(created) == 1
    assert len(created[0].calls) == 2


def test_provider_cloud_call_accepts_injected_client(monkeypatch):
    client = _RecordingClient()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    text, _ = provider_mod._cloud_call(
        provider_name="openai",
        model="gpt-4o-mini",
        meal="bowl of chili",
        thinking=False,
        client=client,
    )

    assert json.loads(text)["energy"] == 400
    assert len(client.calls) == 1


_DISABLED_LLMOBS_VALUES = [None, "", "0", "false", "no", "off", "FALSE", "maybe"]
_ENABLED_LLMOBS_VALUES = ["1", "true", " True ", "yes", "on"]


class _StubLLMObsSpan:
    def __init__(self, stub_cls: type[_StubLLMObs]) -> None:
        self._stub_cls = stub_cls

    def __enter__(self) -> _StubLLMObsSpan:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stub_cls.exited_spans += 1


class _StubLLMObs:
    enable_calls: list[dict] = []
    llm_calls: list[dict] = []
    annotate_calls: list[dict] = []
    exited_spans: int = 0

    @classmethod
    def reset(cls) -> None:
        cls.enable_calls = []
        cls.llm_calls = []
        cls.annotate_calls = []
        cls.exited_spans = 0

    @classmethod
    def enable(cls, **kwargs) -> None:
        cls.enable_calls.append(kwargs)

    @classmethod
    def llm(cls, **kwargs) -> _StubLLMObsSpan:
        cls.llm_calls.append(kwargs)
        return _StubLLMObsSpan(cls)

    @classmethod
    def annotate(cls, **kwargs) -> None:
        cls.annotate_calls.append(kwargs)


def _install_stub_llmobs(monkeypatch: pytest.MonkeyPatch) -> type[_StubLLMObs]:
    _StubLLMObs.reset()
    ddtrace_mod = types.ModuleType("ddtrace")
    llmobs_mod = types.ModuleType("ddtrace.llmobs")
    llmobs_mod.LLMObs = _StubLLMObs
    ddtrace_mod.llmobs = llmobs_mod
    monkeypatch.setitem(sys.modules, "ddtrace", ddtrace_mod)
    monkeypatch.setitem(sys.modules, "ddtrace.llmobs", llmobs_mod)
    return _StubLLMObs


def _set_llmobs_env(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("DD_LLMOBS_ENABLED", raising=False)
    else:
        monkeypatch.setenv("DD_LLMOBS_ENABLED", value)


@pytest.mark.parametrize("raw_value", _DISABLED_LLMOBS_VALUES)
def test_maybe_init_llmobs_fails_closed_for_disabled_and_unknown_values(monkeypatch, raw_value):
    stub = _install_stub_llmobs(monkeypatch)
    _set_llmobs_env(monkeypatch, raw_value)

    cloud_runner._maybe_init_llmobs()

    assert stub.enable_calls == []
    assert cloud_runner._LLMOBS is None


@pytest.mark.parametrize("raw_value", _ENABLED_LLMOBS_VALUES)
def test_maybe_init_llmobs_enables_for_explicit_truthy_values_and_caches(monkeypatch, raw_value):
    stub = _install_stub_llmobs(monkeypatch)
    _set_llmobs_env(monkeypatch, raw_value)
    monkeypatch.setenv("DD_LLMOBS_ML_APP", "nutribench-test")
    monkeypatch.setenv("DD_API_KEY", "inert-test-key")
    monkeypatch.setenv("DD_SITE", "example.com")

    cloud_runner._maybe_init_llmobs()
    cloud_runner._maybe_init_llmobs()

    assert len(stub.enable_calls) == 1
    assert stub.enable_calls[0] == {
        "ml_app": "nutribench-test",
        "api_key": "inert-test-key",
        "site": "example.com",
        "agentless_enabled": True,
    }
    assert cloud_runner._LLMOBS is stub


@pytest.mark.parametrize("raw_value", _DISABLED_LLMOBS_VALUES)
def test_cloud_generate_does_not_enable_llmobs_when_disabled(monkeypatch, raw_value):
    stub = _install_stub_llmobs(monkeypatch)
    _set_llmobs_env(monkeypatch, raw_value)
    client = _RecordingClient()
    provider = cloud_runner.PROVIDERS["openai"]

    parsed, _, _ = cloud_runner.cloud_generate(
        provider=provider,
        model=provider.default_model,
        api_key="inert-test-key",
        meal_description="canary meal",
        client=client,
    )

    assert parsed == {"energy": 400, "protein": 30, "carb": 40, "fat": 12}
    assert stub.enable_calls == []
    assert stub.llm_calls == []
    assert stub.annotate_calls == []
    assert cloud_runner._LLMOBS is None


@pytest.mark.parametrize("raw_value", _ENABLED_LLMOBS_VALUES)
def test_cloud_generate_enables_and_annotates_llmobs_when_enabled(monkeypatch, raw_value):
    stub = _install_stub_llmobs(monkeypatch)
    _set_llmobs_env(monkeypatch, raw_value)
    client = _RecordingClient()
    provider = cloud_runner.PROVIDERS["openai"]

    parsed, _, _ = cloud_runner.cloud_generate(
        provider=provider,
        model=provider.default_model,
        api_key="inert-test-key",
        meal_description="canary meal",
        client=client,
    )

    assert parsed == {"energy": 400, "protein": 30, "carb": 40, "fat": 12}
    assert len(stub.enable_calls) == 1
    assert len(stub.llm_calls) == 1
    assert len(stub.annotate_calls) == 1
    assert stub.exited_spans == 1
    assert cloud_runner._LLMOBS is stub


@pytest.mark.parametrize("raw_value", _DISABLED_LLMOBS_VALUES)
def test_provider_call_api_does_not_enable_llmobs_when_disabled(monkeypatch, raw_value):
    stub = _install_stub_llmobs(monkeypatch)
    _set_llmobs_env(monkeypatch, raw_value)
    monkeypatch.setattr(
        provider_mod,
        "_post_json",
        lambda url, body, timeout=180: {"response": '{"energy": 400, "protein": 30, "carb": 40, "fat": 12}'},
    )

    res = provider_mod.call_api(
        "",
        {"config": {"kind": "ollama", "base_url": "http://127.0.0.1:11434", "model": "stub-model"}},
        {"vars": {"meal_description": "canary meal"}},
    )

    assert "error" not in res
    assert json.loads(res["output"])["energy"] == 400
    assert stub.enable_calls == []
    assert cloud_runner._LLMOBS is None


@pytest.mark.parametrize("raw_value", _ENABLED_LLMOBS_VALUES)
def test_provider_call_api_enables_llmobs_when_enabled(monkeypatch, raw_value):
    stub = _install_stub_llmobs(monkeypatch)
    _set_llmobs_env(monkeypatch, raw_value)
    monkeypatch.setattr(
        provider_mod,
        "_post_json",
        lambda url, body, timeout=180: {"response": '{"energy": 400, "protein": 30, "carb": 40, "fat": 12}'},
    )

    res = provider_mod.call_api(
        "",
        {"config": {"kind": "ollama", "base_url": "http://127.0.0.1:11434", "model": "stub-model"}},
        {"vars": {"meal_description": "canary meal"}},
    )

    assert "error" not in res
    assert json.loads(res["output"])["energy"] == 400
    assert len(stub.enable_calls) == 1
    assert cloud_runner._LLMOBS is stub


@pytest.mark.parametrize("raw_value", ["0", "false"])
def test_offline_local_stub_http_server_never_enables_llmobs_when_disabled(monkeypatch, raw_value):
    stub = _install_stub_llmobs(monkeypatch)
    _set_llmobs_env(monkeypatch, raw_value)

    nutrition_payload = json.dumps({"energy": 400, "protein": 30, "carb": 40, "fat": 12})

    class _StubHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            if self.path == "/chat/completions":
                body = json.dumps({"choices": [{"message": {"content": nutrition_payload}}]}).encode()
            elif self.path == "/api/generate":
                body = json.dumps({"response": nutrition_payload}).encode()
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), _StubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        provider = cloud_runner.CloudProvider(
            name="local-stub",
            base_url=f"http://127.0.0.1:{port}",
            default_model="stub-model",
            api_key_env="OPENAI_API_KEY",
        )
        parsed, _, _ = cloud_runner.cloud_generate(
            provider=provider,
            model="stub-model",
            api_key="inert-test-key",
            meal_description="canary meal",
        )
        res = provider_mod.call_api(
            "",
            {"config": {"kind": "ollama", "base_url": f"http://127.0.0.1:{port}", "model": "stub-model"}},
            {"vars": {"meal_description": "canary meal"}},
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert parsed == {"energy": 400, "protein": 30, "carb": 40, "fat": 12}
    assert "error" not in res
    assert json.loads(res["output"]) == {"energy": 400, "protein": 30, "carb": 40, "fat": 12}
    assert stub.enable_calls == []
    assert cloud_runner._LLMOBS is None
