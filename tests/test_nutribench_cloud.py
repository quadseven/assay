"""Tests for the NutriBench cloud runner and provider (HTTP client reuse and LLMObs opt-in)."""

from __future__ import annotations

import json
import math
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import nutribench_core as core
import nutribench_http
import nutribench_judge as judge
import nutribench_provider as provider_mod
import nutribench_runner as base_runner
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
        self._lock = threading.Lock()
        self.calls: list[dict] = []
        self.closed = False

    @property
    def is_closed(self) -> bool:
        return self.closed

    def post(self, url: str, *, headers: dict, json: dict, timeout: float) -> _FakeResponse:
        with self._lock:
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
    client_kwargs: list[dict] = []

    def make_client(*args, **kwargs) -> _RecordingClient:
        client_kwargs.append(kwargs)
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
    limits = client_kwargs[0]["limits"]
    assert isinstance(limits, httpx.Limits)
    assert limits.max_connections == 100
    assert limits.max_keepalive_connections == 20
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
    """Verify Ollama call_api is a no-op for LLMObs when disabled."""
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
    assert stub.llm_calls == []
    assert stub.annotate_calls == []
    assert stub.exited_spans == 0
    assert cloud_runner._LLMOBS is None


@pytest.mark.parametrize("raw_value", _ENABLED_LLMOBS_VALUES)
def test_provider_call_api_enables_llmobs_when_enabled(monkeypatch, raw_value):
    """Verify Ollama call_api enters, annotates, and exits an LLMObs span when enabled."""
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
    assert stub.llm_calls == [
        {"model_name": "stub-model", "model_provider": "ollama", "name": "nutribench-extract"}
    ]
    assert len(stub.annotate_calls) == 1
    assert stub.annotate_calls[0]["tags"]["parse_ok"] == "true"
    assert stub.annotate_calls[0]["tags"]["kind"] == "ollama"
    assert "elapsed_s_bucket" in stub.annotate_calls[0]["tags"]
    assert stub.exited_spans == 1
    assert cloud_runner._LLMOBS is stub


@pytest.mark.parametrize("raw_value", _DISABLED_LLMOBS_VALUES)
def test_provider_call_api_cloud_does_not_enable_llmobs_when_disabled(monkeypatch, raw_value):
    """Verify cloud call_api is a no-op for LLMObs when disabled."""
    stub = _install_stub_llmobs(monkeypatch)
    _set_llmobs_env(monkeypatch, raw_value)
    client = _RecordingClient()
    monkeypatch.setattr(provider_mod, "get_http_client", lambda: client)
    monkeypatch.setenv("OPENAI_API_KEY", "inert-test-key")

    res = provider_mod.call_api(
        "",
        {"config": {"kind": "cloud", "provider": "openai", "model": "gpt-4o-mini"}},
        {"vars": {"meal_description": "canary meal"}},
    )

    assert "error" not in res
    assert json.loads(res["output"])["energy"] == 400
    assert stub.enable_calls == []
    assert stub.llm_calls == []
    assert stub.annotate_calls == []
    assert stub.exited_spans == 0
    assert cloud_runner._LLMOBS is None


def test_provider_call_api_cloud_emits_annotates_and_exits_llmobs_span(monkeypatch):
    """Verify cloud call_api enters, annotates, and exits an LLMObs span when enabled."""
    stub = _install_stub_llmobs(monkeypatch)
    _set_llmobs_env(monkeypatch, "1")
    client = _RecordingClient()
    monkeypatch.setattr(provider_mod, "get_http_client", lambda: client)
    monkeypatch.setenv("OPENAI_API_KEY", "inert-test-key")

    res = provider_mod.call_api(
        "",
        {"config": {"kind": "cloud", "provider": "openai", "model": "gpt-4o-mini", "thinking": False}},
        {"vars": {"meal_description": "grilled chicken bowl"}},
    )

    assert "error" not in res
    assert json.loads(res["output"])["energy"] == 400
    assert len(stub.enable_calls) == 1
    assert stub.llm_calls == [
        {"model_name": "gpt-4o-mini", "model_provider": "openai", "name": "nutribench-extract"}
    ]
    assert len(stub.annotate_calls) == 1
    annotation = stub.annotate_calls[0]
    assert annotation["input_data"][1] == {"role": "user", "content": "grilled chicken bowl"}
    assert '"energy": 400' in annotation["output_data"][0]["content"]
    assert annotation["tags"]["parse_ok"] == "true"
    assert annotation["tags"]["kind"] == "cloud"
    assert "elapsed_s_bucket" in annotation["tags"]
    assert stub.exited_spans == 1


@pytest.mark.parametrize("kind", ["ollama", "cloud"])
def test_provider_call_api_error_paths_annotate_and_exit_llmobs_span(monkeypatch, kind):
    """Verify cloud and Ollama errors return error dicts while annotating and closing the span."""
    stub = _install_stub_llmobs(monkeypatch)
    _set_llmobs_env(monkeypatch, "1")

    if kind == "ollama":

        def fail_post(url: str, body: dict, *, timeout: float = 180) -> dict:
            raise RuntimeError("ollama upstream 503")

        monkeypatch.setattr(provider_mod, "_post_json", fail_post)
        cfg = {"kind": "ollama", "base_url": "http://127.0.0.1:11434", "model": "stub-model"}
        expected_provider = "ollama"
        expected_error = "ollama upstream 503"
    else:

        class _FailingClient(_RecordingClient):
            def post(self, url: str, *, headers: dict, json: dict, timeout: float):
                raise RuntimeError("cloud upstream 502")

        monkeypatch.setattr(provider_mod, "get_http_client", lambda: _FailingClient())
        monkeypatch.setenv("OPENAI_API_KEY", "inert-test-key")
        cfg = {"kind": "cloud", "provider": "openai", "model": "gpt-4o-mini"}
        expected_provider = "openai"
        expected_error = "cloud upstream 502"

    res = provider_mod.call_api("", {"config": cfg}, {"vars": {"meal_description": "canary meal"}})

    assert res == {"error": expected_error}
    assert len(stub.llm_calls) == 1
    assert stub.llm_calls[0]["model_provider"] == expected_provider
    assert len(stub.annotate_calls) == 1
    annotation = stub.annotate_calls[0]
    assert expected_error in annotation["output_data"][0]["content"]
    assert annotation["tags"]["parse_ok"] == "false"
    assert annotation["tags"]["error"] == "true"
    assert "elapsed_s_bucket" in annotation["tags"]
    assert stub.exited_spans == 1


def test_llmobs_span_exits_cleanly_when_wrapped_block_raises(monkeypatch):
    """Verify llmobs_span always exits the span in finally even on unhandled exceptions."""
    stub = _install_stub_llmobs(monkeypatch)
    _set_llmobs_env(monkeypatch, "1")

    with (
        pytest.raises(RuntimeError, match="boom"),
        cloud_runner.llmobs_span(model_name="m", model_provider="p"),
    ):
        raise RuntimeError("boom")

    assert len(stub.llm_calls) == 1
    assert stub.exited_spans == 1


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


def test_cloud_runner_reexports_core_symbols():
    assert cloud_runner.CloudProvider is core.CloudProvider
    assert cloud_runner.PROVIDERS is core.PROVIDERS
    assert cloud_runner.TOLERANCE == core.TOLERANCE
    assert cloud_runner.within_tolerance is core.within_tolerance
    assert cloud_runner.get_http_client is nutribench_http.get_http_client
    assert cloud_runner.close_http_client is nutribench_http.close_http_client
    assert provider_mod.PROVIDERS is core.PROVIDERS


@pytest.mark.parametrize(
    ("provider_name", "enable_thinking", "expected"),
    [
        ("gemini", False, 800),
        ("gemini", True, 800),
        ("openai", False, 300),
        ("openai", True, 300),
        ("anthropic", False, 300),
        ("openrouter", False, 300),
        ("poolside", True, 2500),
        ("poolside", False, 300),
    ],
)
def test_select_cloud_max_tokens(provider_name, enable_thinking, expected):
    provider = core.PROVIDERS[provider_name]
    assert core.select_cloud_max_tokens(provider, enable_thinking=enable_thinking) == expected


def test_select_cloud_max_tokens_preserves_custom_non_reasoning_budget():
    custom = core.CloudProvider(
        name="custom-non-reasoning",
        base_url="https://api.example.com/v1",
        default_model="custom-model",
        api_key_env="CUSTOM_AUTH_ENV",
        is_reasoning_model=False,
        max_tokens=640,
    )
    assert core.select_cloud_max_tokens(custom, enable_thinking=False) == 640
    assert core.select_cloud_max_tokens(custom, enable_thinking=True) == 640


def test_build_cloud_request_gemini_gemma_merges_system_and_keeps_800_budget():
    url, headers, body, timeout_s = core.build_cloud_request(
        provider=core.PROVIDERS["gemini"],
        model="gemma-4-31b-it",
        api_key="example-auth",
        system_prompt="SYS",
        meal_description="1 bowl of oats",
        enable_thinking=False,
    )

    assert url == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert headers == {
        "Authorization": "Bearer example-auth",
        "Content-Type": "application/json",
    }
    assert timeout_s == 60.0
    assert body["max_tokens"] == 800
    assert body["temperature"] == 0
    assert "response_format" not in body
    assert "chat_template_kwargs" not in body
    assert body["messages"] == [
        {
            "role": "user",
            "content": "SYS\n\nMeal description:\n1 bowl of oats\n\nReturn the JSON now.",
        }
    ]


def test_build_cloud_request_gemini_non_gemma_keeps_system_role_and_omits_response_format():
    _, _, body, timeout_s = core.build_cloud_request(
        provider=core.PROVIDERS["gemini"],
        model="gemini-2.5-flash",
        api_key="example-auth",
        system_prompt="SYS",
        meal_description="2 eggs",
        enable_thinking=False,
    )

    assert timeout_s == 60.0
    assert body["max_tokens"] == 800
    assert "response_format" not in body
    assert "chat_template_kwargs" not in body
    assert body["messages"] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Meal description:\n2 eggs\n\nReturn the JSON now."},
    ]


@pytest.mark.parametrize(
    ("enable_thinking", "expected_max_tokens", "expected_timeout"),
    [
        (True, 2500, 180.0),
        (False, 300, 60.0),
    ],
)
def test_build_cloud_request_poolside_gates_chat_template_kwargs_and_budget(
    enable_thinking, expected_max_tokens, expected_timeout
):
    url, _, body, timeout_s = core.build_cloud_request(
        provider=core.PROVIDERS["poolside"],
        model="poolside/laguna-m.1",
        api_key="example-auth",
        system_prompt="SYS",
        meal_description="grilled salmon",
        enable_thinking=enable_thinking,
    )

    assert url == "https://inference.poolside.ai/v1/chat/completions"
    assert timeout_s == expected_timeout
    assert body["max_tokens"] == expected_max_tokens
    assert body["chat_template_kwargs"] == {"enable_thinking": enable_thinking}
    assert body["response_format"] == {"type": "json_object"}


def test_build_cloud_request_anthropic_and_openrouter_headers_and_url_normalization():
    _, _, anthropic_body, _ = core.build_cloud_request(
        provider=core.PROVIDERS["anthropic"],
        model="claude-haiku-4-5-20251001",
        api_key="example-auth",
        system_prompt="SYS",
        meal_description="apple",
        enable_thinking=False,
    )
    assert "response_format" not in anthropic_body
    assert "chat_template_kwargs" not in anthropic_body

    _, openrouter_headers, openrouter_body, _ = core.build_cloud_request(
        provider=core.PROVIDERS["openrouter"],
        model=core.PROVIDERS["openrouter"].default_model,
        api_key="example-auth",
        system_prompt="SYS",
        meal_description="apple",
        enable_thinking=False,
    )
    assert "HTTP-Referer" in openrouter_headers
    assert openrouter_headers["X-Title"] == "assay-nutribench-eval"
    assert openrouter_body["response_format"] == {"type": "json_object"}

    trailing_slash_provider = core.CloudProvider(
        name="custom",
        base_url="https://api.example.com/v1/",
        default_model="demo",
        api_key_env="CUSTOM_AUTH_ENV",
    )
    url, _, _, _ = core.build_cloud_request(
        provider=trailing_slash_provider,
        model="demo",
        api_key="example-auth",
        system_prompt="SYS",
        meal_description="apple",
    )
    assert url == "https://api.example.com/v1/chat/completions"


@pytest.mark.parametrize(
    "malformed_payload",
    [
        None,
        [],
        "not-a-dict",
        123,
        {},
        {"choices": []},
        {"choices": None},
        {"choices": "bad"},
        {"choices": [None]},
        {"choices": [{}]},
        {"choices": [{"message": None}]},
        {"choices": [{"message": "not-a-dict"}]},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": 42}}]},
        {"choices": [{"message": {"content": ["list", "content"]}}]},
        {"choices": [{"message": {"content": "", "reasoning_content": None}}]},
        {"choices": [{"message": {"content": "", "reasoning_content": 999}}]},
    ],
)
def test_extract_cloud_text_handles_malformed_and_missing_payloads(malformed_payload):
    assert core.extract_cloud_text(malformed_payload, is_reasoning_model=False) == ""
    assert core.extract_cloud_text(malformed_payload, is_reasoning_model=True) == ""


def test_extract_cloud_text_strips_thought_blocks_fences_and_reasoning_fallback():
    thought_and_fence = {
        "choices": [
            {
                "message": {
                    "content": '<thought>step 1\nstep 2</thought>\n```json\n{"energy": 450, "protein": 30, "carb": 50, "fat": 10}\n```'
                }
            }
        ]
    }
    assert (
        core.extract_cloud_text(thought_and_fence) == '{"energy": 450, "protein": 30, "carb": 50, "fat": 10}'
    )

    unclosed_thought = {
        "choices": [
            {
                "message": {
                    "content": '<thought>still thinking... {"energy": 200, "protein": 10, "carb": 20, "fat": 5}'
                }
            }
        ]
    }
    assert core.extract_cloud_text(unclosed_thought) == '{"energy": 200, "protein": 10, "carb": 20, "fat": 5}'

    reasoning_only = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "reasoning_content": 'estimate: {"energy": 320, "protein": 25, "carb": 30, "fat": 9}',
                }
            }
        ]
    }
    assert core.extract_cloud_text(reasoning_only, is_reasoning_model=False) == ""
    assert (
        core.extract_cloud_text(reasoning_only, is_reasoning_model=True)
        == '{"energy": 320, "protein": 25, "carb": 30, "fat": 9}'
    )


@pytest.mark.parametrize(
    ("provider_name", "model", "thinking"),
    [
        ("gemini", "gemma-4-31b-it", False),
        ("poolside", "poolside/laguna-m.1", True),
        ("poolside", "poolside/laguna-m.1", False),
        ("anthropic", "claude-haiku-4-5-20251001", False),
    ],
)
def test_cloud_runner_and_provider_send_identical_requests_and_extract_same_text(
    monkeypatch, provider_name, model, thinking
):
    provider = core.PROVIDERS[provider_name]
    monkeypatch.setenv(provider.api_key_env, "example-auth")
    raw_content = (
        '<thought>reasoning</thought>\n```json\n{"energy": 510, "protein": 35, "carb": 45, "fat": 18}\n```'
    )

    runner_client = _RecordingClient(contents=[raw_content])
    provider_client = _RecordingClient(contents=[raw_content])

    runner_parsed, _, runner_text = cloud_runner.cloud_generate(
        provider=provider,
        model=model,
        api_key="example-auth",
        meal_description="chicken burrito",
        enable_thinking=thinking,
        retry=False,
        client=runner_client,
    )
    provider_text, _ = provider_mod._cloud_call(
        provider_name=provider_name,
        model=model,
        meal="chicken burrito",
        thinking=thinking,
        client=provider_client,
    )

    assert len(runner_client.calls) == 1
    assert len(provider_client.calls) == 1
    assert provider_client.calls[0] == runner_client.calls[0]
    assert provider_text == runner_text == '{"energy": 510, "protein": 35, "carb": 45, "fat": 18}'
    assert runner_parsed == {"energy": 510, "protein": 35, "carb": 45, "fat": 18}


def test_provider_ollama_uses_runner_system_prompt_and_forwards_optional_think(monkeypatch):
    seen_bodies: list[dict] = []

    def fake_post(url: str, body: dict, *, timeout: float) -> dict:
        seen_bodies.append(body)
        return {"response": '{"energy": 300, "protein": 20, "carb": 30, "fat": 10}'}

    monkeypatch.setattr(provider_mod, "_post_json", fake_post)

    res_default = provider_mod.call_api(
        "",
        {"config": {"kind": "ollama", "base_url": "http://127.0.0.1:11434", "model": "stub-model"}},
        {"vars": {"meal_description": "turkey sandwich"}},
    )
    res_no_think = provider_mod.call_api(
        "",
        {
            "config": {
                "kind": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "stub-model",
                "think": False,
            }
        },
        {"vars": {"meal_description": "turkey sandwich"}},
    )

    assert "error" not in res_default
    assert "error" not in res_no_think
    assert len(seen_bodies) == 2
    assert seen_bodies[0]["prompt"].startswith(base_runner.SYSTEM_PROMPT)
    assert "think" not in seen_bodies[0]
    assert seen_bodies[1]["prompt"].startswith(base_runner.SYSTEM_PROMPT)
    assert seen_bodies[1]["think"] is False


def test_cloud_runner_pass_rate_denominator_matches_judge_with_parse_failures(monkeypatch, capsys):
    rows = [
        {"meal_description": f"meal {i}", "energy": 400.0, "protein": 30.0, "carb": 40.0, "fat": 12.0}
        for i in range(10)
    ]
    raw_outputs = ["not valid json"] * 8 + ['{"energy": 400, "protein": 30, "carb": 40, "fat": 12}'] * 2

    class _PerRowClient(_RecordingClient):
        def __init__(self, outputs_by_meal: dict[str, str]) -> None:
            super().__init__()
            self._outputs_by_meal = outputs_by_meal

        def post(self, url: str, *, headers: dict, json: dict, timeout: float) -> _FakeResponse:
            with self._lock:
                self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            user_content = json["messages"][-1]["content"]
            meal = user_content.split("Meal description:\n", 1)[1].split("\n\nReturn", 1)[0]
            return _FakeResponse(self._outputs_by_meal[meal])

    outputs_by_meal = {row["meal_description"]: raw for row, raw in zip(rows, raw_outputs, strict=True)}
    monkeypatch.setattr(cloud_runner.httpx, "Client", lambda *args, **kwargs: _PerRowClient(outputs_by_meal))
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: rows)
    monkeypatch.setattr(
        sys, "argv", ["nutribench_runner_cloud.py", "--provider", "openai", "--max-rows", "10"]
    )

    assert cloud_runner.main() == 0
    out = capsys.readouterr().out
    assert "parse rate: 20.0%  (2/10)" in out
    for axis in core.AXES:
        assert f"{axis:8s}   20.0%" in out

    # Confirm exact parity with nutribench_judge.get_assert mean pass rate (20.0%).
    judge_passes = [
        judge.get_assert(
            raw,
            {
                "vars": {
                    "expected_energy": row["energy"],
                    "expected_protein": row["protein"],
                    "expected_carb": row["carb"],
                    "expected_fat": row["fat"],
                }
            },
        )["pass"]
        for row, raw in zip(rows, raw_outputs, strict=True)
    ]
    assert sum(judge_passes) / len(judge_passes) == pytest.approx(0.20)


def test_cloud_runner_handles_negative_zero_target_and_bad_axis_values_without_crashing(monkeypatch, capsys):
    rows = [
        {"meal_description": "zero-fat meal", "energy": 100.0, "protein": 10.0, "carb": 15.0, "fat": 0.0},
        {"meal_description": "bad-axis meal", "energy": 200.0, "protein": 20.0, "carb": 25.0, "fat": 0.0},
        {"meal_description": "nan-inf meal", "energy": 300.0, "protein": 30.0, "carb": 35.0, "fat": 10.0},
    ]
    parsed_outputs = [
        {"energy": 100.0, "protein": 10.0, "carb": 15.0, "fat": -5.0},
        {"energy": None, "protein": "twenty", "carb": 25.0},
        {"energy": math.nan, "protein": math.inf, "carb": 35.0, "fat": 10.0},
    ]

    outputs_by_meal = {
        row["meal_description"]: out_dict for row, out_dict in zip(rows, parsed_outputs, strict=True)
    }

    def fake_cloud_generate(**kwargs):
        return outputs_by_meal[kwargs["meal_description"]], 0.25, "stub"

    monkeypatch.setattr(cloud_runner, "cloud_generate", fake_cloud_generate)
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: rows)
    monkeypatch.setattr(
        sys, "argv", ["nutribench_runner_cloud.py", "--provider", "openai", "--max-rows", "3"]
    )

    assert cloud_runner.main() == 0
    out = capsys.readouterr().out
    assert "parse rate: 100.0%  (3/3)" in out
    assert "pred=N/A" in out
    assert "e=ok p=ok c=ok f=X" in out
    assert "e=X p=X c=ok f=X" in out
    assert "e=X p=X c=ok f=ok" in out
    assert "nan" not in out.lower()
    assert "inf" not in out.lower()


def test_within_tolerance_and_judge_parity_on_zero_target_and_bad_axis_values():
    # Negative prediction at actual=0 fails while 0.0 and 5.0 pass.
    assert core.within_tolerance(0.0, -5.0) is False
    assert core.within_tolerance(0.0, 0.0) is True
    assert core.within_tolerance(0.0, 5.0) is True

    # Parity check with nutribench_judge on JSON-serializable bad values (missing, null, string, negative).
    judge_res_neg = judge.get_assert(
        json.dumps({"energy": 100, "protein": 10, "carb": 15, "fat": -5}),
        {"vars": {"expected_energy": 100, "expected_protein": 10, "expected_carb": 15, "expected_fat": 0}},
    )
    assert judge_res_neg["pass"] is False
    assert judge_res_neg["score"] == pytest.approx(0.75)

    judge_res_bad = judge.get_assert(
        json.dumps({"energy": None, "protein": "twenty", "carb": 25}),
        {"vars": {"expected_energy": 200, "expected_protein": 20, "expected_carb": 25, "expected_fat": 0}},
    )
    assert judge_res_bad["pass"] is False
    assert judge_res_bad["score"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    "bad_meal",
    [
        "",
        "   \t\n  ",
        "\x00\x07\x1b",
        "x" * 5000,
        None,
        123,
    ],
    ids=["empty", "whitespace", "control-only", "oversized", "none", "non-string"],
)
def test_build_cloud_request_rejects_invalid_meal_descriptions(bad_meal):
    with pytest.raises(ValueError, match="meal_description"):
        core.build_cloud_request(
            provider=core.PROVIDERS["openai"],
            model="gpt-4o-mini",
            api_key="example-auth",
            system_prompt="SYS",
            meal_description=bad_meal,
        )


def test_build_cloud_request_strips_control_chars_from_meal_description():
    _, _, body, _ = core.build_cloud_request(
        provider=core.PROVIDERS["openai"],
        model="gpt-4o-mini",
        api_key="example-auth",
        system_prompt="SYS",
        meal_description="  grilled\x00 chicken\x1b[31m\r\nwith\trice\x7f  ",
    )
    user_content = body["messages"][1]["content"]
    assert user_content == "Meal description:\ngrilled chicken[31m\nwith\trice\n\nReturn the JSON now."


def test_cloud_generate_validates_and_sanitizes_meal_description_before_request():
    client = _RecordingClient(contents=['{"energy": 400, "protein": 30, "carb": 40, "fat": 12}'])

    with pytest.raises(ValueError, match="meal_description"):
        cloud_runner.cloud_generate(
            provider=core.PROVIDERS["openai"],
            model="gpt-4o-mini",
            api_key="example-auth",
            meal_description="   ",
            client=client,
        )
    assert client.calls == []

    parsed, _, _ = cloud_runner.cloud_generate(
        provider=core.PROVIDERS["openai"],
        model="gpt-4o-mini",
        api_key="example-auth",
        meal_description="oatmeal\x00 with\x07 berries\r\n",
        client=client,
    )
    assert parsed == {"energy": 400, "protein": 30, "carb": 40, "fat": 12}
    assert len(client.calls) == 1
    sent_user_msg = client.calls[0]["json"]["messages"][1]["content"]
    assert "\x00" not in sent_user_msg
    assert "\x07" not in sent_user_msg
    assert "oatmeal with berries" in sent_user_msg


def test_provider_call_api_returns_error_for_oversized_meal_description(monkeypatch):
    client = _RecordingClient(contents=[])
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(provider_mod, "get_http_client", lambda: client)
    res = provider_mod.call_api(
        "",
        {"config": {"kind": "cloud", "provider": "openai", "model": "gpt-4o-mini"}},
        {"vars": {"meal_description": "a" * 5000}},
    )
    assert "error" in res
    assert "meal_description" in res["error"]
    assert client.calls == []


def _sample_rows(count: int) -> list[dict]:
    return [
        {
            "meal_description": f"meal {i}",
            "energy": 100.0 * (i + 1),
            "protein": 10.0 * (i + 1),
            "carb": 20.0 * (i + 1),
            "fat": 5.0 * (i + 1),
        }
        for i in range(count)
    ]


def test_cloud_runner_concurrency_bounds_in_flight_requests(monkeypatch, capsys):
    rows = _sample_rows(9)
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    first_wave = threading.Barrier(3, timeout=5)

    def fake_cloud_generate(**kwargs):
        nonlocal in_flight, max_in_flight
        idx = int(kwargs["meal_description"].split()[1])
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        if idx < 3:
            first_wave.wait()
        time.sleep(0.01)
        with lock:
            in_flight -= 1
        return {"energy": 400, "protein": 30, "carb": 40, "fat": 12}, 0.1, "stub"

    monkeypatch.setattr(cloud_runner, "cloud_generate", fake_cloud_generate)
    monkeypatch.setattr(cloud_runner.httpx, "Client", lambda *args, **kwargs: _RecordingClient())
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: rows)
    monkeypatch.setattr(
        sys,
        "argv",
        ["nutribench_runner_cloud.py", "--provider", "openai", "--max-rows", "9", "--concurrency", "3"],
    )

    assert cloud_runner.main() == 0
    assert 1 < max_in_flight <= 3
    assert "parse rate: 100.0%  (9/9)" in capsys.readouterr().out


def test_cloud_runner_scales_httpx_limits_for_high_concurrency(monkeypatch):
    seen_limits: list[httpx.Limits] = []

    def make_client(*args, **kwargs) -> _RecordingClient:
        seen_limits.append(kwargs["limits"])
        return _RecordingClient()

    monkeypatch.setattr(cloud_runner.httpx, "Client", make_client)
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: _sample_rows(2))
    monkeypatch.setattr(
        sys,
        "argv",
        ["nutribench_runner_cloud.py", "--provider", "openai", "--max-rows", "2", "--concurrency", "150"],
    )

    assert cloud_runner.main() == 0
    assert len(seen_limits) == 1
    assert seen_limits[0].max_connections == 150
    assert seen_limits[0].max_keepalive_connections == 150


def test_cloud_runner_preserves_row_order_when_later_rows_finish_first(monkeypatch, capsys):
    rows = _sample_rows(4)
    wait_for = {0: threading.Event(), 1: threading.Event()}
    signal_on = {3: wait_for[0], 2: wait_for[1]}
    completion_order: list[str] = []
    order_lock = threading.Lock()
    enforce_reverse = False

    def fake_cloud_generate(**kwargs):
        meal = kwargs["meal_description"]
        idx = int(meal.split()[1])
        if enforce_reverse and idx in wait_for:
            assert wait_for[idx].wait(timeout=5)
        scale = idx + 1
        parsed = {"energy": 100.0 * scale, "protein": 10.0 * scale, "carb": 20.0 * scale, "fat": 5.0 * scale}
        with order_lock:
            completion_order.append(meal)
        if enforce_reverse and idx in signal_on:
            signal_on[idx].set()
        return parsed, 0.1 * scale, "stub"

    monkeypatch.setattr(cloud_runner, "cloud_generate", fake_cloud_generate)
    monkeypatch.setattr(cloud_runner.httpx, "Client", lambda *args, **kwargs: _RecordingClient())
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: rows)

    monkeypatch.setattr(
        sys,
        "argv",
        ["nutribench_runner_cloud.py", "--provider", "openai", "--max-rows", "4", "--concurrency", "1"],
    )
    assert cloud_runner.main() == 0
    serial_out = capsys.readouterr().out

    completion_order.clear()
    enforce_reverse = True
    monkeypatch.setattr(
        sys,
        "argv",
        ["nutribench_runner_cloud.py", "--provider", "openai", "--max-rows", "4", "--concurrency", "4"],
    )
    assert cloud_runner.main() == 0
    concurrent_out = capsys.readouterr().out

    assert completion_order.index("meal 3") < completion_order.index("meal 0")
    assert completion_order.index("meal 2") < completion_order.index("meal 1")
    assert concurrent_out == serial_out


def test_cloud_runner_concurrency_one_runs_serially_without_thread_pool(monkeypatch, capsys):
    main_tid = threading.get_ident()
    seen_tids: list[int] = []

    def forbid_pool(*args, **kwargs):
        raise AssertionError("ThreadPoolExecutor must not be created when --concurrency 1")

    def fake_cloud_generate(**kwargs):
        seen_tids.append(threading.get_ident())
        return {"energy": 100, "protein": 10, "carb": 20, "fat": 5}, 0.1, "stub"

    monkeypatch.setattr(core.concurrent.futures, "ThreadPoolExecutor", forbid_pool)
    monkeypatch.setattr(cloud_runner, "cloud_generate", fake_cloud_generate)
    monkeypatch.setattr(cloud_runner.httpx, "Client", lambda *args, **kwargs: _RecordingClient())
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: _sample_rows(3))
    monkeypatch.setattr(
        sys,
        "argv",
        ["nutribench_runner_cloud.py", "--provider", "openai", "--max-rows", "3", "--concurrency", "1"],
    )

    assert cloud_runner.main() == 0
    assert seen_tids == [main_tid, main_tid, main_tid]
    assert "parse rate: 100.0%  (3/3)" in capsys.readouterr().out


@pytest.mark.parametrize("bad_value", ["0", "-1"])
def test_cloud_runner_rejects_invalid_concurrency(monkeypatch, capsys, bad_value):
    load_called = False

    def fail_load_split(*args, **kwargs):
        nonlocal load_called
        load_called = True
        return []

    monkeypatch.setattr(cloud_runner, "load_split", fail_load_split)
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(
        sys,
        "argv",
        ["nutribench_runner_cloud.py", "--provider", "openai", "--concurrency", bad_value],
    )

    with pytest.raises(SystemExit) as exc_info:
        cloud_runner.main()

    assert exc_info.value.code == 2
    assert "--concurrency" in capsys.readouterr().err
    assert load_called is False


def test_cloud_runner_handles_empty_rows_with_concurrency(monkeypatch, capsys):
    def forbid_pool(*args, **kwargs):
        raise AssertionError("ThreadPoolExecutor must not be created for empty rows")

    monkeypatch.setattr(core.concurrent.futures, "ThreadPoolExecutor", forbid_pool)
    monkeypatch.setattr(cloud_runner.httpx, "Client", lambda *args, **kwargs: _RecordingClient())
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: [])
    monkeypatch.setattr(
        sys,
        "argv",
        ["nutribench_runner_cloud.py", "--provider", "openai", "--max-rows", "0", "--concurrency", "4"],
    )

    assert cloud_runner.main() == 0
    assert "parse rate: 0.0%  (0/0)" in capsys.readouterr().out


def test_maybe_init_llmobs_is_thread_safe_under_concurrent_calls(monkeypatch):
    stub = _install_stub_llmobs(monkeypatch)
    _set_llmobs_env(monkeypatch, "1")
    orig_enable = stub.enable
    enable_lock = threading.Lock()

    def slow_enable(**kwargs) -> None:
        time.sleep(0.02)
        with enable_lock:
            orig_enable(**kwargs)

    monkeypatch.setattr(stub, "enable", slow_enable)
    barrier = threading.Barrier(8, timeout=5)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait()
            cloud_runner._maybe_init_llmobs()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert errors == []
    assert len(stub.enable_calls) == 1
    assert cloud_runner._LLMOBS is stub


def test_cloud_runner_parse_retry_runs_concurrently_without_blocking_other_rows(monkeypatch, capsys):
    rows = _sample_rows(2)
    row0_attempts = 0
    row0_lock = threading.Lock()
    row1_finished = threading.Event()

    class _RetryConcurrentClient(_RecordingClient):
        def post(self, url: str, *, headers: dict, json: dict, timeout: float) -> _FakeResponse:
            nonlocal row0_attempts
            user_content = json["messages"][-1]["content"]
            if "meal 0" in user_content:
                with row0_lock:
                    row0_attempts += 1
                    attempt = row0_attempts
                if attempt == 1:
                    return _FakeResponse("not valid json")
                assert row1_finished.wait(timeout=5), "row 1 was blocked by row 0 retry"
                return _FakeResponse('{"energy": 100, "protein": 10, "carb": 20, "fat": 5}')
            row1_finished.set()
            return _FakeResponse('{"energy": 200, "protein": 20, "carb": 40, "fat": 10}')

    monkeypatch.setattr(cloud_runner.httpx, "Client", lambda *args, **kwargs: _RetryConcurrentClient())
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: rows)
    monkeypatch.setattr(
        sys,
        "argv",
        ["nutribench_runner_cloud.py", "--provider", "openai", "--max-rows", "2", "--concurrency", "2"],
    )

    assert cloud_runner.main() == 0
    out = capsys.readouterr().out
    assert row0_attempts == 2
    assert "parse rate: 100.0%  (2/2)" in out
    assert out.index("  1/2 ") < out.index("  2/2 ")
    assert "g=100 pred=100" in out
    assert "g=200 pred=200" in out


@pytest.mark.parametrize(("row_count", "concurrency", "expected_cap"), [(6, 3, 3), (2, 8, 2)])
def test_iter_row_results_gates_shared_client_calls_with_semaphore(
    monkeypatch, row_count, concurrency, expected_cap
):
    rows = _sample_rows(row_count)
    created: list[dict[str, int]] = []
    real_semaphore = threading.Semaphore

    class _TrackingSemaphore(real_semaphore):
        def __init__(self, value: int = 1) -> None:
            super().__init__(value)
            self._lock = threading.Lock()
            self._stats = {"capacity": value, "acquires": 0, "releases": 0, "active": 0, "max_active": 0}
            if value > 0:
                created.append(self._stats)

        def __enter__(self) -> _TrackingSemaphore:
            self.acquire()
            with self._lock:
                self._stats["acquires"] += 1
                self._stats["active"] += 1
                self._stats["max_active"] = max(self._stats["max_active"], self._stats["active"])
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            with self._lock:
                self._stats["active"] -= 1
                self._stats["releases"] += 1
            self.release()

    def fake_cloud_generate(**kwargs):
        time.sleep(0.01)
        return {"energy": 100, "protein": 10, "carb": 20, "fat": 5}, 0.1, kwargs["meal_description"]

    monkeypatch.setattr(cloud_runner.threading, "Semaphore", _TrackingSemaphore)
    monkeypatch.setattr(cloud_runner, "cloud_generate", fake_cloud_generate)

    results = list(
        cloud_runner._iter_row_results(
            rows,
            provider=core.PROVIDERS["openai"],
            model="gpt-4o-mini",
            api_key="example-auth",
            enable_thinking=False,
            concurrency=concurrency,
            client=_RecordingClient(),
        )
    )

    assert [raw for _, _, raw in results] == [row["meal_description"] for row in rows]
    assert len(created) == 1
    stats = created[0]
    assert stats["capacity"] == expected_cap
    assert stats["acquires"] == row_count
    assert stats["releases"] == row_count
    assert stats["active"] == 0
    assert 1 <= stats["max_active"] <= expected_cap


def _make_httpx_status_error(status_code: int, *, retry_after: str | None = None) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    resp = httpx.Response(status_code, headers=headers, request=req)
    return httpx.HTTPStatusError(f"HTTP {status_code}", request=req, response=resp)


@pytest.mark.parametrize(
    ("exc", "expected_delay"),
    [
        (_make_httpx_status_error(429, retry_after="1.5"), 1.5),
        (_make_httpx_status_error(500), 0.2),
        (_make_httpx_status_error(502), 0.2),
        (_make_httpx_status_error(503, retry_after="2"), 2.0),
        (_make_httpx_status_error(504), 0.2),
        (httpx.ReadTimeout("read timed out"), 0.2),
        (httpx.ConnectError("connection refused"), 0.2),
    ],
)
def test_cloud_generate_retries_transient_http_and_network_errors(monkeypatch, exc, expected_delay):
    sleeps: list[float] = []
    monkeypatch.setattr(core.time, "sleep", sleeps.append)

    class _FlakyClient(_RecordingClient):
        def post(self, url: str, *, headers: dict, json: dict, timeout: float) -> _FakeResponse:
            with self._lock:
                self.calls.append({"url": url})
                attempt = len(self.calls)
            if attempt == 1:
                raise exc
            return _FakeResponse('{"energy": 400, "protein": 30, "carb": 40, "fat": 12}')

    client = _FlakyClient()
    parsed, elapsed, _ = cloud_runner.cloud_generate(
        provider=core.PROVIDERS["openai"],
        model="gpt-4o-mini",
        api_key="example-auth",
        meal_description="chicken and rice",
        client=client,
        retry_policy=core.RetryPolicy(max_attempts=3, base_delay_s=0.2, max_delay_s=5.0, jitter_ratio=0.0),
    )

    assert parsed == {"energy": 400, "protein": 30, "carb": 40, "fat": 12}
    assert elapsed >= 0.0
    assert len(client.calls) == 2
    assert sleeps == [pytest.approx(expected_delay)]


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_cloud_generate_does_not_retry_non_transient_client_errors(monkeypatch, status_code):
    sleeps: list[float] = []
    monkeypatch.setattr(core.time, "sleep", sleeps.append)

    class _ClientErrorClient(_RecordingClient):
        def post(self, url: str, *, headers: dict, json: dict, timeout: float) -> _FakeResponse:
            with self._lock:
                self.calls.append({"url": url})
            raise _make_httpx_status_error(status_code, retry_after="1")

    client = _ClientErrorClient()
    parsed, _, raw = cloud_runner.cloud_generate(
        provider=core.PROVIDERS["openai"],
        model="gpt-4o-mini",
        api_key="example-auth",
        meal_description="oatmeal",
        client=client,
    )

    assert parsed is None
    assert raw.startswith(f"http_error: HTTP {status_code}")
    assert len(client.calls) == 1
    assert sleeps == []


def test_cloud_generate_measures_real_elapsed_time_on_initial_transport_error(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(cloud_runner.time, "time", lambda: now[0])

    class _FailingClient(_RecordingClient):
        def post(self, url: str, *, headers: dict, json: dict, timeout: float) -> _FakeResponse:
            now[0] += 0.42
            raise httpx.ConnectError("connection reset")

    parsed, elapsed, raw = cloud_runner.cloud_generate(
        provider=core.PROVIDERS["openai"],
        model="gpt-4o-mini",
        api_key="example-auth",
        meal_description="toast",
        client=_FailingClient(),
        retry_policy=core.RetryPolicy(max_attempts=1),
    )

    assert parsed is None
    assert elapsed == pytest.approx(0.42)
    assert raw.startswith("http_error:")


def test_cloud_generate_preserves_partial_json_when_strict_retry_hits_transport_error(monkeypatch, caplog):
    monkeypatch.setattr(core.time, "sleep", lambda _: None)

    class _PartialThen429Client(_RecordingClient):
        def post(self, url: str, *, headers: dict, json: dict, timeout: float) -> _FakeResponse:
            with self._lock:
                self.calls.append({"url": url})
                attempt = len(self.calls)
            if attempt == 1:
                return _FakeResponse('{"energy": 400, "protein": 30}')
            raise _make_httpx_status_error(429)

    client = _PartialThen429Client()
    with caplog.at_level("WARNING", logger="assay.nutrition.nutribench_cloud"):
        parsed, elapsed, raw = cloud_runner.cloud_generate(
            provider=core.PROVIDERS["openai"],
            model="gpt-4o-mini",
            api_key="example-auth",
            meal_description="salad bowl",
            client=client,
            retry_policy=core.RetryPolicy(
                max_attempts=2, base_delay_s=0.01, max_delay_s=0.05, jitter_ratio=0.0
            ),
        )

    assert parsed == {"energy": 400, "protein": 30}
    assert elapsed >= 0.0
    assert raw == '{"energy": 400, "protein": 30}'
    assert len(client.calls) == 3  # 1 initial + 2 failed strict-retry attempts
    assert any("preserving partial first-attempt JSON" in rec.message for rec in caplog.records)


def test_cloud_runner_separates_transport_errors_from_rates_and_latencies(monkeypatch, capsys):
    rows = [
        {"meal_description": f"meal {i}", "energy": 400.0, "protein": 30.0, "carb": 40.0, "fat": 12.0}
        for i in range(4)
    ]

    def fake_cloud_generate(**kwargs):
        idx = int(kwargs["meal_description"].split()[1])
        if idx in (1, 3):
            return None, 99.0, "http_error: HTTP 429 Too Many Requests"
        return {"energy": 400, "protein": 30, "carb": 40, "fat": 12}, 2.0, '{"energy": 400}'

    monkeypatch.setattr(cloud_runner, "cloud_generate", fake_cloud_generate)
    monkeypatch.setattr(cloud_runner.httpx, "Client", lambda *args, **kwargs: _RecordingClient())
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: rows)
    monkeypatch.setattr(
        sys,
        "argv",
        ["nutribench_runner_cloud.py", "--provider", "openai", "--max-rows", "4", "--concurrency", "4"],
    )

    assert cloud_runner.main() == 1
    out = capsys.readouterr().out
    assert "HTTP-ERROR" in out
    assert "PARSE-FAIL" not in out
    assert "parse rate: 100.0%  (2/2)" in out
    assert "transport errors: 2" in out
    for axis in core.AXES:
        assert f"{axis:8s}  100.0%" in out
    assert "p95 latency: 2.0s" in out
    assert "mean latency: 2.0s" in out


def test_cloud_runner_concurrent_rate_limit_burst_recovers_all_rows(monkeypatch, capsys):
    rows = [
        {"meal_description": f"meal {i}", "energy": 400.0, "protein": 30.0, "carb": 40.0, "fat": 12.0}
        for i in range(8)
    ]
    seen_per_meal: dict[str, int] = {}
    seen_lock = threading.Lock()

    class _Burst429Client(_RecordingClient):
        def post(self, url: str, *, headers: dict, json: dict, timeout: float) -> _FakeResponse:
            user_content = json["messages"][-1]["content"]
            meal = user_content.split("Meal description:\n", 1)[1].split("\n\nReturn", 1)[0]
            with seen_lock:
                seen_per_meal[meal] = seen_per_meal.get(meal, 0) + 1
                count = seen_per_meal[meal]
            if count == 1:
                raise _make_httpx_status_error(429, retry_after="0.005")
            return _FakeResponse('{"energy": 400, "protein": 30, "carb": 40, "fat": 12}')

    monkeypatch.setattr(cloud_runner.httpx, "Client", lambda *args, **kwargs: _Burst429Client())
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: rows)
    monkeypatch.setattr(
        sys,
        "argv",
        ["nutribench_runner_cloud.py", "--provider", "openai", "--max-rows", "8", "--concurrency", "4"],
    )

    assert cloud_runner.main() == 0
    out = capsys.readouterr().out
    assert "parse rate: 100.0%  (8/8)" in out
    assert "transport errors:" not in out
    assert all(count == 2 for count in seen_per_meal.values())


def test_cloud_runner_checkpoint_resumes_completed_rows_and_retries_transport_errors(
    monkeypatch, tmp_path, capsys
):
    """Verify --checkpoint persists non-error cloud rows, skips them on resume, and retries transport errors."""
    rows = [
        {"meal_description": f"meal {i}", "energy": 400.0, "protein": 30.0, "carb": 40.0, "fat": 12.0}
        for i in range(3)
    ]
    ckpt_path = tmp_path / "cloud.checkpoint.jsonl"
    ok_raw = '{"energy": 400, "protein": 30, "carb": 40, "fat": 12}'
    first_meals: list[str] = []

    def fail_on_second(**kwargs):
        meal = kwargs["meal_description"]
        first_meals.append(meal)
        if meal == "meal 1":
            return None, 0.5, "http_error: HTTP 503 Service Unavailable"
        return json.loads(ok_raw), 0.4, ok_raw

    monkeypatch.setattr(cloud_runner, "cloud_generate", fail_on_second)
    monkeypatch.setattr(cloud_runner.httpx, "Client", lambda *args, **kwargs: _RecordingClient())
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: rows)
    argv = [
        "nutribench_runner_cloud.py",
        "--provider",
        "openai",
        "--max-rows",
        "3",
        "--concurrency",
        "2",
        "--checkpoint",
        str(ckpt_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    assert cloud_runner.main() == 1
    assert sorted(first_meals) == ["meal 0", "meal 1", "meal 2"]

    resume_meals: list[str] = []

    def succeed_remaining(**kwargs):
        meal = kwargs["meal_description"]
        resume_meals.append(meal)
        return json.loads(ok_raw), 0.3, ok_raw

    monkeypatch.setattr(cloud_runner, "cloud_generate", succeed_remaining)
    assert cloud_runner.main() == 0
    assert resume_meals == ["meal 1"]
    assert "parse rate: 100.0%  (3/3)" in capsys.readouterr().out


def test_cloud_runner_checkpoint_metadata_mismatch_and_truncated_tail(monkeypatch, tmp_path, capsys):
    """Verify CheckpointError on metadata mismatch and crash-safe truncated-tail recovery."""
    import checkpoint as checkpoint_mod

    rows = [
        {"meal_description": f"meal {i}", "energy": 400.0, "protein": 30.0, "carb": 40.0, "fat": 12.0}
        for i in range(3)
    ]
    ckpt_path = tmp_path / "cloud_tail.checkpoint.jsonl"
    ok_raw = '{"energy": 400, "protein": 30, "carb": 40, "fat": 12}'
    seen_meals: list[str] = []

    def fake_generate(**kwargs):
        seen_meals.append(kwargs["meal_description"])
        return json.loads(ok_raw), 0.2, ok_raw

    monkeypatch.setattr(cloud_runner, "cloud_generate", fake_generate)
    monkeypatch.setattr(cloud_runner.httpx, "Client", lambda *args, **kwargs: _RecordingClient())
    monkeypatch.setenv("OPENAI_API_KEY", "example-auth")
    monkeypatch.setattr(cloud_runner, "load_split", lambda split, max_rows: rows)

    argv = [
        "nutribench_runner_cloud.py",
        "--provider",
        "openai",
        "--model",
        "gpt-4o-mini",
        "--max-rows",
        "3",
        "--concurrency",
        "1",
        "--checkpoint",
        str(ckpt_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert cloud_runner.main() == 0
    assert len(seen_meals) == 3

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nutribench_runner_cloud.py",
            "--provider",
            "openai",
            "--model",
            "other-model",
            "--max-rows",
            "3",
            "--checkpoint",
            str(ckpt_path),
        ],
    )
    with pytest.raises(checkpoint_mod.CheckpointError, match="metadata mismatch"):
        cloud_runner.main()

    lines = ckpt_path.read_text(encoding="utf-8").splitlines()
    ckpt_path.write_text("\n".join(lines[:-1]) + '\n{"type":"item","key":"2"', encoding="utf-8")

    seen_meals.clear()
    monkeypatch.setattr(sys, "argv", argv)
    assert cloud_runner.main() == 0
    assert seen_meals == ["meal 2"]
    assert "parse rate: 100.0%  (3/3)" in capsys.readouterr().out


def test_has_all_axes_validates_required_keys():
    """Verify _has_all_axes requires all four nutrition keys."""
    assert cloud_runner._has_all_axes({"energy": 1, "protein": 2, "carb": 3, "fat": 4}) is True
    assert cloud_runner._has_all_axes({"energy": 1, "protein": 2}) is False
    assert cloud_runner._has_all_axes(None) is False


def test_execute_cloud_call_builds_request_extracts_text_and_retries_transient(monkeypatch):
    """Verify _execute_cloud_call retries transient 503 via httpx.MockTransport and extracts text."""
    monkeypatch.setattr(core.time, "sleep", lambda _: None)
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, content=b"busy", request=request)
        payload = {
            "choices": [
                {"message": {"content": '```json\n{"energy": 300, "protein": 25, "carb": 30, "fat": 8}\n```'}}
            ]
        }
        return httpx.Response(200, json=payload, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text, elapsed = cloud_runner._execute_cloud_call(
            http_client=client,
            provider=core.PROVIDERS["openai"],
            model="gpt-4o-mini",
            api_key="example-auth",
            system_prompt=cloud_runner.SYSTEM_PROMPT,
            safe_meal="chicken salad",
            enable_thinking=False,
            retry_policy=core.RetryPolicy(
                max_attempts=2, base_delay_s=0.01, max_delay_s=0.05, jitter_ratio=0.0
            ),
        )

    assert attempts == 2
    assert elapsed >= 0.0
    assert text == '{"energy": 300, "protein": 25, "carb": 30, "fat": 8}'


def test_annotate_cloud_span_formats_metadata_tags_and_truncation():
    """Verify _annotate_cloud_span truncates long outputs and sets expected tags and metadata."""
    captured: list[dict] = []

    cloud_runner._annotate_cloud_span(
        lambda **kwargs: captured.append(kwargs),
        safe_meal="rice bowl",
        provider=core.PROVIDERS["poolside"],
        max_tokens=2500,
        is_thinking=True,
        ok=True,
        raw_text="x" * 700,
        elapsed=2.7,
    )

    assert len(captured) == 1
    ann = captured[0]
    assert ann["input_data"][0]["content"] == cloud_runner.SYSTEM_PROMPT[:200] + "..."
    assert ann["input_data"][1] == {"role": "user", "content": "rice bowl"}
    assert len(ann["output_data"][0]["content"]) == 500
    assert ann["metadata"] == {
        "temperature": 0,
        "max_tokens": 2500,
        "thinking_enabled": True,
        "is_reasoning_model": True,
    }
    assert ann["tags"] == {
        "eval": "nutribench",
        "split": "v2",
        "parse_ok": "true",
        "elapsed_s_bucket": "2-3",
    }


def test_retry_cloud_generate_covers_success_partial_fallback_and_double_failure():
    """Verify _retry_cloud_generate handles retry success, partial fallback, and double parse failure."""
    provider = core.PROVIDERS["openai"]
    annotations: list[dict] = []

    def annotate(**kwargs):
        annotations.append(kwargs)

    # 1. Retry succeeds with complete JSON.
    parsed, total_elapsed, raw = cloud_runner._retry_cloud_generate(
        call_fn=lambda _prompt: ('{"energy": 400, "protein": 30, "carb": 40, "fat": 10}', 0.5),
        annotate_fn=annotate,
        provider=provider,
        model="gpt-4o-mini",
        first_parsed=None,
        first_text="bad",
        first_elapsed=1.0,
    )
    assert parsed == {"energy": 400, "protein": 30, "carb": 40, "fat": 10}
    assert total_elapsed == pytest.approx(1.5)
    assert annotations[-1]["ok"] is True

    # 2. Retry parse fails, but partial first-attempt JSON is preserved.
    parsed, total_elapsed, raw = cloud_runner._retry_cloud_generate(
        call_fn=lambda _prompt: ("still not json", 0.4),
        annotate_fn=annotate,
        provider=provider,
        model="gpt-4o-mini",
        first_parsed={"energy": 250},
        first_text='{"energy": 250}',
        first_elapsed=1.0,
    )
    assert parsed == {"energy": 250}
    assert raw == '{"energy": 250}'
    assert total_elapsed == pytest.approx(1.4)
    assert annotations[-1]["ok"] is False

    # 3. Both initial and retry fail to parse.
    parsed, total_elapsed, raw = cloud_runner._retry_cloud_generate(
        call_fn=lambda _prompt: ("garbage", 0.3),
        annotate_fn=annotate,
        provider=provider,
        model="gpt-4o-mini",
        first_parsed=None,
        first_text="bad",
        first_elapsed=1.0,
    )
    assert parsed is None
    assert raw == "parse_fail_after_retry: garbage"
    assert total_elapsed == pytest.approx(1.3)
    assert annotations[-1]["ok"] is False


def test_format_think_label_and_print_cloud_summary(capsys):
    """Verify _format_think_label and _print_cloud_summary render expected labels and stats."""
    assert cloud_runner._format_think_label(core.PROVIDERS["openai"], enable_thinking=True) == "n/a"
    assert cloud_runner._format_think_label(core.PROVIDERS["poolside"], enable_thinking=True) == "thinking"
    assert cloud_runner._format_think_label(core.PROVIDERS["poolside"], enable_thinking=False) == "direct"

    metrics = core.RunMetrics()
    expected = {"energy": 400.0, "protein": 30.0, "carb": 40.0, "fat": 12.0}
    metrics.record_row(core.grade_row(expected, expected), 1.2)
    cloud_runner._print_cloud_summary("openai", "gpt-4o-mini", "v2", metrics)
    out = capsys.readouterr().out
    assert "RESULTS  --  openai/gpt-4o-mini on v2" in out
    assert "parse rate: 100.0%  (1/1)" in out
    assert "p95 latency: 1.2s" in out
    assert "mean latency: 1.2s" in out
