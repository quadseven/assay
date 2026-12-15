"""Tests for the NutriBench cloud runner and provider (HTTP client reuse and LLMObs opt-in)."""

from __future__ import annotations

import json
import math
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer

import nutribench_core as core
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


def test_cloud_runner_reexports_core_symbols():
    assert cloud_runner.CloudProvider is core.CloudProvider
    assert cloud_runner.PROVIDERS is core.PROVIDERS
    assert cloud_runner.TOLERANCE == core.TOLERANCE
    assert cloud_runner.within_tolerance is core.within_tolerance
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
        def __init__(self, row_outputs: list[str]) -> None:
            # Each parse-fail triggers 1 retry (2 calls), each valid row takes 1 call.
            expanded: list[str] = []
            for item in row_outputs:
                expanded.append(item)
                if item == "not valid json":
                    expanded.append(item)
            super().__init__(contents=expanded)

    monkeypatch.setattr(cloud_runner.httpx, "Client", lambda: _PerRowClient(raw_outputs))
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

    idx = {"n": 0}

    def fake_cloud_generate(**kwargs):
        out_dict = parsed_outputs[idx["n"]]
        idx["n"] += 1
        return out_dict, 0.25, "stub"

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
