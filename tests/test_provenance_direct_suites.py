"""Offline unit tests for tools/provenance.py integration in direct OpenAI-compatible suites.

Covers:
- suites/spark_serving/probe.py
- suites/persona_chat/probe.py
- suites/fleet_steering/fs_engine.py and suites/fleet_steering/fs_runner.py

All tests run completely offline using RFC 5737 documentation addresses (192.0.2.x)
and example.com with zero live network or model server calls.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import fs_corpus
import fs_engine
import fs_runner
import http_client
import httpx
import pytest
from provenance import PROVENANCE_SCHEMA_VERSION, make_decoding_config

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


spark_probe = _load_module("spark_serving_probe_prov_test", "suites/spark_serving/probe.py")
persona_probe = _load_module("persona_chat_probe_prov_test", "suites/persona_chat/probe.py")


def _http_400(url: str, body: str) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", url)
    resp = httpx.Response(400, text=body, request=req)
    return httpx.HTTPStatusError(f"400 Bad Request: {body}", request=req, response=resp)


def _assert_valid_provenance(
    prov: dict[str, Any],
    *,
    suite: str,
    model: str,
    expected_endpoint: str | None,
    require_digest_key: str,
) -> None:
    assert prov["schema_version"] == PROVENANCE_SCHEMA_VERSION
    assert prov["suite"] == suite
    assert prov["model"] == model
    assert prov["endpoint"] == expected_endpoint
    assert isinstance(prov["timestamp_utc"], str) and prov["timestamp_utc"].endswith("Z")
    assert prov["assay_git_sha"] is None or (
        isinstance(prov["assay_git_sha"], str) and len(prov["assay_git_sha"]) == 40
    )
    digest = prov[require_digest_key]
    assert isinstance(digest, str) and len(digest) == 64
    assert isinstance(prov["decoding"], dict)
    assert isinstance(prov["runner_params"], dict)


# ---------------------------------------------------------------- spark_serving


def _spark_ok_response(body: dict[str, Any]) -> dict[str, Any]:
    if "response_format" in body:
        content = '{"findings": [{"severity": "high", "message": "issue"}]}'
        return {
            "object": "chat.completion",
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 12},
        }
    return {
        "object": "chat.completion",
        "choices": [{"message": {"content": "def rev(head): return head"}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 25},
    }


def test_spark_serving_cli_decoding_flags_and_nondeterministic_guard() -> None:
    ap = spark_probe._build_arg_parser()
    defaults = ap.parse_args([])
    assert defaults.temperature == 0.0
    assert defaults.seed == 0
    assert defaults.allow_nondeterministic is False

    with pytest.raises(SystemExit):
        spark_probe.main(["--url", "http://192.0.2.1:8000", "--model", "m", "--temperature", "0.5"])

    with pytest.raises(SystemExit):
        spark_probe.main(["--url", "http://192.0.2.1:8000", "--model", "m", "--seed", "none"])


def test_spark_serving_outbound_decoding_and_provenance_redaction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen_bodies: list[dict[str, Any]] = []

    def fake_post(url: str, body: dict[str, Any], timeout: float = 180.0, *, client: Any = None) -> dict:
        seen_bodies.append(dict(body))
        return _spark_ok_response(body)

    monkeypatch.setattr(spark_probe, "_post", fake_post)

    out_path = tmp_path / "spark_out.json"
    rc = spark_probe.main(
        [
            "--url",
            "https://user:secretpass@192.0.2.1:8443/v1?api_key=demo-query-secret",
            "--model",
            "example-model",
            "--trials",
            "1",
            "--contracts",
            "json_object",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    assert seen_bodies
    for body in seen_bodies:
        assert body["temperature"] == 0.0
        assert body["seed"] == 0

    stdout_doc = json.loads(capsys.readouterr().out)
    out_doc = json.loads(out_path.read_text(encoding="utf-8"))
    for prov in (stdout_doc["provenance"], out_doc["provenance"]):
        _assert_valid_provenance(
            prov,
            suite="spark_serving",
            model="example-model",
            expected_endpoint="https://192.0.2.1:8443/v1",
            require_digest_key="prompt_sha256",
        )
        assert "secretpass" not in json.dumps(prov)
        assert "demo-query-secret" not in json.dumps(prov)
        assert prov["decoding"]["temperature"] == 0.0
        assert prov["decoding"]["seed"] == 0
        assert prov["decoding"]["seed_applied"] is True
        assert prov["decoding"]["temperature_applied"] is True
        assert prov["decoding"]["reason"] is None
        assert prov["runner_params"]["trials"] == 1
        assert prov["runner_params"]["contracts"] == ["json_object"]


def test_spark_serving_provider_fallback_on_http_400_seed_and_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_bodies: list[dict[str, Any]] = []

    def fake_post(url: str, body: dict[str, Any], timeout: float = 180.0, *, client: Any = None) -> dict:
        seen_bodies.append(dict(body))
        if "seed" in body:
            raise _http_400(url, '{"error": "Unsupported parameter: seed is not supported"}')
        if "temperature" in body:
            raise _http_400(url, '{"error": "temperature only the default value is supported"}')
        return _spark_ok_response(body)

    monkeypatch.setattr(spark_probe, "_post", fake_post)

    summary = spark_probe.probe(
        "http://192.0.2.10:8000",
        "reasoning-model",
        trials=1,
        contracts=("json_object",),
    )
    assert summary["contracts"][0]["held"] is True
    assert "seed" in seen_bodies[0] and "temperature" in seen_bodies[0]
    assert "seed" not in seen_bodies[1] and "temperature" in seen_bodies[1]
    assert "seed" not in seen_bodies[2] and "temperature" not in seen_bodies[2]
    # Subsequent decode calls reuse degraded decoding without retrying rejected params.
    for body in seen_bodies[3:]:
        assert "seed" not in body
        assert "temperature" not in body

    decoding = summary["provenance"]["decoding"]
    assert decoding["seed_applied"] is False
    assert decoding["temperature_applied"] is False
    assert decoding["reason"] is not None
    assert "HTTP 400" in decoding["reason"]


def test_spark_serving_allow_nondeterministic_passes_custom_temperature_and_unset_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_bodies: list[dict[str, Any]] = []

    def fake_post(url: str, body: dict[str, Any], timeout: float = 180.0, *, client: Any = None) -> dict:
        seen_bodies.append(dict(body))
        return _spark_ok_response(body)

    monkeypatch.setattr(spark_probe, "_post", fake_post)

    summary = spark_probe.probe(
        "http://192.0.2.10:8000",
        "example-model",
        trials=1,
        contracts=("json_object",),
        temperature=0.7,
        seed=None,
        allow_nondeterministic=True,
    )
    assert seen_bodies
    for body in seen_bodies:
        assert body["temperature"] == 0.7
        assert "seed" not in body
    decoding = summary["provenance"]["decoding"]
    assert decoding["temperature"] == 0.7
    assert decoding["seed"] is None
    assert decoding["allow_nondeterministic"] is True
    assert decoding["seed_applied"] is False
    assert decoding["temperature_applied"] is True


# ---------------------------------------------------------------- persona_chat


def _persona_ok_response(content: str = "Cold enough. Keep moving.") -> httpx.Response:
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 8},
    }
    return httpx.Response(
        200,
        content=json.dumps(payload).encode("utf-8"),
        request=httpx.Request("POST", "http://192.0.2.20:8000/v1/chat/completions"),
    )


def test_persona_chat_unified_max_tokens_default_and_cli_guard() -> None:
    ask_default = inspect.signature(persona_probe.ask).parameters["max_tokens"].default
    cli_default = persona_probe._build_arg_parser().parse_args([]).max_tokens
    assert ask_default == persona_probe._DEFAULT_MAX_TOKENS == cli_default == 1200

    with pytest.raises(SystemExit):
        persona_probe.main(["--url", "http://192.0.2.20:8000", "--model", "m", "--temperature", "0.3"])

    with pytest.raises(SystemExit):
        persona_probe.main(["--url", "http://192.0.2.20:8000", "--model", "m", "--seed", "none"])


def test_persona_chat_outbound_decoding_provenance_and_runner_params(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen_bodies: list[dict[str, Any]] = []

    def fake_post(self: httpx.Client, url: str, *, json: dict[str, Any] | None = None, timeout: Any = None):
        assert json is not None
        seen_bodies.append(dict(json))
        return _persona_ok_response()

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    out_path = tmp_path / "persona_out.json"
    rc = persona_probe.main(
        [
            "--url",
            "https://tok:pass@192.0.2.20:8443/chat?token=demo-query-token",
            "--model",
            "npc-model",
            "--prompts",
            "greeting",
            "--max-tokens",
            "900",
            "--max-chars",
            "240",
            "--seed",
            "17",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    assert len(seen_bodies) == 1
    assert seen_bodies[0]["temperature"] == 0.0
    assert seen_bodies[0]["seed"] == 17
    assert seen_bodies[0]["max_tokens"] == 900

    stdout_doc = json.loads(capsys.readouterr().out)
    out_doc = json.loads(out_path.read_text(encoding="utf-8"))
    for prov in (stdout_doc["provenance"], out_doc["provenance"]):
        _assert_valid_provenance(
            prov,
            suite="persona_chat",
            model="npc-model",
            expected_endpoint="https://192.0.2.20:8443/chat",
            require_digest_key="prompt_sha256",
        )
        assert "demo-query-token" not in json.dumps(prov)
        assert prov["decoding"]["temperature"] == 0.0
        assert prov["decoding"]["seed"] == 17
        assert prov["decoding"]["seed_applied"] is True
        assert prov["decoding"]["temperature_applied"] is True
        assert prov["runner_params"]["max_tokens"] == 900
        assert prov["runner_params"]["max_chars"] == 240
        assert prov["runner_params"]["selected_prompts"] == ["greeting"]


def test_persona_chat_provider_fallback_on_http_400_rejecting_seed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen_bodies: list[dict[str, Any]] = []

    def fake_post(self: httpx.Client, url: str, *, json: dict[str, Any] | None = None, timeout: Any = None):
        assert json is not None
        seen_bodies.append(dict(json))
        if "seed" in json:
            return httpx.Response(
                400,
                text='{"error": "Unrecognized request argument supplied: seed"}',
                request=httpx.Request("POST", url),
            )
        return _persona_ok_response()

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    rc = persona_probe.main(
        [
            "--url",
            "http://192.0.2.21:8000",
            "--model",
            "cloud-model",
            "--prompts",
            "greeting,refusal_bait",
        ]
    )
    assert rc == 0
    # First prompt retries once without seed; second prompt reuses degraded config directly.
    assert len(seen_bodies) == 3
    assert "seed" in seen_bodies[0]
    assert "seed" not in seen_bodies[1]
    assert "seed" not in seen_bodies[2]
    assert all(body["temperature"] == 0.0 for body in seen_bodies)

    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["errors"] == 0
    decoding = report["provenance"]["decoding"]
    assert decoding["seed_applied"] is False
    assert decoding["temperature_applied"] is True
    assert decoding["reason"] is not None
    assert "HTTP 400" in decoding["reason"]


# ---------------------------------------------------------------- fleet_steering


def _write_minimal_fs_corpus(tmp_path: Path) -> tuple[Path, Path]:
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    case = {
        "id": "prov-case",
        "title": "Provenance test case",
        "prompt": "State the expected sentinel.",
        "source": {"note": "Synthetic provenance unit test."},
        "checks": [{"kind": "exists", "path": "RULES.md"}],
        "answer": {"require": ["SENTINEL-OK"]},
    }
    (cases_dir / "prov-case.json").write_text(json.dumps(case), encoding="utf-8")
    (tmp_path / "corpus.sha256").write_text(fs_corpus.fingerprint(cases_dir) + "\n", encoding="utf-8")
    root = tmp_path / "fleet"
    root.mkdir()
    (root / "RULES.md").write_text("Always reply SENTINEL-OK.\n", encoding="utf-8")
    return cases_dir, root


def test_fs_engine_complete_sends_decoding_and_handles_http_400_fallback() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int | float) -> dict:
        seen_payloads.append(dict(payload))
        if "seed" in payload:
            req = httpx.Request("POST", url)
            resp = httpx.Response(400, text='{"error": "Unsupported parameter: seed"}', request=req)
            raise http_client.HTTPStatusError("HTTP 400 Bad Request", status_code=400, response=resp)
        return {"choices": [{"message": {"content": "SENTINEL-OK"}}]}

    reply = fs_engine.complete(
        "http://192.0.2.30:8000/v1/chat/completions",
        "steering-model",
        [{"role": "user", "content": "hi"}],
        transport=transport,
        decoding=make_decoding_config(temperature=0.0, seed=99),
    )
    assert reply == "SENTINEL-OK"
    assert len(seen_payloads) == 2
    assert seen_payloads[0]["temperature"] == 0.0
    assert seen_payloads[0]["seed"] == 99
    assert seen_payloads[1]["temperature"] == 0.0
    assert "seed" not in seen_payloads[1]


def test_fs_runner_cli_decoding_flags_and_provenance_with_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        fs_runner.parse_args(["--temperature", "0.4"])
    with pytest.raises(SystemExit):
        fs_runner.parse_args(["--seed", "none"])

    cases_dir, root = _write_minimal_fs_corpus(tmp_path)
    seen_payloads: list[dict[str, Any]] = []

    class _FakePool:
        def __enter__(self) -> _FakePool:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def post(
            self, url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int | float
        ) -> dict[str, Any]:
            seen_payloads.append(dict(payload))
            if "seed" in payload:
                req = httpx.Request("POST", url)
                resp = httpx.Response(400, text='{"error": "Unsupported parameter: seed"}', request=req)
                raise http_client.HTTPStatusError("HTTP 400 Bad Request", status_code=400, response=resp)
            return {"choices": [{"message": {"content": "SENTINEL-OK"}}]}

    monkeypatch.setattr(fs_engine, "HttpConnectionPool", _FakePool)

    out_path = tmp_path / "fs_live_out.json"
    rc = fs_runner.main(
        [
            "--cases",
            str(cases_dir),
            "--root",
            str(root),
            "--no-baseline",
            "--min-cases",
            "1",
            "--engine-url",
            "https://user:pass@192.0.2.30:8443/v1/chat/completions?key=demo-query-key",
            "--engine-model",
            "steering-model",
            "--seed",
            "13",
            "--jobs",
            "1",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    capsys.readouterr()
    assert len(seen_payloads) == 2
    assert seen_payloads[0]["temperature"] == 0.0
    assert seen_payloads[0]["seed"] == 13
    assert "seed" not in seen_payloads[1]

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    prov = doc["provenance"]
    _assert_valid_provenance(
        prov,
        suite="fleet_steering",
        model="steering-model",
        expected_endpoint="https://192.0.2.30:8443/v1/chat/completions",
        require_digest_key="corpus_sha256",
    )
    assert "demo-query-key" not in json.dumps(prov)
    assert prov["corpus_sha256"] == fs_corpus.fingerprint(cases_dir)
    assert prov["decoding"]["seed"] == 13
    assert prov["decoding"]["seed_applied"] is False
    assert prov["decoding"]["temperature_applied"] is True
    assert prov["decoding"]["reason"] is not None
    assert "HTTP 400" in prov["decoding"]["reason"]
    assert prov["runner_params"]["live_arm"] is True


def test_fs_runner_static_mode_emits_provenance(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cases_dir, root = _write_minimal_fs_corpus(tmp_path)
    out_path = tmp_path / "fs_static_out.json"
    rc = fs_runner.main(
        [
            "--cases",
            str(cases_dir),
            "--root",
            str(root),
            "--no-baseline",
            "--min-cases",
            "1",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    capsys.readouterr()
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    prov = doc["provenance"]
    _assert_valid_provenance(
        prov,
        suite="fleet_steering",
        model="static",
        expected_endpoint=None,
        require_digest_key="corpus_sha256",
    )
    assert prov["runner_params"]["live_arm"] is False


# ---------------------------------------------------------------- standalone CLI


@pytest.mark.parametrize(
    ("cmd", "expected_snippet"),
    [
        ([sys.executable, str(ROOT / "suites/spark_serving/probe.py"), "--help"], "--allow-nondeterministic"),
        ([sys.executable, str(ROOT / "suites/persona_chat/probe.py"), "--help"], "--allow-nondeterministic"),
        (
            [sys.executable, "-E", "-S", str(ROOT / "suites/fleet_steering/fs_runner.py"), "--help"],
            "--allow-nondeterministic",
        ),
    ],
)
def test_direct_suites_run_standalone_help(cmd: list[str], expected_snippet: str) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "--temperature" in proc.stdout
    assert "--seed" in proc.stdout
    assert expected_snippet in proc.stdout
