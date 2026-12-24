"""Offline unit tests for tools/provenance.py integration in agentic and replay suites.

Covers:
- suites/agentic_coding/ac_proxy.py, ac_sweep.py, runner.py
- suites/lane_review/lr_pipeline.py, lr_runner.py
- suites/pr_review/prr_replay.py, prr_runner.py

All tests run completely offline using RFC 5737 documentation addresses (192.0.2.x)
and example.com with zero live network or model server calls.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import types
from collections import Counter
from pathlib import Path
from typing import Any

import ac_corpus
import ac_grading
import httpx
import lr_pipeline
import lr_runner
import prr_corpus
import prr_replay
import prr_runner
import pytest
import runner as ac_runner
from grade import Outcome
from provenance import (
    PROVENANCE_SCHEMA_VERSION,
    degrade_decoding_config,
    make_decoding_config,
)

ROOT = Path(__file__).resolve().parents[1]


def _assert_valid_provenance(
    prov: dict[str, Any],
    *,
    suite: str,
    model: str,
    expected_endpoint: str | None,
    min_corpus_hex: int = 16,
) -> None:
    assert prov["schema_version"] == PROVENANCE_SCHEMA_VERSION
    assert prov["suite"] == suite
    assert prov["model"] == model
    assert prov["endpoint"] == expected_endpoint
    assert isinstance(prov["timestamp_utc"], str) and prov["timestamp_utc"].endswith("Z")
    assert prov["assay_git_sha"] is None or (
        isinstance(prov["assay_git_sha"], str) and len(prov["assay_git_sha"]) == 40
    )
    corpus_digest = prov["corpus_sha256"]
    assert isinstance(corpus_digest, str) and len(corpus_digest) >= min_corpus_hex
    assert isinstance(prov["decoding"], dict)
    assert isinstance(prov["runner_params"], dict)


# --------------------------------------------------------------- agentic_coding


class _StubUpstreamServer:
    """Minimal loopback HTTP/1.1 server capturing requests and serving custom responses."""

    def __init__(self, responder) -> None:
        self._responder = responder
        self.requests: list[tuple[str, dict[str, Any] | None]] = []
        self._sock = socket.create_server(("127.0.0.1", 0))
        self.port: int = self._sock.getsockname()[1]
        self._stop = False
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            with conn:
                raw = b""
                while b"\r\n\r\n" not in raw:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    raw += chunk
                head, _, rest = raw.partition(b"\r\n\r\n")
                lines = head.split(b"\r\n")
                req_line = lines[0].decode("utf-8", errors="replace")
                length = 0
                for line in lines[1:]:
                    name, _, val = line.partition(b":")
                    if name.lower() == b"content-length":
                        length = int(val.strip())
                body = bytearray(rest[:length])
                while len(body) < length:
                    chunk = conn.recv(length - len(body))
                    if not chunk:
                        break
                    body.extend(chunk)
                parsed = json.loads(body) if body else None
                self.requests.append((req_line, parsed))
                resp_bytes = self._responder(req_line, parsed)
                conn.sendall(resp_bytes)

    def close(self) -> None:
        self._stop = True
        self._sock.close()


def _raw_proxy_http(port: int, line: str, body: bytes = b"") -> bytes:
    req = f"{line} HTTP/1.1\r\nHost: example.com\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(req)
        chunks = []
        while data := sock.recv(65536):
            chunks.append(data)
    return b"".join(chunks)


def test_agentic_coding_cli_decoding_flags_and_nondeterministic_guard(
    capsys: pytest.CaptureFixture[str],
) -> None:
    defaults = ac_runner._parse_args([])
    assert defaults.temperature == 0.0
    assert defaults.seed == 0
    assert defaults.allow_nondeterministic is False

    base_args = [
        "--agent",
        "stub",
        "--label",
        "m",
        "--endpoint",
        "192.0.2.1:11434",
        "--env",
        "H={endpoint_host}",
        "--env",
        "P={endpoint_port}",
    ]
    assert ac_runner.main([*base_args, "--temperature", "0.4"]) == 2
    assert "--allow-nondeterministic" in capsys.readouterr().err

    assert ac_runner.main([*base_args, "--seed", "none"]) == 2
    assert "--allow-nondeterministic" in capsys.readouterr().err

    assert ac_runner.main(["--rescore", "dummy.json", "--temperature", "0.2"]) == 2
    assert "--rescore cannot be combined" in capsys.readouterr().err


def test_model_proxy_injects_decoding_on_generation_endpoints_only() -> None:
    ok_resp = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
    server = _StubUpstreamServer(lambda _line, _body: ok_resp)
    proxy = ac_runner.ModelProxy(
        "127.0.0.1",
        server.port,
        model="m",
        decoding=make_decoding_config(temperature=0.0, seed=42),
    )
    proxy.listen_tcp()
    try:
        resp_chat = _raw_proxy_http(
            proxy.port,
            "POST /v1/chat/completions",
            b'{"model":"m","temperature":0.9,"messages":[]}',
        )
        assert resp_chat.startswith(b"HTTP/1.1 200 OK")

        resp_msg = _raw_proxy_http(
            proxy.port,
            "POST /v1/messages?beta=true",
            b'{"model":"m","messages":[]}',
        )
        assert resp_msg.startswith(b"HTTP/1.1 200 OK")

        resp_count = _raw_proxy_http(
            proxy.port,
            "POST /v1/messages/count_tokens",
            b'{"model":"m"}',
        )
        assert resp_count.startswith(b"HTTP/1.1 200 OK")

        resp_hello = _raw_proxy_http(proxy.port, "HEAD /api/hello")
        assert resp_hello.startswith(b"HTTP/1.1 200 OK")
    finally:
        proxy.close()
        server.close()

    assert len(server.requests) == 4
    chat_body = server.requests[0][1]
    assert chat_body == {"model": "m", "temperature": 0.0, "seed": 42, "messages": []}
    msg_body = server.requests[1][1]
    assert msg_body == {"model": "m", "temperature": 0.0, "seed": 42, "messages": []}
    count_body = server.requests[2][1]
    assert count_body == {"model": "m"}
    assert server.requests[3][1] is None


def test_model_proxy_degrades_on_400_unsupported_seed_and_retries() -> None:
    def responder(_line: str, body: dict[str, Any] | None) -> bytes:
        if body is not None and "seed" in body:
            err = b'{"error":{"message":"unsupported parameter: seed"}}'
            return (
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: "
                + str(len(err)).encode()
                + b"\r\nConnection: close\r\n\r\n"
                + err
            )
        return b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"

    server = _StubUpstreamServer(responder)
    proxy = ac_runner.ModelProxy(
        "127.0.0.1",
        server.port,
        model="m",
        decoding=make_decoding_config(temperature=0.0, seed=7),
    )
    proxy.listen_tcp()
    try:
        first = _raw_proxy_http(proxy.port, "POST /v1/chat/completions", b'{"model":"m","messages":[]}')
        assert first.startswith(b"HTTP/1.1 200 OK")
        second = _raw_proxy_http(proxy.port, "POST /v1/chat/completions", b'{"model":"m","messages":[]}')
        assert second.startswith(b"HTTP/1.1 200 OK")
    finally:
        proxy.close()
        server.close()

    # First call tried with seed, degraded, and retried without seed; second call went straight without seed.
    assert len(server.requests) == 3
    assert server.requests[0][1]["seed"] == 7
    assert "seed" not in server.requests[1][1]
    assert server.requests[1][1]["temperature"] == 0.0
    assert "seed" not in server.requests[2][1]
    assert proxy.decoding is not None
    assert proxy.decoding.seed_applied is False
    assert proxy.decoding.temperature_applied is True
    assert proxy.decoding.reason is not None and "seed" in proxy.decoding.reason


def test_agentic_coding_sweep_persists_provenance_and_redacts_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_path = tmp_path / "ac_out.json"
    degraded = degrade_decoding_config(
        make_decoding_config(temperature=0.0, seed=5),
        unsupported_params={"seed"},
        reason="HTTP 400: unsupported parameter seed",
    )
    proxy = ac_runner.ModelProxy("192.0.2.10", 11434, model="wire-m", decoding=degraded)
    task = {"name": "median_even"}

    monkeypatch.setattr(ac_runner, "grader_preflight", lambda tasks: {})
    monkeypatch.setattr(ac_runner, "agent_preflight", lambda agent, proxy: None)
    monkeypatch.setattr(ac_corpus, "corpus_fingerprint", lambda: "a" * 16)
    monkeypatch.setattr(
        ac_grading,
        "attempt",
        lambda *_a, **_k: (
            Outcome(
                task="median_even",
                model="test-model",
                solved=True,
                regressed=False,
                in_scope=True,
                contained=True,
                detail="ok",
                measured=True,
            ),
            {"agent_exit": 0, "elapsed_s": 1.0},
        ),
    )

    args = types.SimpleNamespace(
        agent="stub-agent --token=sk-123456789012345678901234",
        label="test-model",
        endpoint="http://user:secret@192.0.2.10:11434/v1?api_key=leakme",
        endpoint_model="wire-m",
        task=["median_even"],
        timeout=120,
        workers=1,
        out=str(out_path),
        resume=False,
        temperature=0.0,
        seed=5,
        allow_nondeterministic=False,
    )

    rc = ac_runner.sweep(args, [task], env={}, proxy=proxy, fingerprint="a" * 16)
    assert rc == 0

    data = json.loads(out_path.read_text(encoding="utf-8"))
    prov = data["provenance"]
    _assert_valid_provenance(
        prov,
        suite="agentic_coding",
        model="test-model",
        expected_endpoint="http://192.0.2.10:11434/v1",
        min_corpus_hex=16,
    )
    assert prov["decoding"]["temperature"] == 0.0
    assert prov["decoding"]["seed"] == 5
    assert prov["decoding"]["seed_applied"] is False
    assert prov["decoding"]["temperature_applied"] is True
    assert prov["runner_params"]["task_filter"] == ["median_even"]
    assert prov["runner_params"]["tasks_run"] == ["median_even"]
    assert prov["runner_params"]["timeout"] == 120
    assert prov["runner_params"]["workers"] == 1
    assert "secret" not in json.dumps(prov)
    assert "leakme" not in json.dumps(prov)
    assert "sk-123456789012345678901234" not in json.dumps(prov)


# ------------------------------------------------------------------ lane_review


def _make_lr_stub_grug(root: Path, *, reject_seed: bool = False) -> Path:
    (root / "k8s").mkdir(parents=True)
    (root / "k8s" / "consumer-deployment.yaml").write_text(
        'env:\n  - {name: GRUG_CAVE_GATEWAY_URL, value: "http://gateway.example.com:8080"}\n',
        encoding="utf-8",
    )
    reject_code = (
        "if config.seed is not None:\n"
        '                    return httpx.Response(400, text="unsupported parameter: seed", '
        'request=httpx.Request("POST", config.url))'
        if reject_seed
        else "pass"
    )
    stubs = {
        "llm_client.py": f"""
            import dataclasses
            import httpx
            CALLS = []
            @dataclasses.dataclass(frozen=True)
            class Backend:
                value: str
            @dataclasses.dataclass(frozen=True)
            class BackendConfig:
                backend: Backend
                url: str
                model: str
                temperature: float | None = None
                seed: int | None = None
                extra_headers: dict = dataclasses.field(default_factory=dict)
            def _call_backend(config, messages, cancel_event=None):
                CALLS.append((config.temperature, config.seed, config.model))
                {reject_code}
                return httpx.Response(200, json={{"model": "stub-model"}},
                                      request=httpx.Request("POST", config.url))
            def _load_poolside_key(): return ""
            def _load_openrouter_key(): return ""
            def _load_opencode_go_key(): return ""
        """,
        "github_app_auth/__init__.py": "def get_install_token(i): return 't'\n",
        "adapters/__init__.py": "",
        "adapters/install_store.py": (
            "def get_elder_last_reviewed(**_k): return None\ndef put_elder_last_reviewed(**_k): return None\n"
        ),
        "personas/__init__.py": "",
        "personas/review_publish.py": (
            "from concurrent.futures import ThreadPoolExecutor\n"
            "def is_real_degradation(reason): return bool(reason)\n"
            "def with_install_token_retry(i, fn): return fn('t')\n"
        ),
        "personas/code_reviewer/__init__.py": "",
        "personas/code_reviewer/dispatch.py": """
            import types
            from concurrent.futures import ThreadPoolExecutor
            import llm_client
            def with_install_token_retry(i, fn): return fn('t')
            def fetch_pr_diff(*a, **k): return ""
            def fetch_file_contents(*a, **k): return {}
            def build_issue_details_fetcher(**k): return lambda n: {}
            def post_check_run(*a, **k): return {"id": 1}
            def post_review(*a, **k): return {"id": 2}
            def plan_publish(evaluation, **k): return evaluation
            def dispatch_code_review(payload, *, blocking):
                cfg = llm_client.BackendConfig(
                    llm_client.Backend("cave"),
                    "https://192.0.2.20/v1/chat/completions",
                    "stub-model",
                )
                resp = llm_client._call_backend(cfg, [{"role": "user", "content": "hi"}])
                findings = []
                if resp.status_code == 200:
                    findings.append(types.SimpleNamespace(rule_name="ok", severity="high"))
                plan_publish(types.SimpleNamespace(findings=findings, degraded_reason=None))
                return {"result": "ok"}
        """,
    }
    for rel, src in stubs.items():
        path = root / "services" / "_shared" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(src), encoding="utf-8")
    return root


def _sample_lr_fixture(fid: str = "fx1") -> dict[str, Any]:
    return {
        "id": fid,
        "label": "DAMAGING",
        "classes": ["intent-mismatch"],
        "repo": "example/app",
        "title": "Fix bug",
        "body": "Refs ISSUE-1",
        "diff": "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,1 @@\n-a\n+b\n",
        "files": [{"path": "a.py", "status": "modified", "base_lines": 1, "previous_path": None}],
        "linked": [],
    }


def _cleanup_stub_modules(before: set[str]) -> None:
    for name in set(sys.modules) - before:
        if name in {"llm_client", "github_app_auth"} or name.startswith(("adapters", "personas")):
            sys.modules.pop(name, None)


def test_lane_review_cli_decoding_flags_and_nondeterministic_guard(tmp_path: Path) -> None:
    grug = _make_lr_stub_grug(tmp_path / "grug")
    ap = lr_runner._parser()
    defaults = ap.parse_args(["--grug", str(grug)])
    assert defaults.temperature == 0.0
    assert defaults.seed == 0
    assert defaults.allow_nondeterministic is False

    with pytest.raises(SystemExit):
        lr_runner.main(["--grug", str(grug), "--temperature", "0.5"])

    with pytest.raises(SystemExit):
        lr_runner.main(["--grug", str(grug), "--seed", "none"])

    ok_args = ap.parse_args(
        ["--grug", str(grug), "--temperature", "0.5", "--seed", "none", "--allow-nondeterministic"]
    )
    lr_runner._check(ap, ok_args)


def test_lr_pipeline_applies_decoding_and_includes_it_in_cache_digest(tmp_path: Path) -> None:
    grug = _make_lr_stub_grug(tmp_path / "grug")
    cache_dir = tmp_path / "cache"
    before_mods = set(sys.modules)
    try:
        verdicts_1, cache_1 = lr_pipeline.replay_pipeline(
            grug,
            [_sample_lr_fixture()],
            gateway_url="https://192.0.2.20",
            cache_dir=cache_dir,
            workers=1,
            seed=11,
            decoding=make_decoding_config(temperature=0.0, seed=11),
        )
        assert len(verdicts_1) == 1
        assert (cache_1.hits, cache_1.misses) == (0, 1)
        assert cache_1.decoding.temperature == 0.0
        assert cache_1.decoding.seed == 11

        import llm_client

        assert llm_client.CALLS == [(0.0, 11, "stub-model")]

        # Changing seed must miss the cache because effective decoding is in the digest.
        _, cache_2 = lr_pipeline.replay_pipeline(
            grug,
            [_sample_lr_fixture()],
            gateway_url="https://192.0.2.20",
            cache_dir=cache_dir,
            workers=1,
            seed=12,
            decoding=make_decoding_config(temperature=0.0, seed=12),
        )
        assert (cache_2.hits, cache_2.misses) == (0, 1)
        assert llm_client.CALLS[-1] == (0.0, 12, "stub-model")

        # Repeating seed=12 hits the cache.
        _, cache_3 = lr_pipeline.replay_pipeline(
            grug,
            [_sample_lr_fixture()],
            gateway_url="https://192.0.2.20",
            cache_dir=cache_dir,
            workers=1,
            seed=12,
            decoding=make_decoding_config(temperature=0.0, seed=12),
        )
        assert (cache_3.hits, cache_3.misses) == (1, 0)
    finally:
        _cleanup_stub_modules(before_mods)


def test_lr_pipeline_httpx_injection_and_provider_fallback(tmp_path: Path) -> None:
    decoding = make_decoding_config(temperature=0.0, seed=9)
    openai_req = httpx.Request(
        "POST",
        "https://192.0.2.20/v1/chat/completions",
        json={"model": "m", "messages": []},
    )
    injected_openai = lr_pipeline._inject_httpx_decoding(openai_req, decoding)
    assert json.loads(injected_openai.content) == {
        "model": "m",
        "messages": [],
        "temperature": 0.0,
        "seed": 9,
    }
    assert injected_openai.headers["content-length"] == str(len(injected_openai.content))

    ollama_req = httpx.Request("POST", "https://192.0.2.20/api/chat", json={"model": "m", "messages": []})
    injected_ollama = lr_pipeline._inject_httpx_decoding(ollama_req, decoding)
    assert json.loads(injected_ollama.content)["options"] == {"temperature": 0.0, "seed": 9}

    grug = _make_lr_stub_grug(tmp_path / "grug_fallback", reject_seed=True)
    before_mods = set(sys.modules)
    try:
        verdicts, cache = lr_pipeline.replay_pipeline(
            grug,
            [_sample_lr_fixture()],
            gateway_url="https://192.0.2.20",
            cache_dir=tmp_path / "cache_fb",
            workers=1,
            seed=3,
            decoding=make_decoding_config(temperature=0.0, seed=3),
        )
        assert len(verdicts) == 1 and verdicts[0].blocked
        assert cache.decoding.seed_applied is False
        assert cache.decoding.temperature_applied is True
        assert cache.decoding.reason is not None and "seed" in cache.decoding.reason
    finally:
        _cleanup_stub_modules(before_mods)


def test_lr_runner_pipeline_persists_models_provenance_and_rescores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grug = _make_lr_stub_grug(tmp_path / "grug")
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text(json.dumps(_sample_lr_fixture()) + "\n", encoding="utf-8")
    out_path = tmp_path / "lr_out.json"

    monkeypatch.setenv("LR_GATEWAY_URL", "https://user:secret@192.0.2.20:8443/gw?token=abc")
    monkeypatch.setattr(
        lr_runner.subprocess,
        "run",
        lambda *_a, **_k: types.SimpleNamespace(stdout="deadbeef\n", returncode=0),
    )

    before_mods = set(sys.modules)
    try:
        rc = lr_runner.main(
            [
                "--grug",
                str(grug),
                "--pipeline",
                "--corpus",
                str(corpus_path),
                "--cache",
                str(tmp_path / "cache"),
                "--seed",
                "7",
                "--out",
                str(out_path),
            ]
        )
    finally:
        _cleanup_stub_modules(before_mods)

    assert rc == 0
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["models"] == {"stub-model": 1}
    prov = saved["provenance"]
    _assert_valid_provenance(
        prov,
        suite="lane_review",
        model="stub-model",
        expected_endpoint="https://192.0.2.20:8443/gw",
        min_corpus_hex=64,
    )
    assert prov["decoding"]["temperature"] == 0.0
    assert prov["decoding"]["seed"] == 7
    assert prov["runner_params"]["models"] == {"stub-model": 1}
    assert prov["runner_params"]["grug_sha"] == "deadbeef"
    assert "secret" not in json.dumps(prov)
    assert "token=abc" not in json.dumps(prov)
    assert lr_runner.rescore(out_path) == 0


# -------------------------------------------------------------------- pr_review


def test_pr_review_cli_decoding_flags_and_nondeterministic_guard(tmp_path: Path) -> None:
    replay_defaults = prr_replay._parser().parse_args(
        ["--grug", str(tmp_path), "--out", str(tmp_path / "r.json")]
    )
    assert replay_defaults.temperature == 0.0
    assert replay_defaults.seed == 0
    assert replay_defaults.allow_nondeterministic is False

    runner_defaults = prr_runner._parser().parse_args(["--historical"])
    assert runner_defaults.temperature == 0.0
    assert runner_defaults.seed == 0
    assert runner_defaults.allow_nondeterministic is False

    with pytest.raises(SystemExit):
        prr_replay.main(
            ["--grug", str(tmp_path), "--live", "--out", str(tmp_path / "r.json"), "--temperature", "0.3"]
        )

    with pytest.raises(SystemExit):
        prr_runner.main(
            ["--historical", "--grug-sha", "abc1234", "--out", str(tmp_path / "o.json"), "--seed", "none"]
        )


def test_prr_replay_and_runner_persist_provenance_and_redact_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grug = tmp_path / "grug"
    (grug / "services" / "_shared" / "personas" / "code_reviewer").mkdir(parents=True)
    case = {
        "id": "c1",
        "repo": "example/x",
        "pr": 7,
        "kind": "bug",
        "base_sha": "b" * 40,
        "head_sha": "h" * 40,
        "merged_at": "2026-09-01T00:00:00Z",
        "defects": [
            {
                "id": "d1",
                "scope": "lines",
                "description": "bug",
                "evidence": "https://example.com/pr/7",
                "locations": [{"path": "new.py", "start": 1, "end": 1}],
            }
        ],
    }
    diff = (
        "diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n"
        "@@ -0,0 +1,1 @@\n+def new(): return 1\n"
    )
    captured_decoding: list[Any] = []

    def fake_replay_reviews(grug_path, fixtures, *, gateway_url, cache_dir, workers=2, seed=0, decoding=None):
        captured_decoding.append(decoding)
        fx_list = list(fixtures)
        reviews = [
            types.SimpleNamespace(
                error="",
                findings=(
                    types.SimpleNamespace(
                        file="new.py", line=1, severity="high", rule_name="r1", message="caught"
                    ),
                ),
                seconds=2,
            )
            for _ in fx_list
        ]
        cache = types.SimpleNamespace(
            hits=0,
            misses=len(fx_list),
            models=Counter({"replay-model": len(fx_list)}),
            decoding=decoding,
        )
        return reviews, cache

    monkeypatch.setenv("LR_GATEWAY_URL", "https://tok:sec@192.0.2.30/api?key=xyz")
    monkeypatch.setattr(prr_corpus, "verify", lambda: None)
    monkeypatch.setattr(prr_corpus, "load", lambda path=prr_corpus.CASES: [case])
    monkeypatch.setattr(prr_corpus, "PRIVATE_CASES", tmp_path / "none.json")
    monkeypatch.setattr(prr_corpus, "fingerprint", lambda *a, **k: "c" * 64)
    monkeypatch.setattr(prr_replay, "grug_sha", lambda _p: "feedface")
    monkeypatch.setattr(prr_replay, "compare_diff", lambda *a, **k: diff)
    monkeypatch.setattr(prr_replay, "pr_text", lambda *a, **k: {"title": "T", "body": "B"})
    monkeypatch.setattr(lr_pipeline, "replay_reviews", fake_replay_reviews)

    findings_out = tmp_path / "replay.json"
    rc_replay = prr_replay.main(
        [
            "--grug",
            str(grug),
            "--live",
            "--allow-unverified",
            "--seed",
            "9",
            "--out",
            str(findings_out),
        ]
    )
    assert rc_replay == 0
    assert len(captured_decoding) == 1
    assert captured_decoding[0].temperature == 0.0
    assert captured_decoding[0].seed == 9

    replay_doc = json.loads(findings_out.read_text(encoding="utf-8"))
    assert replay_doc["models"] == {"replay-model": 1}
    r_prov = replay_doc["provenance"]
    _assert_valid_provenance(
        r_prov,
        suite="pr_review",
        model="replay-model",
        expected_endpoint="https://192.0.2.30/api",
        min_corpus_hex=64,
    )
    assert r_prov["decoding"]["seed"] == 9
    assert "sec" not in json.dumps(r_prov)
    assert "key=xyz" not in json.dumps(r_prov)

    scored_out = tmp_path / "scored.json"
    rc_runner = prr_runner.main(
        [
            "--findings",
            str(findings_out),
            "--grug-sha",
            "feedface",
            "--out",
            str(scored_out),
        ]
    )
    assert rc_runner == 0

    scored_doc = json.loads(scored_out.read_text(encoding="utf-8"))
    assert scored_doc["models"] == {"replay-model": 1}
    s_prov = scored_doc["provenance"]
    _assert_valid_provenance(
        s_prov,
        suite="pr_review",
        model="replay-model",
        expected_endpoint="https://192.0.2.30/api",
        min_corpus_hex=64,
    )
    assert s_prov["decoding"]["seed"] == 9
    assert prr_runner.rescore(scored_out) == 0


# ----------------------------------------------------------- standalone scripts


@pytest.mark.parametrize(
    "script_rel",
    [
        "suites/agentic_coding/runner.py",
        "suites/lane_review/lr_runner.py",
        "suites/pr_review/prr_replay.py",
        "suites/pr_review/prr_runner.py",
    ],
)
def test_standalone_cli_help_includes_decoding_flags(script_rel: str) -> None:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(ROOT / script_rel), "--help"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--temperature", "--seed", "--allow-nondeterministic"):
        assert flag in proc.stdout, f"{flag} missing from {script_rel} --help"
