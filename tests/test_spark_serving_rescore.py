"""Offline unit tests for spark_serving raw evidence persistence (--out) and --rescore."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import probe
import pytest
from contracts import CONTRACT_VERSION, Verdict


def _stub_png_uri(rgb: tuple[int, int, int]) -> str:
    return f"data:image/png;base64,RGB-{rgb[0]}-{rgb[1]}-{rgb[2]}"


def _color_from_image_url(url: str) -> str:
    if url.endswith("RGB-255-0-0"):
        return "red"
    if url.endswith("RGB-0-0-255"):
        return "blue"
    return "green"


def _extract_sentinel_from_prompt(prompt: str) -> str | None:
    marker = "IMPORTANT SENTINEL TOKEN: "
    if marker not in prompt:
        return None
    return prompt.split(marker, 1)[1].splitlines()[0].strip()


def _long_passing_response(body: dict, *, completion_tokens: int = 24) -> dict:
    """Return full OpenAI-shaped responses with >200-char payloads to verify no 60-char truncation."""
    long_note = "detailed explanation " + ("x" * 220)
    if "response_format" in body:
        prompt = body["messages"][0]["content"]
        if "clean Python helper" in prompt:
            content = json.dumps({"findings": [], "notes": long_note})
        else:
            content = json.dumps(
                {"findings": [{"severity": "high", "message": long_note}], "meta": "full-body"}
            )
        return {
            "id": "chatcmpl-json-1",
            "object": "chat.completion",
            "model": body["model"],
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 40, "completion_tokens": completion_tokens, "total_tokens": 64},
        }
    if "tools" in body:
        prompt = body["messages"][0]["content"]
        if "write_todos" in prompt:
            args = json.dumps(
                {
                    "todos": [
                        {"id": "t1", "title": "Check logs " + ("a" * 100), "done": False},
                        {"id": "t2", "title": "Run tests " + ("b" * 100), "done": True},
                    ]
                }
            )
            tool_call = {
                "id": "call_2",
                "type": "function",
                "function": {"name": "write_todos", "arguments": args},
            }
        elif "search_files" in prompt:
            tool_call = {
                "id": "call_3",
                "type": "function",
                "function": {"name": "search_files", "arguments": '{"pattern": "TODO"}'},
            }
        else:
            tool_call = {
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'},
            }
        return {
            "id": "chatcmpl-tool-1",
            "object": "chat.completion",
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": completion_tokens, "total_tokens": 74},
        }
    content = body["messages"][0]["content"]
    if isinstance(content, list):
        color = _color_from_image_url(content[1]["image_url"]["url"])
        reply = f"The solid square in the provided image is clearly {color}. " + ("v" * 200)
        return {
            "id": "chatcmpl-vision-1",
            "object": "chat.completion",
            "model": body["model"],
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 60, "completion_tokens": completion_tokens, "total_tokens": 84},
        }
    sentinel = _extract_sentinel_from_prompt(content)
    if sentinel is not None:
        reply = f"{sentinel} " + ("c" * 200)
        return {
            "id": "chatcmpl-ctx-1",
            "object": "chat.completion",
            "model": body["model"],
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": completion_tokens, "total_tokens": 144},
        }
    return {
        "id": "chatcmpl-decode-1",
        "object": "chat.completion",
        "model": body["model"],
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "def reverse_list(head):\n    " + ("pass\n" * 40),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 30, "completion_tokens": completion_tokens, "total_tokens": 54},
    }


def _block_all_io(monkeypatch) -> None:
    def _forbidden(*args, **kwargs):
        raise AssertionError("network/model/fixture IO must not run during --rescore")

    monkeypatch.setattr(probe, "_post", _forbidden)
    monkeypatch.setattr(probe.httpx, "Client", _forbidden)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _forbidden)
    monkeypatch.setattr(probe, "_build_context_prompt", _forbidden)


def test_out_persists_complete_untruncated_raw_bodies_and_summary(monkeypatch, tmp_path: Path, capsys):
    def fake_post(url, body, timeout=180.0, *, client=None):
        return _long_passing_response(body, completion_tokens=30)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    out_path = tmp_path / "nested" / "spark_evidence.json"
    rc = probe.main(
        [
            "--url",
            "http://192.0.2.1:8000",
            "--model",
            "example-model",
            "--trials",
            "2",
            "--context-tokens",
            "200",
            "--seed",
            "7",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    stdout_summary = json.loads(capsys.readouterr().out)
    assert out_path.is_file()

    evidence = json.loads(out_path.read_text(encoding="utf-8"))
    assert evidence["schema_version"] == 1
    assert evidence["suite"] == "spark_serving"
    assert evidence["summary"] == stdout_summary
    assert evidence["summary"]["qualifies"] is True
    assert evidence["run_config"] == {
        "selected_contracts": list(probe.ALL_CONTRACTS),
        "fail_fast": True,
        "trials": 2,
        "context_tokens": 200,
        "seed": 7,
    }
    assert len(evidence["trials"]) == 8
    assert len(evidence["decode_samples"]) == probe._DEFAULT_DECODE_SAMPLES

    # Verify complete untruncated OpenAI API response bodies are persisted (well past 60 chars).
    by_contract: dict[str, list[dict]] = {}
    for trial in evidence["trials"]:
        assert trial["status_code"] == 200
        assert trial["error"] is None
        assert trial["raw_body"] is None
        assert isinstance(trial["response_body"], dict)
        assert trial["response_body"]["object"] == "chat.completion"
        assert isinstance(trial["grade_params"], dict)
        assert isinstance(trial["elapsed"], float)
        by_contract.setdefault(trial["contract"], []).append(trial)

    assert len(by_contract["json_object"][0]["response_body"]["choices"][0]["message"]["content"]) > 200
    assert len(by_contract["vision"][0]["response_body"]["choices"][0]["message"]["content"]) > 200
    assert len(by_contract["context"][0]["response_body"]["choices"][0]["message"]["content"]) > 200
    assert (
        len(
            by_contract["tool_calling"][1]["response_body"]["choices"][0]["message"]["tool_calls"][0][
                "function"
            ]["arguments"]
        )
        > 200
    )
    assert all(
        len(sample["response_body"]["choices"][0]["message"]["content"]) > 150
        for sample in evidence["decode_samples"]
    )


def test_rescore_round_trip_offline_with_zero_network_calls(monkeypatch, tmp_path: Path, capsys):
    def fake_post(url, body, timeout=180.0, *, client=None):
        return _long_passing_response(body, completion_tokens=18)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    out_path = tmp_path / "full_run.json"
    assert (
        probe.main(
            [
                "--url",
                "http://192.0.2.1:8000",
                "--model",
                "example-model",
                "--trials",
                "3",
                "--context-tokens",
                "200",
                "--out",
                str(out_path),
            ]
        )
        == 0
    )
    stored_stdout = json.loads(capsys.readouterr().out)

    # Block all network, HTTP client, and fixture builders before rescoring.
    _block_all_io(monkeypatch)
    rc = probe.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    rescored = json.loads(captured.out)
    assert rescored == {
        "contract_version": CONTRACT_VERSION,
        "qualifies": True,
        "contracts": stored_stdout["contracts"],
    }


def test_out_and_rescore_preserve_untruncated_4xx_error_body(monkeypatch, tmp_path: Path, capsys):
    long_error_payload = json.dumps(
        {"error": {"message": "unsupported image input: " + ("z" * 260), "type": "invalid_request_error"}}
    )
    assert len(long_error_payload) > probe._HTTP_BODY_SNIPPET_LIMIT

    def fake_post(url, body, timeout=180.0, *, client=None):
        if isinstance(body["messages"][0]["content"], list):
            req = httpx.Request("POST", url)
            resp = httpx.Response(400, request=req, text=long_error_payload)
            raise httpx.HTTPStatusError("400 Bad Request", request=req, response=resp)
        return _long_passing_response(body)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    out_path = tmp_path / "vision_400.json"
    rc = probe.main(
        [
            "--url",
            "http://192.0.2.1:8000",
            "--model",
            "text-only-model",
            "--trials",
            "2",
            "--context-tokens",
            "200",
            "--no-fail-fast",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    capsys.readouterr()

    evidence = json.loads(out_path.read_text(encoding="utf-8"))
    vision_trials = [t for t in evidence["trials"] if t["contract"] == "vision"]
    assert len(vision_trials) == 2
    for trial in vision_trials:
        assert trial["status_code"] == 400
        assert trial["raw_body"] == long_error_payload
        assert trial["response_body"] == json.loads(long_error_payload)
        assert trial["error"]["type"] == "HTTPStatusError"
        assert trial["error"]["status_code"] == 400

    _block_all_io(monkeypatch)
    rc_rescore = probe.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc_rescore == 0
    rescored = json.loads(captured.out)
    assert rescored["qualifies"] is False
    by_name = {c["name"]: c for c in rescored["contracts"]}
    assert by_name["vision"]["held"] is False
    assert "HTTPStatusError (400):" in by_name["vision"]["detail"]


def test_out_and_rescore_partial_contracts_and_concurrent_workers(monkeypatch, tmp_path: Path, capsys):
    def fake_post(url, body, timeout=180.0, *, client=None):
        return _long_passing_response(body)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    partial_out = tmp_path / "partial.json"
    assert (
        probe.main(
            [
                "--url",
                "http://192.0.2.1:8000",
                "--model",
                "example-model",
                "--trials",
                "2",
                "--contracts",
                "tool_calling,json_object",
                "--out",
                str(partial_out),
            ]
        )
        == 0
    )
    capsys.readouterr()

    concurrent_out = tmp_path / "concurrent.json"
    assert (
        probe.main(
            [
                "--url",
                "http://192.0.2.1:8000",
                "--model",
                "example-model",
                "--trials",
                "2",
                "--context-tokens",
                "200",
                "--no-fail-fast",
                "--workers",
                "2",
                "--out",
                str(concurrent_out),
            ]
        )
        == 0
    )
    capsys.readouterr()

    _block_all_io(monkeypatch)
    assert probe.main(["--rescore", str(partial_out)]) == 0
    partial_rescored = json.loads(capsys.readouterr().out)
    assert partial_rescored["qualifies"] is False
    assert [c["name"] for c in partial_rescored["contracts"]] == ["json_object", "tool_calling"]

    assert probe.main(["--rescore", str(concurrent_out)]) == 0
    concurrent_rescored = json.loads(capsys.readouterr().out)
    assert concurrent_rescored["qualifies"] is True
    assert [c["name"] for c in concurrent_rescored["contracts"]] == list(probe.ALL_CONTRACTS)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["summary"].update({"qualifies": False}),
        lambda d: d["summary"]["contracts"][0].update({"held": False}),
        lambda d: d["summary"]["contracts"][1].update({"detail": "tampered detail"}),
        lambda d: d["summary"].update({"contract_version": 999}),
    ],
)
def test_rescore_exits_nonzero_with_diff_on_mutated_summary(monkeypatch, tmp_path: Path, capsys, mutator):
    def fake_post(url, body, timeout=180.0, *, client=None):
        return _long_passing_response(body)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    out_path = tmp_path / "mutated.json"
    probe.probe("http://192.0.2.1:8000", "example-model", trials=1, context_tokens=200, out=out_path)

    data = json.loads(out_path.read_text(encoding="utf-8"))
    mutator(data)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    _block_all_io(monkeypatch)
    rc = probe.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc != 0
    assert "does not match offline re-grade" in captured.err
    assert "--- stored" in captured.err
    assert "+++ recomputed" in captured.err


def test_rescore_exits_nonzero_when_grader_verdict_changes(monkeypatch, tmp_path: Path, capsys):
    def fake_post(url, body, timeout=180.0, *, client=None):
        return _long_passing_response(body)

    monkeypatch.setattr(probe, "_post", fake_post)
    monkeypatch.setattr(probe, "_solid_png_data_uri", _stub_png_uri)

    out_path = tmp_path / "grader_drift.json"
    probe.probe("http://192.0.2.1:8000", "example-model", trials=1, context_tokens=200, out=out_path)

    _block_all_io(monkeypatch)
    monkeypatch.setattr(
        probe,
        "holds_json_object",
        lambda *args, **kwargs: Verdict("json_object", False, "stricter grader rule rejected output"),
    )
    rc = probe.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc != 0
    assert "does not match offline re-grade" in captured.err
    assert "stricter grader rule rejected output" in captured.err


def test_rescore_cli_validation_and_malformed_files(tmp_path: Path, capsys):
    with pytest.raises(SystemExit) as exc_missing:
        probe.main([])
    assert exc_missing.value.code == 2

    with pytest.raises(SystemExit) as exc_conflict_out:
        probe.main(["--rescore", str(tmp_path / "a.json"), "--out", str(tmp_path / "b.json")])
    assert exc_conflict_out.value.code == 2

    with pytest.raises(SystemExit) as exc_conflict_url:
        probe.main(["--rescore", str(tmp_path / "a.json"), "--url", "http://192.0.2.1:8000"])
    assert exc_conflict_url.value.code == 2

    capsys.readouterr()
    rc_missing = probe.main(["--rescore", str(tmp_path / "does_not_exist.json")])
    assert rc_missing != 0
    assert "failed to rescore" in capsys.readouterr().err

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    rc_bad = probe.main(["--rescore", str(bad_json)])
    assert rc_bad != 0
    assert "failed to rescore" in capsys.readouterr().err

    missing_trials = tmp_path / "missing_trials.json"
    missing_trials.write_text(json.dumps({"summary": {}}), encoding="utf-8")
    rc_missing_trials = probe.main(["--rescore", str(missing_trials)])
    assert rc_missing_trials != 0
    assert "trials" in capsys.readouterr().err
