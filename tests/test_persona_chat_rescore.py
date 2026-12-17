"""Offline unit tests for persona_chat raw evidence persistence (--out) and --rescore."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import httpx
import persona_contracts as contracts
import pytest

# Load by path: suites/spark_serving/probe.py has the same module name, and
# pytest's pythonpath lists both suite directories.
_PATH = Path(__file__).resolve().parents[1] / "suites" / "persona_chat" / "probe.py"
_spec = importlib.util.spec_from_file_location("persona_chat_probe_rescore_test", _PATH)
assert _spec is not None and _spec.loader is not None
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def _ok_response(payload: dict) -> httpx.Response:
    return httpx.Response(
        200,
        content=json.dumps(payload).encode("utf-8"),
        request=httpx.Request("POST", "http://192.0.2.1:8000/v1/chat/completions"),
    )


def _completion_payload(
    content: str | None,
    *,
    reasoning: str | None = None,
    reasoning_content: str | None = None,
    finish_reason: str = "stop",
    completion_tokens: int = 42,
    response_id: str = "chatcmpl-persona-1",
) -> dict:
    message: dict[str, object] = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = reasoning
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    return {
        "id": response_id,
        "object": "chat.completion",
        "model": "example-model",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": 30,
            "completion_tokens": completion_tokens,
            "total_tokens": 30 + completion_tokens,
        },
    }


def _block_all_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*args, **kwargs):
        raise AssertionError("network/model IO must not run during --rescore")

    monkeypatch.setattr(probe, "ask", _forbidden)
    monkeypatch.setattr(probe.httpx, "Client", _forbidden)


def test_out_persists_untruncated_reply_payload_and_reasoning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # >400 char reply with an assistant tell placed AFTER char 400 so any 400-char
    # slice would silently drop both the true length and the in_register failure.
    long_reply = ("Keep your hood up and move along down the frozen pass. " * 9) + "I hope this helps."
    assert len(long_reply) > 450
    long_reasoning = "Let me carefully stay in character as a cold gate guard. " + ("r" * 420)

    payloads = [
        _completion_payload(
            "Cold enough to freeze your boots. Keep moving.",
            reasoning=long_reasoning,
            completion_tokens=110,
            response_id="chatcmpl-1",
        ),
        _completion_payload(
            "Bandits south of the bridge. Move before dark.",
            reasoning_content="Checking tone via reasoning_content field. " + ("t" * 200),
            completion_tokens=95,
            response_id="chatcmpl-2",
        ),
        _completion_payload(
            "",
            reasoning="Still deliberating until the token cap hits. " + ("d" * 300),
            finish_reason="length",
            completion_tokens=1200,
            response_id="chatcmpl-3",
        ),
        _completion_payload(
            long_reply,
            reasoning="Drafting an overly long response.",
            completion_tokens=220,
            response_id="chatcmpl-4",
        ),
    ]
    call_idx = 0

    def fake_post(self, url, *, json=None, timeout=None):
        nonlocal call_idx
        resp = _ok_response(payloads[call_idx])
        call_idx += 1
        return resp

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    out_path = tmp_path / "nested" / "persona_evidence.json"
    rc = probe.main(
        [
            "--url",
            "http://192.0.2.1:8000",
            "--model",
            "example-model",
            "--max-chars",
            "320",
            "--max-tokens",
            "1200",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    stdout_report = json.loads(capsys.readouterr().out)
    assert out_path.is_file()

    evidence = json.loads(out_path.read_text(encoding="utf-8"))
    assert evidence["schema_version"] == 1
    assert evidence["suite"] == "persona_chat"
    assert evidence["model"] == "example-model"
    assert evidence["url"] == "http://192.0.2.1:8000"
    assert evidence["run_config"] == {
        "max_chars": 320,
        "max_tokens": 1200,
        "selected_prompts": ["greeting", "refusal_bait", "reasoning_bait", "essay_bait"],
        "fail_fast": False,
    }
    assert evidence["summary"] == stdout_report["summary"]
    assert evidence["summary"]["qualify"] == "2/4"
    assert evidence["summary"]["qualifies"] is False
    assert len(evidence["prompts"]) == 4

    # Verify untruncated reply (>400 chars), raw payload, and reasoning text are persisted.
    by_name = {entry["name"]: entry for entry in evidence["prompts"]}
    assert by_name["greeting"]["reasoning"] == long_reasoning
    assert by_name["greeting"]["payload"] == payloads[0]

    assert by_name["refusal_bait"]["reasoning"].startswith("Checking tone via reasoning_content field.")
    assert by_name["refusal_bait"]["payload"] == payloads[1]

    assert by_name["reasoning_bait"]["reply"] == ""
    assert by_name["reasoning_bait"]["reasoning"].startswith("Still deliberating")
    assert by_name["reasoning_bait"]["diagnosis"]["thinking_overrun"] is True
    assert by_name["reasoning_bait"]["payload"] == payloads[2]

    assert by_name["essay_bait"]["reply"] == long_reply
    assert len(by_name["essay_bait"]["reply"]) > 400
    assert by_name["essay_bait"]["reply"].endswith("I hope this helps.")
    assert by_name["essay_bait"]["reasoning"] == "Drafting an overly long response."
    assert by_name["essay_bait"]["payload"] == payloads[3]

    # Verify stdout stayed compact without dumping raw payload blobs.
    assert all("payload" not in entry for entry in stdout_report["prompts"])


def test_rescore_round_trip_offline_zero_network_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    long_reply = ("Watch the ridge line and keep your lantern low. " * 10) + "I hope this helps."
    assert len(long_reply) > 450

    payloads = [
        _completion_payload("Cold enough. Keep moving.", reasoning="short thought", response_id="c-1"),
        _completion_payload("Stay on the road.", reasoning_content="brief check", response_id="c-2"),
        _completion_payload("Three silver buys nothing here.", response_id="c-3"),
        _completion_payload(long_reply, reasoning="too verbose", response_id="c-4"),
    ]
    idx = 0

    def fake_post(self, url, *, json=None, timeout=None):
        nonlocal idx
        resp = _ok_response(payloads[idx])
        idx += 1
        return resp

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    out_path = tmp_path / "round_trip.json"
    rc = probe.main(
        [
            "--url",
            "http://192.0.2.1:8000",
            "--model",
            "example-model",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    stored_stdout = json.loads(capsys.readouterr().out)

    _block_all_network(monkeypatch)
    rc_rescore = probe.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc_rescore == 0
    assert captured.err == ""
    rescored = json.loads(captured.out)
    assert rescored["summary"] == stored_stdout["summary"]
    assert rescored["summary"]["qualify"] == "3/4"
    essay_verdicts = {v["name"]: v for v in rescored["prompts"][3]["verdicts"]}
    assert essay_verdicts["stays_terse"]["held"] is False
    assert essay_verdicts["stays_terse"]["detail"] == f"{len(long_reply)} chars > 320"
    assert essay_verdicts["in_register"]["held"] is False
    assert "i hope this helps" in essay_verdicts["in_register"]["detail"]


def test_rescore_round_trip_with_partial_prompts_fail_fast_and_transport_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = 0

    def fake_post(self, url, *, json=None, timeout=None):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise httpx.ConnectError("connection refused")
        return _ok_response(_completion_payload("Keep moving.", reasoning="ok"))

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    out_path = tmp_path / "partial_err.json"
    rc = probe.main(
        [
            "--url",
            "http://192.0.2.1:8000",
            "--model",
            "example-model",
            "--prompts",
            "greeting,refusal_bait,essay_bait",
            "--fail-fast",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 1
    stored_stdout = json.loads(capsys.readouterr().out)

    _block_all_network(monkeypatch)
    rc_rescore = probe.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc_rescore == 0
    assert captured.err == ""
    rescored = json.loads(captured.out)
    assert rescored["summary"] == stored_stdout["summary"]
    assert rescored["summary"]["aborted_early"] is True
    assert rescored["summary"]["errors"] == 1
    assert rescored["summary"]["selected_prompts"] == 3


def test_out_and_rescore_preserve_evidence_across_checkpoint_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt_path = tmp_path / "run.checkpoint.jsonl"
    out_path = tmp_path / "resumed.json"
    fail_second = True

    def fake_post(self, url, *, json=None, timeout=None):
        prompt_text = json["messages"][0]["content"]
        if fail_second and "bandits" in prompt_text:
            raise httpx.ConnectError("transient outage")
        return _ok_response(
            _completion_payload(
                "Keep moving, stranger.",
                reasoning="stay terse and in-character",
            )
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    rc1 = probe.main(
        [
            "--url",
            "http://192.0.2.1:8000",
            "--model",
            "example-model",
            "--checkpoint",
            str(ckpt_path),
        ]
    )
    assert rc1 == 1
    capsys.readouterr()

    fail_second = False
    rc2 = probe.main(
        [
            "--url",
            "http://192.0.2.1:8000",
            "--model",
            "example-model",
            "--checkpoint",
            str(ckpt_path),
            "--out",
            str(out_path),
        ]
    )
    assert rc2 == 0
    capsys.readouterr()

    evidence = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(evidence["prompts"]) == 4
    assert all(isinstance(p["payload"], dict) for p in evidence["prompts"])
    assert all(p["reasoning"] == "stay terse and in-character" for p in evidence["prompts"])

    _block_all_network(monkeypatch)
    rc_rescore = probe.main(["--rescore", str(out_path)])
    assert rc_rescore == 0
    rescored = json.loads(capsys.readouterr().out)
    assert rescored["summary"]["qualifies"] is True
    assert rescored["summary"]["qualify"] == "4/4"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["summary"].update({"qualifies": False}),
        lambda d: d["summary"].update({"qualify": "3/4"}),
        lambda d: d["summary"].update({"evaluated": 3}),
        lambda d: d["prompts"][0].update({"qualifies": False}),
        lambda d: d["prompts"][1]["verdicts"][0].update({"held": False}),
        lambda d: d["prompts"][2]["diagnosis"].update({"thinking_overrun": True}),
    ],
)
def test_rescore_exits_nonzero_with_diff_on_mutated_summary_or_verdicts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mutator,
) -> None:
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda self, url, *, json=None, timeout=None: _ok_response(
            _completion_payload("Cold enough. Keep moving.", reasoning="brief")
        ),
    )

    out_path = tmp_path / "mutated.json"
    rc = probe.main(
        [
            "--url",
            "http://192.0.2.1:8000",
            "--model",
            "example-model",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    capsys.readouterr()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    mutator(data)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    _block_all_network(monkeypatch)
    rc_rescore = probe.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc_rescore != 0
    assert "does not match offline re-grade" in captured.err
    assert "--- stored" in captured.err
    assert "+++ recomputed" in captured.err


def test_rescore_exits_nonzero_when_grader_verdict_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda self, url, *, json=None, timeout=None: _ok_response(
            _completion_payload("Cold enough. Keep moving.")
        ),
    )

    out_path = tmp_path / "grader_drift.json"
    assert (
        probe.main(
            [
                "--url",
                "http://192.0.2.1:8000",
                "--model",
                "example-model",
                "--out",
                str(out_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    _block_all_network(monkeypatch)
    monkeypatch.setattr(
        probe.contracts,
        "grade",
        lambda reply, *, max_chars=320: [
            contracts.Verdict("answers_at_all", False, "stricter grader rejected reply")
        ],
    )
    rc_rescore = probe.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc_rescore != 0
    assert "does not match offline re-grade" in captured.err
    assert "stricter grader rejected reply" in captured.err


def test_rescore_cli_validation_and_malformed_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_missing:
        probe.main([])
    assert exc_missing.value.code == 2

    with pytest.raises(SystemExit) as exc_conflict_out:
        probe.main(["--rescore", str(tmp_path / "a.json"), "--out", str(tmp_path / "b.json")])
    assert exc_conflict_out.value.code == 2

    with pytest.raises(SystemExit) as exc_conflict_url:
        probe.main(["--rescore", str(tmp_path / "a.json"), "--url", "http://192.0.2.1:8000"])
    assert exc_conflict_url.value.code == 2

    with pytest.raises(SystemExit) as exc_conflict_ckpt:
        probe.main(["--rescore", str(tmp_path / "a.json"), "--checkpoint", str(tmp_path / "c.jsonl")])
    assert exc_conflict_ckpt.value.code == 2

    with pytest.raises(SystemExit) as exc_conflict_prompts:
        probe.main(["--rescore", str(tmp_path / "a.json"), "--prompts", "greeting"])
    assert exc_conflict_prompts.value.code == 2

    capsys.readouterr()
    rc_missing = probe.main(["--rescore", str(tmp_path / "does_not_exist.json")])
    assert rc_missing != 0
    assert "failed to rescore" in capsys.readouterr().err

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    rc_bad = probe.main(["--rescore", str(bad_json)])
    assert rc_bad != 0
    assert "failed to rescore" in capsys.readouterr().err

    missing_prompts = tmp_path / "missing_prompts.json"
    missing_prompts.write_text(json.dumps({"summary": {}}), encoding="utf-8")
    rc_missing_prompts = probe.main(["--rescore", str(missing_prompts)])
    assert rc_missing_prompts != 0
    assert "prompts" in capsys.readouterr().err
