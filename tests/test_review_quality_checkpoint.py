"""Offline unit tests for tools/checkpoint.py::RunCheckpoint integration in rq_runner.py."""

from __future__ import annotations

import asyncio
import json
import sys

import checkpoint
import pytest
import rq_corpus
import rq_runner


def _sample_cases() -> list[rq_corpus.Case]:
    """Return two deterministic synthetic 10k cases (one bug, one clean) for offline tests."""
    return [
        rq_corpus.build_case("off_by_one", "10k"),
        rq_corpus.build_case("clean", "10k"),
    ]


def _accurate_reply(case: rq_corpus.Case) -> str:
    """Build a valid JSON model reply matching ``case`` (catch on bug, empty on clean)."""
    if not case.has_bug:
        return json.dumps({"findings": []})
    return json.dumps(
        {
            "findings": [
                {
                    "path": case.path,
                    "line": case.line,
                    "rule": "bug",
                    "severity": "high",
                    "message": f"defect: {case.keywords[0]}",
                }
            ]
        }
    )


def test_checkpoint_writes_resumes_skips_completed_and_preserves_canonical_order(tmp_path, monkeypatch):
    """Verify RunCheckpoint writes completed rows, skips them on resume, and keeps canonical order."""
    cases = _sample_cases()
    by_diff = {c.diff: c for c in cases}
    ckpt_path = tmp_path / "rq.checkpoint.jsonl"
    calls_run1: list[tuple[str, str]] = []
    calls_run2: list[tuple[str, str]] = []

    async def fake_call_run1(_client, _key, model, _extra, diff, _system=rq_runner.SYSTEM):
        case = by_diff[diff]
        calls_run1.append((model, case.case_id))
        if model == "glm-5.2" and case.case_id == cases[1].case_id:
            return {"failure": "error", "detail": "HTTP 503", "seconds": 0.4}
        if case.case_id == cases[0].case_id:
            await asyncio.sleep(0.02)
        return {"text": _accurate_reply(case), "seconds": 1.2, "in_tok": 200, "out_tok": 40}

    monkeypatch.setattr(rq_runner, "call", fake_call_run1)
    rows1 = asyncio.run(
        rq_runner.run(
            ["hy3", "glm-5.2"],
            reps=1,
            concurrency=4,
            key="test-key",
            cases=cases,
            checkpoint=ckpt_path,
        )
    )
    assert len(calls_run1) == 4
    expected_order = [
        ("hy3", cases[0].case_id, 0),
        ("hy3", cases[1].case_id, 0),
        ("glm-5.2", cases[0].case_id, 0),
        ("glm-5.2", cases[1].case_id, 0),
    ]
    assert [(r["model"], r["case"], r["rep"]) for r in rows1] == expected_order
    assert rows1[3]["status"] == "error"

    lines = [json.loads(line) for line in ckpt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines[0]["type"] == "meta"
    assert len(lines) == 4  # meta + 3 non-error items (transport error excluded)

    async def fake_call_run2(_client, _key, model, _extra, diff, _system=rq_runner.SYSTEM):
        case = by_diff[diff]
        calls_run2.append((model, case.case_id))
        return {"text": _accurate_reply(case), "seconds": 0.8, "in_tok": 180, "out_tok": 30}

    monkeypatch.setattr(rq_runner, "call", fake_call_run2)
    rows2 = asyncio.run(
        rq_runner.run(
            ["hy3", "glm-5.2"],
            reps=1,
            concurrency=4,
            key="test-key",
            cases=cases,
            checkpoint=ckpt_path,
        )
    )
    assert calls_run2 == [("glm-5.2", cases[1].case_id)]
    assert [(r["model"], r["case"], r["rep"]) for r in rows2] == expected_order
    assert rows2[0] == rows1[0]
    assert rows2[1] == rows1[1]
    assert rows2[2] == rows1[2]
    assert rows2[3]["status"] == "empty"
    assert rows2[3]["fp"] == 0


def test_checkpoint_raises_on_metadata_mismatch_before_model_calls(tmp_path, monkeypatch):
    """Verify RunCheckpoint raises CheckpointError on metadata mismatch without calling models."""
    cases = _sample_cases()
    ckpt_path = tmp_path / "mismatch.checkpoint.jsonl"

    async def fake_call(_client, _key, _model, _extra, diff, _system=rq_runner.SYSTEM):
        case = next(c for c in cases if c.diff == diff)
        return {"text": _accurate_reply(case), "seconds": 1.0, "in_tok": 100, "out_tok": 20}

    monkeypatch.setattr(rq_runner, "call", fake_call)
    asyncio.run(
        rq_runner.run(["hy3"], reps=1, concurrency=2, key="test-key", cases=cases, checkpoint=ckpt_path)
    )

    async def fail_if_called(*_args, **_kwargs):
        raise AssertionError("model must not be called on checkpoint metadata mismatch")

    monkeypatch.setattr(rq_runner, "call", fail_if_called)
    with pytest.raises(checkpoint.CheckpointError, match="metadata mismatch for 'reps'"):
        asyncio.run(
            rq_runner.run(["hy3"], reps=2, concurrency=2, key="test-key", cases=cases, checkpoint=ckpt_path)
        )
    with pytest.raises(checkpoint.CheckpointError, match="metadata mismatch for 'models'"):
        asyncio.run(
            rq_runner.run(
                ["glm-5.2"], reps=1, concurrency=2, key="test-key", cases=cases, checkpoint=ckpt_path
            )
        )
    with pytest.raises(checkpoint.CheckpointError, match="metadata mismatch for 'system_sha256'"):
        asyncio.run(
            rq_runner.run(
                ["hy3"],
                reps=1,
                concurrency=2,
                key="test-key",
                cases=cases,
                system="custom system prompt",
                checkpoint=ckpt_path,
            )
        )


def test_checkpoint_recovers_truncated_jsonl_tail_and_appends_cleanly(tmp_path, monkeypatch):
    """Verify a crash-truncated trailing JSONL line is recovered and remaining items complete cleanly."""
    cases = _sample_cases()
    by_diff = {c.diff: c for c in cases}
    ckpt_path = tmp_path / "truncated.checkpoint.jsonl"
    resumed_calls: list[str] = []

    async def fake_call_partial(_client, _key, _model, _extra, diff, _system=rq_runner.SYSTEM):
        case = by_diff[diff]
        if case.case_id == cases[1].case_id:
            return {"failure": "error", "detail": "ConnectError", "seconds": 0.2}
        return {"text": _accurate_reply(case), "seconds": 1.0, "in_tok": 100, "out_tok": 20}

    monkeypatch.setattr(rq_runner, "call", fake_call_partial)
    asyncio.run(
        rq_runner.run(["hy3"], reps=1, concurrency=1, key="test-key", cases=cases, checkpoint=ckpt_path)
    )

    with ckpt_path.open("ab") as fh:
        fh.write(b'{"type":"item","key":"[\\"hy3\\",\\"clean-10k\\",0]","value":{"model":')

    async def fake_call_resumed(_client, _key, _model, _extra, diff, _system=rq_runner.SYSTEM):
        case = by_diff[diff]
        resumed_calls.append(case.case_id)
        return {"text": _accurate_reply(case), "seconds": 0.9, "in_tok": 110, "out_tok": 15}

    monkeypatch.setattr(rq_runner, "call", fake_call_resumed)
    rows = asyncio.run(
        rq_runner.run(["hy3"], reps=1, concurrency=1, key="test-key", cases=cases, checkpoint=ckpt_path)
    )
    assert resumed_calls == [cases[1].case_id]
    assert [r["case"] for r in rows] == [cases[0].case_id, cases[1].case_id]
    lines = [json.loads(line) for line in ckpt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [line["type"] for line in lines] == ["meta", "item", "item"]


def test_cli_checkpoint_flag_wires_to_run_and_default_omits_checkpoint(tmp_path, monkeypatch):
    """Verify --checkpoint passes Path to rq_runner.run() and omitting it passes None."""
    cases = _sample_cases()
    ckpt_path = tmp_path / "cli.checkpoint.jsonl"
    out_dir = tmp_path / "out"
    seen_checkpoints: list[object] = []

    async def fake_run(
        models,
        reps,
        concurrency,
        key,
        run_cases,
        system=rq_runner.SYSTEM,
        warmup=False,
        corpus_version="v1",
        checkpoint=None,
    ):
        seen_checkpoints.append(checkpoint)
        return [
            {
                "model": models[0],
                "case": run_cases[0].case_id,
                "kind": run_cases[0].kind,
                "size": run_cases[0].size,
                "rep": 0,
                "corpus_version": corpus_version,
                "status": "ok",
                "caught": True,
                "fp": 0,
                "findings": 1,
                "seconds": 1.0,
                "in_tok": 100,
                "out_tok": 20,
                "cost": 0.0,
                "detail": None,
            }
        ]

    monkeypatch.setattr(rq_runner, "load_corpus", lambda _ver, _sizes: cases)
    monkeypatch.setattr(rq_runner, "run", fake_run)

    base_argv = [
        "rq_runner.py",
        "--base-url",
        "http://192.0.2.10:8080/v1/chat/completions",
        "--models",
        "demo-model",
        "--reps",
        "1",
        "--sizes",
        "10k",
        "--out",
        str(out_dir),
    ]
    monkeypatch.setattr(sys, "argv", base_argv)
    assert rq_runner.main() == 0
    assert seen_checkpoints == [None]
    assert not ckpt_path.exists()

    monkeypatch.setattr(sys, "argv", [*base_argv, "--checkpoint", str(ckpt_path)])
    assert rq_runner.main() == 0
    assert seen_checkpoints == [None, ckpt_path]
