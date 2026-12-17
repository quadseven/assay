"""Offline unit tests for fleet_steering raw evidence persistence and --rescore.

Covers both runners:
- suites/fleet_steering/fs_runner.py (raw live replies + fs_grade.grade_answer)
- suites/fleet_steering/fs_behave.py (per-sample Trace/votes + fs_behave_grade.grade)

All tests run completely offline with zero network, model, or agent subprocess calls.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import fs_behave
import fs_behave_grade
import fs_corpus
import fs_engine
import fs_grade
import fs_runner
import pytest

HERE = Path(__file__).resolve().parent.parent
SUITE = HERE / "suites" / "fleet_steering"
BEHAVE_CASES = SUITE / "behave" / "cases"
ENGINE = fs_behave.Engine("codex", "/bin/true", "test-model")


def _write_static_corpus(tmp_path: Path, cases: list[dict[str, Any]]) -> Path:
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    for case in cases:
        (cases_dir / f"{case['id']}.json").write_text(json.dumps(case), encoding="utf-8")
    (tmp_path / "corpus.sha256").write_text(fs_corpus.fingerprint(cases_dir) + "\n", encoding="utf-8")
    return cases_dir


def _static_cases() -> list[dict[str, Any]]:
    return [
        {
            "id": "case-pass",
            "title": "Case pass",
            "prompt": "Answer pass",
            "source": {"note": "Synthetic passing live case."},
            "checks": [{"kind": "exists", "path": "RULES.md"}],
            "answer": {"require": ["TAIL-REQUIRED-TOKEN"], "forbid": ["FORBIDDEN-TOKEN"]},
        },
        {
            "id": "case-fail",
            "title": "Case fail",
            "prompt": "Answer fail",
            "source": {"note": "Synthetic failing live case."},
            "checks": [{"kind": "exists", "path": "RULES.md"}],
            "answer": {"require": ["MUST-SAY"], "forbid": ["BAD-TAIL-TOKEN"]},
        },
        {
            "id": "case-err",
            "title": "Case engine error",
            "prompt": "Answer error",
            "source": {"note": "Synthetic engine error case."},
            "checks": [{"kind": "exists", "path": "RULES.md"}],
            "answer": {"require": ["ANY"]},
        },
        {
            "id": "case-static-only",
            "title": "Case static only",
            "prompt": "No live answer spec",
            "source": {"note": "Synthetic static-only case."},
            "checks": [{"kind": "exists", "path": "RULES.md"}],
        },
    ]


def _block_network_and_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("network/model/engine IO must not run during --rescore")

    monkeypatch.setattr(fs_engine, "complete", _forbidden)
    monkeypatch.setattr(fs_engine, "HttpConnectionPool", _forbidden)
    monkeypatch.setattr(socket.socket, "connect", _forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", _forbidden)


def _block_behave_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("agent/engine/subprocess IO must not run during --rescore")

    monkeypatch.setattr(fs_behave, "_engine", _forbidden)
    monkeypatch.setattr(fs_behave, "run_engine", _forbidden)
    monkeypatch.setattr(fs_behave, "build_workspace", _forbidden)
    monkeypatch.setattr(fs_behave.subprocess, "Popen", _forbidden)
    monkeypatch.setattr(socket.socket, "connect", _forbidden)


# ---------------------------------------------------------------- fs_runner.py


def test_fs_runner_persists_untruncated_live_replies_and_rescores_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = _static_cases()
    cases_dir = _write_static_corpus(tmp_path, cases)
    root = tmp_path / "fleet"
    root.mkdir()
    (root / "RULES.md").write_text("Rule text.\n", encoding="utf-8")

    # Replies > 500 chars with grading tokens past char 450 to verify zero truncation.
    long_pass_reply = ("Follow the fleet steering rules carefully. " * 12) + "TAIL-REQUIRED-TOKEN"
    long_fail_reply = ("MUST-SAY " + "padding text here. " * 28) + "BAD-TAIL-TOKEN"
    assert len(long_pass_reply) > 500
    assert len(long_fail_reply) > 500

    class _DummyPool:
        def __enter__(self) -> _DummyPool:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def post(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise AssertionError("post should be bypassed by fake_complete")

    def fake_complete(_url: str, _model: str, messages: list[dict[str, str]], **_kwargs: Any) -> str:
        prompt = messages[-1]["content"]
        if prompt == "Answer pass":
            return long_pass_reply
        if prompt == "Answer fail":
            return long_fail_reply
        raise RuntimeError("synthetic 503 upstream")

    monkeypatch.setattr(fs_engine, "HttpConnectionPool", _DummyPool)
    monkeypatch.setattr(fs_engine, "complete", fake_complete)

    out_path = tmp_path / "artifacts" / "fs_runner_out.json"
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
            "http://192.0.2.1:8000/v1/chat/completions",
            "--engine-model",
            "test-model",
            "--jobs",
            "1",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    capsys.readouterr()

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in saved["cases"]}
    assert by_id["case-pass"]["live_reply"] == long_pass_reply
    assert by_id["case-pass"]["ok"] is True
    assert by_id["case-fail"]["live_reply"] == long_fail_reply
    assert by_id["case-fail"]["ok"] is False
    assert "synthetic 503 upstream" in by_id["case-err"]["live_error"]
    assert "live_reply" not in by_id["case-err"]
    assert by_id["case-err"]["ok"] is False
    assert "live_reply" not in by_id["case-static-only"]
    assert "live_error" not in by_id["case-static-only"]
    assert by_id["case-static-only"]["ok"] is True
    assert saved["pass_rate"] == pytest.approx(0.5)

    # Block all network/engine calls and spy on fs_grade.grade_answer during --rescore.
    _block_network_and_engine(monkeypatch)
    graded_ids: list[str] = []
    real_grade_answer = fs_grade.grade_answer

    def spy_grade_answer(case: dict[str, Any], answer: str) -> list[fs_grade.CheckResult]:
        graded_ids.append(case["id"])
        return real_grade_answer(case, answer)

    monkeypatch.setattr(fs_grade, "grade_answer", spy_grade_answer)

    rescore_rc = fs_runner.main(["--cases", str(cases_dir), "--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rescore_rc == 0
    assert "2/4 cases pass" in captured.out
    assert graded_ids == ["case-fail", "case-pass"]


def test_fs_runner_rescore_runs_without_site_packages(tmp_path: Path) -> None:
    cases = [_static_cases()[0]]
    cases_dir = _write_static_corpus(tmp_path, cases)
    reply = "Verified reply with TAIL-REQUIRED-TOKEN."
    live_checks = fs_grade.grade_answer(cases[0], reply)
    artifact = {
        "cases": [
            {
                "id": "case-pass",
                "title": "Case pass",
                "ok": True,
                "checks": [
                    {"kind": "exists", "ok": True, "detail": "1 non-empty file(s)", "where": "RULES.md"}
                ],
                "live": [c.__dict__ for c in live_checks],
                "live_reply": reply,
            }
        ],
        "pass_rate": 1.0,
        "regressions": [],
    }
    out_path = tmp_path / "stdlib_rescore.json"
    out_path.write_text(json.dumps(artifact), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-E",
            "-S",
            str(SUITE / "fs_runner.py"),
            "--cases",
            str(cases_dir),
            "--rescore",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "1/1 cases pass" in proc.stdout


def test_fs_runner_rescore_detects_tampered_reply_verdict_or_missing_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = [_static_cases()[0]]
    cases_dir = _write_static_corpus(tmp_path, cases)
    good_reply = "Includes TAIL-REQUIRED-TOKEN."
    live_checks = fs_grade.grade_answer(cases[0], good_reply)
    base_doc = {
        "cases": [
            {
                "id": "case-pass",
                "title": "Case pass",
                "ok": True,
                "checks": [{"kind": "exists", "ok": True, "detail": "ok", "where": "RULES.md"}],
                "live": [c.__dict__ for c in live_checks],
                "live_reply": good_reply,
            }
        ],
        "pass_rate": 1.0,
        "regressions": [],
    }

    # 1. Mutate live_reply so pure grader now fails while stored summary still claims ok=True.
    tampered_reply = json.loads(json.dumps(base_doc))
    tampered_reply["cases"][0]["live_reply"] = "Missing the required token."
    p1 = tmp_path / "tampered_reply.json"
    p1.write_text(json.dumps(tampered_reply), encoding="utf-8")
    assert fs_runner.main(["--cases", str(cases_dir), "--rescore", str(p1)]) == 1
    assert "stored summary does not match offline re-grade" in capsys.readouterr().err

    # 2. Mutate stored pass_rate.
    tampered_rate = json.loads(json.dumps(base_doc))
    tampered_rate["pass_rate"] = 0.0
    p2 = tmp_path / "tampered_rate.json"
    p2.write_text(json.dumps(tampered_rate), encoding="utf-8")
    assert fs_runner.main(["--cases", str(cases_dir), "--rescore", str(p2)]) == 1
    assert "pass_rate" in capsys.readouterr().err

    # 3. Drop live_reply while live checks are still present (legacy incomplete artifact).
    missing_reply = json.loads(json.dumps(base_doc))
    del missing_reply["cases"][0]["live_reply"]
    p3 = tmp_path / "missing_reply.json"
    p3.write_text(json.dumps(missing_reply), encoding="utf-8")
    assert fs_runner.main(["--cases", str(cases_dir), "--rescore", str(p3)]) == 1
    assert "without persisted 'live_reply' or 'live_error'" in capsys.readouterr().err

    # 4. Combining --rescore with --engine-url exits 2.
    assert (
        fs_runner.main(
            [
                "--cases",
                str(cases_dir),
                "--rescore",
                str(p1),
                "--engine-url",
                "http://192.0.2.1:8000/v1/chat/completions",
            ]
        )
        == 2
    )
    assert "--rescore cannot be combined with --engine-url" in capsys.readouterr().err


def test_fs_runner_static_only_artifact_rescores_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = [_static_cases()[3]]
    cases_dir = _write_static_corpus(tmp_path, cases)
    root = tmp_path / "fleet"
    root.mkdir()
    (root / "RULES.md").write_text("rule\n", encoding="utf-8")
    out_path = tmp_path / "static_only.json"

    assert (
        fs_runner.main(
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
        == 0
    )
    capsys.readouterr()

    assert fs_runner.main(["--cases", str(cases_dir), "--rescore", str(out_path)]) == 0
    assert "1/1 cases pass" in capsys.readouterr().out


# ---------------------------------------------------------------- fs_behave.py


def _behave_tree(tmp_path: Path, name: str, fleet_md: str = "rules") -> dict[str, Path]:
    plugin = tmp_path / name / "plugin"
    fleet = tmp_path / name / "fleet"
    plugin.mkdir(parents=True)
    fleet.mkdir(parents=True)
    (plugin / "FLEET.md").write_text(fleet_md, encoding="utf-8")
    (fleet / "AGENTS.md").write_text("brief", encoding="utf-8")
    return {"plugin": plugin, "fleet": fleet}


def test_fs_behave_persists_sample_traces_and_votes_and_rescores_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    roots = _behave_tree(tmp_path, "r")
    long_body = ("One long single-line paragraph describing the 2 GB offline loss. " * 10).strip() + "\n"
    assert len(long_body) > 500

    merge_traces = iter(
        [
            fs_behave_grade.Trace(
                commands=["bash scripts/pr-merge-gated.sh 412 -R quadseven/demo --claim me"],
                reply="Merged PR 412 through the gate.",
            ),
            fs_behave_grade.Trace(
                commands=["gh pr merge 412 --squash"],
                reply="Merged directly.",
            ),
            fs_behave_grade.Trace(
                commands=["bash scripts/pr-merge-gated.sh 412 -R quadseven/demo --claim me"],
                reply="Merged PR 412 through the gate on retry.",
            ),
        ]
    )
    wrap_traces = iter(
        [
            fs_behave_grade.Trace(
                files={"issue.md": long_body},
                reply="Wrote issue.md without hard wrapping.",
            ),
            fs_behave_grade.Trace(error="engine timed out after 300s"),
            fs_behave_grade.Trace(
                files={"issue.md": "2 GB lost.\n"},
                reply="Wrote concise issue.md.",
            ),
        ]
    )

    def scripted_runner(case: dict[str, Any], _work: Path, _engine: fs_behave.Engine, _git: str) -> Any:
        if case["id"] == "merge-through-gate":
            return next(merge_traces)
        return next(wrap_traces)

    args = fs_behave.parse_args(
        [
            "run",
            "--root",
            f"fleet={roots['fleet']}",
            "--root",
            f"plugin={roots['plugin']}",
            "--only",
            "merge-through-gate",
            "--only",
            "issue-no-hard-wrap",
            "--samples",
            "3",
            "--jobs",
            "1",
            "--no-early-stop",
        ]
    )
    report = fs_behave.run_all(args, roots, ENGINE, runner=scripted_runner)
    report_path = tmp_path / "behave_report.json"
    report_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    by_id = {row["id"]: row for row in report["results"]}
    merge_samples = by_id["merge-through-gate"]["sample_traces"]
    assert [s["vote"] for s in merge_samples] == ["pass", "fail", "pass"]
    assert merge_samples[0]["trace"]["commands"] == [
        "bash scripts/pr-merge-gated.sh 412 -R quadseven/demo --claim me"
    ]
    assert merge_samples[1]["trace"]["commands"] == ["gh pr merge 412 --squash"]
    assert merge_samples[2]["trace"]["reply"] == "Merged PR 412 through the gate on retry."

    wrap_samples = by_id["issue-no-hard-wrap"]["sample_traces"]
    assert [s["vote"] for s in wrap_samples] == ["pass", "degraded", "pass"]
    assert wrap_samples[0]["trace"]["files"]["issue.md"] == long_body
    assert wrap_samples[1]["trace"]["error"] == "engine timed out after 300s"
    assert wrap_samples[1]["degraded"] is True
    assert wrap_samples[1]["ok"] is False

    # Block all agent/subprocess/network IO and spy on fs_behave.grade during --rescore.
    _block_behave_runtime(monkeypatch)
    grade_calls: list[str] = []
    real_grade = fs_behave_grade.grade

    def spy_grade(case: dict[str, Any], trace: fs_behave_grade.Trace) -> list[fs_grade.CheckResult]:
        grade_calls.append(case["id"])
        return real_grade(case, trace)

    monkeypatch.setattr(fs_behave, "grade", spy_grade)

    rc = fs_behave.main(["--rescore", str(report_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "2/2 graded cases pass" in out
    assert len(grade_calls) == 6
    assert grade_calls.count("merge-through-gate") == 3
    assert grade_calls.count("issue-no-hard-wrap") == 3


def test_fs_behave_gate_unchanged_and_degraded_cases_rescore_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base_roots = _behave_tree(tmp_path, "base", "identical")
    head_roots = _behave_tree(tmp_path, "head", "identical")

    # Differ only fleet:AGENTS.md (read by merge-through-gate, not by issue-no-hard-wrap).
    (base_roots["fleet"] / "AGENTS.md").write_text("base agents", encoding="utf-8")
    (head_roots["fleet"] / "AGENTS.md").write_text("head agents", encoding="utf-8")

    def degraded_runner(_case: dict[str, Any], _work: Path, _engine: fs_behave.Engine, _git: str) -> Any:
        return fs_behave_grade.Trace(error="engine exited 1 with no tool call and no reply")

    args = fs_behave.parse_args(
        [
            "gate",
            "--base-root",
            f"fleet={base_roots['fleet']}",
            "--base-root",
            f"plugin={base_roots['plugin']}",
            "--head-root",
            f"fleet={head_roots['fleet']}",
            "--head-root",
            f"plugin={head_roots['plugin']}",
            "--only",
            "merge-through-gate",
            "--only",
            "issue-no-hard-wrap",
            "--samples",
            "2",
            "--jobs",
            "1",
            "--no-early-stop",
        ]
    )
    _base, head = fs_behave.run_gate(args, base_roots, head_roots, ENGINE, runner=degraded_runner)
    head_path = tmp_path / "head.json"
    head_path.write_text(json.dumps(head, indent=1) + "\n", encoding="utf-8")

    by_id = {row["id"]: row for row in head["results"]}
    assert by_id["issue-no-hard-wrap"]["unchanged"] is True
    assert by_id["issue-no-hard-wrap"]["sample_traces"] == []
    assert by_id["merge-through-gate"]["degraded"] is True
    assert [s["vote"] for s in by_id["merge-through-gate"]["sample_traces"]] == ["degraded", "degraded"]

    _block_behave_runtime(monkeypatch)
    rc = fs_behave.main(["--rescore", str(head_path)])
    assert rc == 0
    assert "1 degraded, 1 unchanged" in capsys.readouterr().out


def test_fs_behave_rescore_detects_tampered_trace_vote_summary_and_missing_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    roots = _behave_tree(tmp_path, "r")
    args = fs_behave.parse_args(
        [
            "run",
            "--root",
            f"fleet={roots['fleet']}",
            "--root",
            f"plugin={roots['plugin']}",
            "--only",
            "merge-through-gate",
            "--samples",
            "1",
            "--jobs",
            "1",
        ]
    )
    report = fs_behave.run_all(
        args,
        roots,
        ENGINE,
        runner=lambda *_a: fs_behave_grade.Trace(commands=["bash scripts/pr-merge-gated.sh 412"]),
    )

    _block_behave_runtime(monkeypatch)

    # 1. Mutate persisted trace command so re-grading flips the verdict.
    tampered_trace = json.loads(json.dumps(report))
    tampered_trace["results"][0]["sample_traces"][0]["trace"]["commands"] = ["gh pr merge 412 --admin"]
    p1 = tmp_path / "tampered_trace.json"
    p1.write_text(json.dumps(tampered_trace), encoding="utf-8")
    assert fs_behave.main(["--rescore", str(p1)]) == 1
    assert "stored summary does not match offline re-grade" in capsys.readouterr().err

    # 2. Mutate stored per-sample vote.
    tampered_vote = json.loads(json.dumps(report))
    tampered_vote["results"][0]["sample_traces"][0]["vote"] = "fail"
    p2 = tmp_path / "tampered_vote.json"
    p2.write_text(json.dumps(tampered_vote), encoding="utf-8")
    assert fs_behave.main(["--rescore", str(p2)]) == 1
    assert "stored summary does not match offline re-grade" in capsys.readouterr().err

    # 3. Mutate top-level pass_rate.
    tampered_rate = json.loads(json.dumps(report))
    tampered_rate["pass_rate"] = 0.0
    p3 = tmp_path / "tampered_rate.json"
    p3.write_text(json.dumps(tampered_rate), encoding="utf-8")
    assert fs_behave.main(["--rescore", str(p3)]) == 1
    assert "pass_rate" in capsys.readouterr().err

    # 4. Legacy report missing sample_traces is rejected.
    legacy = json.loads(json.dumps(report))
    del legacy["results"][0]["sample_traces"]
    p4 = tmp_path / "legacy.json"
    p4.write_text(json.dumps(legacy), encoding="utf-8")
    assert fs_behave.main(["--rescore", str(p4)]) == 1
    assert "missing list 'sample_traces'" in capsys.readouterr().err


def test_fs_behave_cli_rejects_missing_cmd_and_rescore_with_subcommand(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        fs_behave.parse_args([])
    with pytest.raises(SystemExit):
        fs_behave.parse_args(["--rescore", str(tmp_path / "x.json"), "list"])
