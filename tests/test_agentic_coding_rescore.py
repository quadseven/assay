"""Offline unit tests for agentic_coding raw grading evidence persistence and --rescore."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
_SUITE_DIR = str(Path(__file__).resolve().parent.parent / "suites" / "agentic_coding")
for _p in (_TESTS_DIR, _SUITE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ac_grading  # noqa: E402
import ac_proxy  # noqa: E402
import ac_sandbox  # noqa: E402
import grade as ac_grade  # noqa: E402
import runner  # noqa: E402
from _agentic_coding_helpers import _task  # noqa: E402


def _block_all_live_io(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*args, **kwargs):
        raise AssertionError("network/model/sandbox/subprocess IO must not run during --rescore")

    monkeypatch.setattr(runner, "ModelProxy", _forbidden)
    monkeypatch.setattr(ac_proxy, "ModelProxy", _forbidden)
    monkeypatch.setattr(runner, "run_agent", _forbidden)
    monkeypatch.setattr(ac_sandbox, "run_agent", _forbidden)
    monkeypatch.setattr(runner, "run_pytest", _forbidden)
    monkeypatch.setattr(ac_grading, "run_pytest", _forbidden)
    monkeypatch.setattr(runner, "contain", _forbidden)
    monkeypatch.setattr(ac_sandbox, "contain", _forbidden)
    monkeypatch.setattr(runner, "attempt", _forbidden)
    monkeypatch.setattr(ac_grading, "attempt", _forbidden)
    monkeypatch.setattr(subprocess, "Popen", _forbidden)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    monkeypatch.setattr(socket, "create_connection", _forbidden)


def _run_local_sweep(tmp_path: Path) -> Path:
    """Run a two-task local sweep (one qualifying fix, one out-of-scope edit) and return the result path.

    The containment seams are patched for the duration of the call and restored
    afterwards, so the sweep's grading pytest runs execute uncontained but the
    patches never outlive the call.
    """
    fix_script = "printf 'def f():\\n    return 2\\n' > mod.py\n"
    oob_script = "printf 'def f():\\n    return 2\\n' > mod.py\nprintf 'extra\\n' > stray.txt\n"
    hidden = "from mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n"

    task_ok = _task(tmp_path / "task_ok", agent_script=fix_script, hidden_test=hidden)
    task_ok["name"] = "task_ok"
    task_oob = _task(tmp_path / "task_oob", agent_script=oob_script, hidden_test=hidden)
    task_oob["name"] = "task_oob"

    out_path = tmp_path / "sweep_result.json"
    proxy = runner.ModelProxy("192.0.2.1", 11434, model="example-model")
    args = SimpleNamespace(
        agent="bash agent.sh",
        label="example-model",
        endpoint_model="example-model",
        task=None,
        timeout=60,
        workers=1,
        resume=False,
        out=str(out_path),
    )

    saved = (runner.contain, runner.agent_preflight, runner.corpus_fingerprint)
    runner.contain = lambda box, argv, **kw: argv
    runner.agent_preflight = lambda *a, **kw: None
    runner.corpus_fingerprint = lambda: "deadbeef01234567"
    try:
        rc = runner.sweep(
            args,
            [task_ok, task_oob],
            env={},
            proxy=proxy,
            fingerprint="deadbeef01234567",
        )
    finally:
        runner.contain, runner.agent_preflight, runner.corpus_fingerprint = saved
    assert rc == 0
    assert out_path.is_file()
    return out_path


@pytest.fixture(scope="module")
def _swept_result_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One real sweep per module: every rescore case reads its payload from
    this path, and each case that needs to alter it writes its own copy first,
    so the twelve callers share one sweep instead of running twelve."""
    return _run_local_sweep(tmp_path_factory.mktemp("rescore_sweep"))


def test_attempt_and_sweep_persist_complete_raw_grading_evidence(
    _swept_result_path: Path,
) -> None:
    out_path = _swept_result_path
    data = json.loads(out_path.read_text(encoding="utf-8"))

    assert data["model"] == "example-model"
    assert data["summary"] == {
        "total": 2,
        "qualify": 1,
        "solved": 2,
        "out_of_scope": 1,
        "regressed": 0,
        "void": 0,
        "upstream_void": 0,
    }
    assert len(data["results"]) == 2

    ok_row, oob_row = data["results"]
    assert ok_row["task"] == "task_ok"
    assert ok_row["qualifies"] is True
    assert ok_row["allowed"] == ["mod.py"]
    assert ok_row["before"]["mod.py"] == "def f():\n    return 1\n"
    assert ok_row["after"]["mod.py"] == "def f():\n    return 2\n"
    assert "test_mod.py" in ok_row["before"]
    assert "test_mod.py" in ok_row["after"]

    assert oob_row["task"] == "task_oob"
    assert oob_row["qualifies"] is False
    assert oob_row["in_scope"] is False
    assert "stray.txt" not in oob_row["before"]
    assert oob_row["after"]["stray.txt"] == "extra\n"

    for row in (ok_row, oob_row):
        raw = row["pytest_raw"]
        assert set(raw.keys()) == {"existing", "baseline", "hidden"}
        for key in ("existing", "baseline", "hidden"):
            entry = raw[key]
            assert isinstance(entry["stdout"], str)
            assert "1 passed" in entry["stdout"]
            assert entry["exit_code"] == 0
            assert isinstance(entry["verdict"], dict)
            assert entry["verdict"]["passed"] == 1
            assert entry["verdict"]["exit_code"] == 0


def test_rescore_round_trip_offline_with_zero_network_model_or_sandbox_calls(
    monkeypatch: pytest.MonkeyPatch,
    _swept_result_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_path = _swept_result_path
    capsys.readouterr()

    _block_all_live_io(monkeypatch)
    rc = runner.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    assert "example-model: 1/2 qualify" in captured.out
    assert "1 out of scope" in captured.out


def test_rescore_supports_stdout_and_exit_code_only_raw_pytest_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Stored evidence with raw pytest stdout and exit_code (no structured verdict)
    re-grades cleanly via grade.read_pytest_run(stdout, exit_code)."""
    before = {"mod.py": "def f():\n    return 1\n", "test_mod.py": "def test_ok(): assert True\n"}
    after = {"mod.py": "def f():\n    return 2\n", "test_mod.py": "def test_ok(): assert True\n"}
    hidden_stdout = "..\n2 passed in 0.02s\n"
    existing_stdout = ".\n1 passed in 0.01s\n"

    hidden_run = ac_grade.read_pytest_run(hidden_stdout, 0)
    existing_run = ac_grade.read_pytest_run(existing_stdout, 0)
    baseline_run = ac_grade.read_pytest_run(existing_stdout, 0)
    outcome = ac_grade.grade(
        task="stdout_only_task",
        model="example-model",
        before=before,
        after=after,
        allowed={"mod.py"},
        hidden=hidden_run,
        existing=existing_run,
        baseline=baseline_run,
    )
    payload = {
        "model": "example-model",
        "corpus": "deadbeef01234567",
        "task_filter": None,
        "tasks_run": ["stdout_only_task"],
        "summary": {
            "total": 1,
            "qualify": 1,
            "solved": 1,
            "out_of_scope": 0,
            "regressed": 0,
            "void": 0,
            "upstream_void": 0,
        },
        "results": [
            {
                "task": outcome.task,
                "model": outcome.model,
                "solved": outcome.solved,
                "regressed": outcome.regressed,
                "in_scope": outcome.in_scope,
                "contained": outcome.contained,
                "detail": outcome.detail,
                "measured": outcome.measured,
                "qualifies": outcome.qualifies,
                "allowed": ["mod.py"],
                "before": before,
                "after": after,
                "existing": {"passed": 1, "failed": 0, "parsed": True, "skipped": 0},
                "baseline": {"passed": 1, "failed": 0, "parsed": True, "skipped": 0},
                "hidden": {"passed": 2, "failed": 0, "parsed": True, "skipped": 0},
                "pytest_raw": {
                    "existing": {"stdout": existing_stdout, "exit_code": 0},
                    "baseline": {"stdout": existing_stdout, "exit_code": 0},
                    "hidden": {"stdout": hidden_stdout, "exit_code": 0},
                },
                "proxy_refused": [],
                "upstream_errors": [],
                "tampered": [],
                "handlers_lingering": [],
            }
        ],
    }
    out_path = tmp_path / "stdout_only.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _block_all_live_io(monkeypatch)
    rc = runner.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    assert "example-model: 1/1 qualify" in captured.out


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["summary"].update({"qualify": 2}),
        lambda d: d["summary"].update({"out_of_scope": 0}),
        lambda d: d["results"][0].update({"qualifies": False}),
        lambda d: d["results"][0].update({"solved": False}),
        lambda d: d["results"][1].update({"in_scope": True}),
        lambda d: d["results"][0].update({"detail": "tampered detail"}),
        lambda d: d["results"][0]["hidden"].update({"passed": 99}),
        lambda d: d["results"][0].update({"contained": False}),
        lambda d: d["results"][0].update({"measured": False}),
    ],
)
def test_rescore_exits_nonzero_with_diff_on_mutated_summary_or_verdict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mutator,
    _swept_result_path: Path,
) -> None:
    data = json.loads(_swept_result_path.read_text(encoding="utf-8"))
    mutator(data)
    out_path = tmp_path / "mutated_result.json"
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    _block_all_live_io(monkeypatch)
    rc = runner.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "does not match offline re-grade" in captured.err
    assert "--- stored" in captured.err
    assert "+++ recomputed" in captured.err


def test_rescore_exits_nonzero_when_grader_verdict_changes(
    monkeypatch: pytest.MonkeyPatch,
    _swept_result_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_path = _swept_result_path
    capsys.readouterr()

    _block_all_live_io(monkeypatch)
    monkeypatch.setattr(
        ac_grade,
        "grade",
        lambda **kw: ac_grade.Outcome(
            task=kw["task"],
            model=kw["model"],
            solved=False,
            regressed=False,
            in_scope=True,
            contained=True,
            detail="stricter grader rejected attempt",
            measured=True,
        ),
    )
    rc = runner.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "does not match offline re-grade" in captured.err
    assert "stricter grader rejected attempt" in captured.err


def test_rescore_cli_validation_and_malformed_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Live mode missing required args exits 2.
    assert runner.main([]) == 2
    assert "required" in capsys.readouterr().err

    # --rescore combined with live-run flags exits 2.
    for extra in (
        ["--agent", "true"],
        ["--label", "m"],
        ["--endpoint", "192.0.2.1:11434"],
        ["--endpoint-model", "wire-m"],
        ["--env", "H={endpoint_host}"],
        ["--task", "median_even"],
        ["--out", str(tmp_path / "out.json")],
        ["--resume"],
        ["--workers", "1"],
        ["--timeout", "60"],
    ):
        rc = runner.main(["--rescore", str(tmp_path / "r.json"), *extra])
        assert rc == 2
        assert "--rescore cannot be combined" in capsys.readouterr().err

    # Missing file exits 2.
    assert runner.main(["--rescore", str(tmp_path / "missing.json")]) == 2
    assert "failed to rescore" in capsys.readouterr().err

    # Invalid JSON exits 2.
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert runner.main(["--rescore", str(bad_json)]) == 2
    assert "failed to rescore" in capsys.readouterr().err

    # Missing results list exits 2.
    no_results = tmp_path / "no_results.json"
    no_results.write_text(json.dumps({"model": "example-model"}), encoding="utf-8")
    assert runner.main(["--rescore", str(no_results)]) == 2
    assert "results" in capsys.readouterr().err

    # Missing raw evidence fields (before/after/pytest_raw) exits 2.
    missing_evidence = tmp_path / "missing_evidence.json"
    missing_evidence.write_text(
        json.dumps({"model": "example-model", "results": [{"task": "t1", "model": "example-model"}]}),
        encoding="utf-8",
    )
    assert runner.main(["--rescore", str(missing_evidence)]) == 2
    assert "before" in capsys.readouterr().err


def test_rescore_conflicts_keep_cli_order_and_explicit_zeroes(capsys: pytest.CaptureFixture[str]) -> None:
    result = runner.main(["--rescore", "offline.json", "--timeout", "0", "--workers", "0", "--label", ""])
    assert result == 2
    assert capsys.readouterr().err == "--rescore cannot be combined with --label, --workers, --timeout\n"
