"""Offline unit tests for corpus freeze runner wiring, --allow-unfrozen, and prr_runner.rescore()."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import corpus_freeze
import fs_behave
import lanes_score
import lr_runner
import prr_replay
import prr_runner
import pytest
import runner as ac_runner

ROOT = Path(__file__).resolve().parents[1]


def _load_suite_module(suite_name: str, filename: str, alias: str) -> ModuleType:
    """Load a duplicate-named suite script (e.g. probe.py) cleanly with sys.modules registered."""
    existing = sys.modules.get(alias)
    if existing is not None:
        return existing
    suite_dir = str(ROOT / "suites" / suite_name)
    if suite_dir not in sys.path:
        sys.path.insert(0, suite_dir)
    path = ROOT / "suites" / suite_name / filename
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def _make_mini_repo(tmp_path: Path, corpus_name: str, *, sidecar_state: str) -> tuple[Path, Path]:
    """Copy one corpus entry from tools/corpus_manifest.json into tmp_path with a controlled sidecar."""
    entries = corpus_freeze.load_manifest()
    entry = entries[corpus_name]
    for rel in entry.inputs:
        src = ROOT / rel
        dst = tmp_path / rel
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    sidecar = tmp_path / entry.sidecar
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    if sidecar_state == "empty":
        sidecar.write_text("", encoding="utf-8")
    elif sidecar_state == "mismatch":
        sidecar.write_text("0" * entry.hex_length + "\n", encoding="utf-8")
    elif sidecar_state == "valid":
        shutil.copy2(ROOT / entry.sidecar, sidecar)
    elif sidecar_state != "missing":
        raise ValueError(f"unsupported sidecar_state: {sidecar_state!r}")

    raw_manifest = json.loads((ROOT / "tools" / "corpus_manifest.json").read_text(encoding="utf-8"))
    filtered = [item for item in raw_manifest["corpora"] if item["name"] == corpus_name]
    manifest_path = tmp_path / "tools" / "corpus_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"version": 1, "corpora": filtered}, indent=2), encoding="utf-8")
    return tmp_path, manifest_path


def _patch_verifier(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    attr: str,
    corpus_name: str,
    repo_root: Path,
    manifest_path: Path,
) -> None:
    """Bind a runner's corpus verification helper to a temporary mini-repo and manifest."""

    def _bound(*, allow_unfrozen: bool = False, **_kwargs):
        return corpus_freeze.verify_corpus(
            corpus_name,
            manifest_path=manifest_path,
            repo_root=repo_root,
            allow_unfrozen=allow_unfrozen,
        )

    monkeypatch.setattr(module, attr, _bound)


# ---------------------------------------------------------------- loom_lanes


@pytest.mark.parametrize("state", ["missing", "empty", "mismatch"])
def test_lanes_score_cli_fails_closed_and_honors_allow_unfrozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], state: str
):
    repo_root, manifest_path = _make_mini_repo(tmp_path, "loom_lanes", sidecar_state=state)
    _patch_verifier(monkeypatch, lanes_score, "verify_corpus", "loom_lanes", repo_root, manifest_path)

    out_path = tmp_path / "out.json"
    rc_fail = lanes_score.main(["--out", str(out_path)])
    assert rc_fail == 2
    assert not out_path.exists()
    err = capsys.readouterr().err
    assert "--allow-unfrozen" in err

    rc_ok = lanes_score.main(["--allow-unfrozen", "--out", str(out_path)])
    assert rc_ok == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["frozen"] is False
    assert payload["corpus_freeze"]["frozen"] is False
    assert payload["corpus_freeze"]["status"] == "unfrozen"


def test_lanes_score_runs_standalone_from_suite_dir():
    proc = subprocess.run(
        [sys.executable, "-E", "-S", "lanes_score.py", "--help"],
        cwd=ROOT / "suites" / "loom_lanes",
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--allow-unfrozen" in proc.stdout


# ---------------------------------------------------------------- persona_chat


@pytest.mark.parametrize("state", ["missing", "empty", "mismatch"])
def test_persona_chat_probe_fails_closed_and_honors_allow_unfrozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], state: str
):
    pc_probe = _load_suite_module("persona_chat", "probe.py", "_test_persona_chat_probe")
    repo_root, manifest_path = _make_mini_repo(tmp_path, "persona_chat", sidecar_state=state)
    _patch_verifier(monkeypatch, pc_probe, "_verify_corpus", "persona_chat", repo_root, manifest_path)

    called = False

    def _fake_ask(*_args, **_kwargs):
        nonlocal called
        called = True
        return (
            "Evening, traveler.",
            0.1,
            {
                "finish_reason": "stop",
                "completion_tokens": 4,
                "reasoning_chars": 0,
                "thinking_overrun": False,
            },
        )

    monkeypatch.setattr(pc_probe, "ask", _fake_ask)
    base_argv = ["--url", "http://127.0.0.1:8000", "--model", "test-model", "--prompts", "greeting"]

    assert pc_probe.main(base_argv) == 2
    assert called is False
    assert "--allow-unfrozen" in capsys.readouterr().err

    out_path = tmp_path / "pc_evidence.json"
    assert pc_probe.main([*base_argv, "--allow-unfrozen", "--out", str(out_path)]) == 0
    assert called is True
    stdout_report = json.loads(capsys.readouterr().out)
    assert stdout_report["frozen"] is False
    assert stdout_report["provenance"]["frozen"] is False
    assert stdout_report["provenance"]["corpus_freeze"]["status"] == "unfrozen"

    evidence = json.loads(out_path.read_text(encoding="utf-8"))
    assert evidence["frozen"] is False
    assert evidence["provenance"]["frozen"] is False


# ---------------------------------------------------------------- spark_serving


@pytest.mark.parametrize("state", ["missing", "empty", "mismatch"])
def test_spark_serving_probe_fails_closed_and_honors_allow_unfrozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], state: str
):
    ss_probe = _load_suite_module("spark_serving", "probe.py", "_test_spark_serving_probe")
    repo_root, manifest_path = _make_mini_repo(tmp_path, "spark_serving", sidecar_state=state)
    _patch_verifier(monkeypatch, ss_probe, "_verify_corpus", "spark_serving", repo_root, manifest_path)

    def _fake_post(_url, body, **_kwargs):
        return {
            "choices": [{"message": {"content": '{"findings": [{"severity": "high", "message": "sqli"}]}'}}],
            "usage": {"completion_tokens": 20},
        }

    monkeypatch.setattr(ss_probe, "_post", _fake_post)
    base_argv = [
        "--url",
        "http://127.0.0.1:8000",
        "--model",
        "test-model",
        "--contracts",
        "json_object",
        "--trials",
        "1",
    ]

    assert ss_probe.main(base_argv) == 2
    assert "--allow-unfrozen" in capsys.readouterr().err

    out_path = tmp_path / "ss_evidence.json"
    assert ss_probe.main([*base_argv, "--allow-unfrozen", "--out", str(out_path)]) == 0
    stdout_summary = json.loads(capsys.readouterr().out)
    assert stdout_summary["frozen"] is False
    assert stdout_summary["provenance"]["frozen"] is False
    assert stdout_summary["provenance"]["corpus_freeze"]["status"] == "unfrozen"

    evidence = json.loads(out_path.read_text(encoding="utf-8"))
    assert evidence["frozen"] is False
    assert evidence["provenance"]["frozen"] is False


# ---------------------------------------------------------------- pr_review


@pytest.mark.parametrize("state", ["missing", "empty", "mismatch"])
def test_prr_runner_findings_and_historical_fail_closed_and_honor_allow_unfrozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], state: str
):
    repo_root, manifest_path = _make_mini_repo(tmp_path, "pr_review", sidecar_state=state)
    _patch_verifier(
        monkeypatch, prr_runner, "_verify_pr_review_corpus", "pr_review", repo_root, manifest_path
    )

    findings_path = tmp_path / "findings.json"
    findings_path.write_text(json.dumps({"cases": {}}), encoding="utf-8")
    out_path = tmp_path / "scored.json"

    # --historical fails closed before hitting GitHub.
    rc_hist = prr_runner.main(["--historical", "--grug-sha", "abc1234", "--out", str(out_path)])
    assert rc_hist == 2
    assert "--allow-unfrozen" in capsys.readouterr().err

    # --findings fails closed before scoring.
    rc_find = prr_runner.main(
        ["--findings", str(findings_path), "--grug-sha", "abc1234", "--out", str(out_path), "--allow-partial"]
    )
    assert rc_find == 2
    assert "--allow-unfrozen" in capsys.readouterr().err

    # --findings with --allow-unfrozen succeeds and records frozen=false.
    rc_ok = prr_runner.main(
        [
            "--findings",
            str(findings_path),
            "--grug-sha",
            "abc1234",
            "--out",
            str(out_path),
            "--allow-partial",
            "--allow-unfrozen",
        ]
    )
    assert rc_ok == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["frozen"] is False
    assert written["provenance"]["frozen"] is False
    assert written["provenance"]["corpus_freeze"]["status"] == "unfrozen"


def test_prr_runner_rescore_verifies_recorded_fingerprint_and_active_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    baseline = prr_runner.RESULTS / "2026-11-16-94ca4c9.json"
    assert prr_runner.rescore(baseline) == 0
    capsys.readouterr()

    # Stale recorded corpus_sha256 fails closed.
    stale_doc = json.loads(baseline.read_text(encoding="utf-8"))
    stale_doc["corpus_sha256"] = "0" * 64
    stale_path = tmp_path / "stale.json"
    stale_path.write_text(json.dumps(stale_doc), encoding="utf-8")
    assert prr_runner.rescore(stale_path) == 1
    err = capsys.readouterr().err
    assert "corpus_sha256" in err
    assert "--allow-unfrozen" in err

    # Missing recorded corpus_sha256 fails closed.
    missing_fp = json.loads(baseline.read_text(encoding="utf-8"))
    missing_fp.pop("corpus_sha256", None)
    missing_path = tmp_path / "missing_fp.json"
    missing_path.write_text(json.dumps(missing_fp), encoding="utf-8")
    assert prr_runner.rescore(missing_path) == 1
    capsys.readouterr()

    # Explicit allow_unfrozen overrides stale recorded fingerprint.
    assert prr_runner.rescore(stale_path, allow_unfrozen=True) == 0
    capsys.readouterr()

    # Active sidecar missing/drifted fails closed with exit 2.
    repo_root, manifest_path = _make_mini_repo(tmp_path, "pr_review", sidecar_state="mismatch")
    _patch_verifier(
        monkeypatch, prr_runner, "_verify_pr_review_corpus", "pr_review", repo_root, manifest_path
    )
    assert prr_runner.rescore(baseline) == 2
    assert "--allow-unfrozen" in capsys.readouterr().err


@pytest.mark.parametrize("state", ["missing", "empty", "mismatch"])
def test_prr_replay_fails_closed_and_honors_allow_unfrozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], state: str
):
    repo_root, manifest_path = _make_mini_repo(tmp_path, "pr_review", sidecar_state=state)
    _patch_verifier(
        monkeypatch, prr_replay, "_verify_pr_review_corpus", "pr_review", repo_root, manifest_path
    )

    fake_grug = tmp_path / "grug"
    (fake_grug / "services" / "_shared" / "personas" / "code_reviewer").mkdir(parents=True)
    monkeypatch.setenv("LR_GATEWAY_URL", "http://127.0.0.1:8080")
    out_path = tmp_path / "replay.json"

    base_argv = ["--grug", str(fake_grug), "--live", "--out", str(out_path), "--only", "nonexistent-case"]
    assert prr_replay.main(base_argv) == 2
    assert "--allow-unfrozen" in capsys.readouterr().err

    monkeypatch.setattr(prr_replay, "_pipeline_review", lambda _args: SimpleNamespace(meta={"models": {}}))
    monkeypatch.setattr(prr_replay, "grug_sha", lambda _grug: "deadbeef")
    assert prr_replay.main([*base_argv, "--allow-unfrozen"]) == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["frozen"] is False
    assert written["provenance"]["frozen"] is False
    assert written["provenance"]["corpus_freeze"]["status"] == "unfrozen"


# ---------------------------------------------------------------- parity checks


def test_parity_runners_record_frozen_false_when_allow_unfrozen_is_set(tmp_path: Path):
    # fs_behave
    report = fs_behave.summarize([], "codex/test", {}, "abc", frozen=False)
    assert report["frozen"] is False

    # lr_runner
    fixtures_dir = tmp_path / "lane_review" / "fixtures"
    fixtures_dir.mkdir(parents=True)
    corpus_file = fixtures_dir / "corpus.jsonl"
    corpus_file.write_text(
        json.dumps(
            {
                "id": "d1",
                "label": "GOOD",
                "classes": [],
                "elder_live": {"conclusion": "success", "title": "Elder clear - no markings"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "lane_review" / "corpus.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    lr_out = tmp_path / "lr_out.json"
    assert (
        lr_runner.main(["--live", "--corpus", str(corpus_file), "--out", str(lr_out), "--allow-unfrozen"])
        == 0
    )
    lr_doc = json.loads(lr_out.read_text(encoding="utf-8"))
    assert lr_doc["provenance"]["frozen"] is False

    # agentic_coding/runner
    import provenance

    args = SimpleNamespace(
        label="test-model",
        endpoint="127.0.0.1:8000",
        agent="echo",
        task=None,
        timeout=60,
        allow_unfrozen=True,
    )
    ac_prov = ac_runner._build_sweep_provenance(
        args,
        endpoint_model="test-model",
        fingerprint="0" * 16,
        tasks=[{"name": "t1"}],
        workers=1,
        decoding=provenance.make_decoding_config(),
        proxy=None,
    )
    assert ac_prov["frozen"] is False
    assert ac_prov["runner_params"]["allow_unfrozen"] is True
