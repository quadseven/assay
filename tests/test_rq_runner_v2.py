"""Focused unit tests for rq_runner.py v2 corpus wiring, digest checks, and --rows inference."""

from __future__ import annotations

import asyncio
import json
import sys

import pytest
import rq_corpus
import rq_runner


def _row(
    model: str,
    size: str,
    *,
    case: str = "off_by_one-10k-0",
    kind: str = "off_by_one",
    caught: bool = True,
    fp: int = 0,
    corpus_version: str | None = None,
) -> dict:
    """Build one synthetic stored runner row for --rows and policy tests."""
    item = {
        "model": model,
        "case": case,
        "kind": kind,
        "size": size,
        "rep": 0,
        "status": "ok",
        "caught": caught,
        "fp": fp,
        "findings": 1 if (caught or fp) else 0,
        "seconds": 2.0,
        "in_tok": 1000,
        "out_tok": 50,
        "cost": 0.002,
        "detail": None,
    }
    if corpus_version is not None:
        item["corpus_version"] = corpus_version
    return item


def _model_pair_rows(*, corpus_version: str | None, case_prefix: str) -> list[dict]:
    """Build rows where `noisy` has 100% clean FP (allowed in v1, rejected in v2) and `clean` passes both."""
    rows: list[dict] = []
    for size in ("10k", "40k"):
        rows.append(
            _row(
                "deepseek-v4.1-flash (think off)",
                size,
                case=f"{case_prefix}off_by_one-{size}",
                kind="off_by_one",
                caught=True,
                fp=0,
                corpus_version=corpus_version,
            )
        )
        rows.append(
            _row(
                "deepseek-v4.1-flash (think off)",
                size,
                case=f"{case_prefix}clean-{size}-00",
                kind="clean",
                caught=False,
                fp=1,
                corpus_version=corpus_version,
            )
        )
        rows.append(
            _row(
                "glm-5.2",
                size,
                case=f"{case_prefix}off_by_one-{size}",
                kind="off_by_one",
                caught=True,
                fp=0,
                corpus_version=corpus_version,
            )
        )
        rows.append(
            _row(
                "glm-5.2",
                size,
                case=f"{case_prefix}clean-{size}-00",
                kind="clean",
                caught=False,
                fp=0,
                corpus_version=corpus_version,
            )
        )
    return rows


def test_load_corpus_v1_preserves_digest_and_v2_selects_v2_cases():
    """Verify load_corpus selects v1 (unchanged digest) vs v2 (34 cases) and rejects unknown versions."""
    v1_cases = rq_runner.load_corpus("v1", ("10k", "40k"))
    assert len(v1_cases) == 20
    assert rq_corpus.corpus_digest(v1_cases).startswith("e392da75e320ec1b")

    v2_cases = rq_runner.load_corpus("v2", ("10k", "40k"))
    assert len(v2_cases) == 34
    assert all(c.case_id.startswith("v2-") for c in v2_cases)

    v2_10k = rq_runner.load_corpus("v2", ("10k",))
    assert len(v2_10k) == 17
    assert all(c.size == "10k" for c in v2_10k)

    with pytest.raises(ValueError, match="unknown corpus version"):
        rq_runner.load_corpus("v3", ("10k",))


def test_load_corpus_v2_fails_closed_on_corpus_drift(monkeypatch):
    """Verify v2 corpus loading invokes verify_v2_digest and propagates CorpusDrift even when filtered."""

    def _boom(_cases):
        raise rq_corpus.CorpusDrift("tampered v2 corpus")

    monkeypatch.setattr(rq_corpus, "verify_v2_digest", _boom)
    with pytest.raises(rq_corpus.CorpusDrift, match="tampered"):
        rq_runner.load_corpus("v2", ("10k",))


def test_run_v2_grades_strictly_and_records_corpus_version(monkeypatch):
    """Verify run(..., corpus_version='v2') uses strict v2 grading and stamps corpus_version on rows."""
    case = [c for c in rq_corpus.build_corpus_v2(sizes=("10k",)) if c.has_bug][0]
    dummy_line1 = json.dumps(
        {"findings": [{"path": case.path, "line": 1, "severity": "high", "message": "bug"}]}
    )
    accurate = json.dumps(
        {
            "findings": [
                {
                    "path": case.path,
                    "line": case.line,
                    "severity": "high",
                    "message": f"defect: {case.keywords[0]}",
                }
            ]
        }
    )

    async def fake_call(_client, _key, model, _extra, _diff, _system=rq_runner.SYSTEM):
        text = dummy_line1 if model == "hy3" else accurate
        return {"text": text, "seconds": 1.0, "in_tok": 100, "out_tok": 20}

    monkeypatch.setattr(rq_runner, "call", fake_call)
    rows = asyncio.run(
        rq_runner.run(
            ["hy3", "glm-5.2"],
            reps=1,
            concurrency=2,
            key="test-key",
            cases=[case],
            corpus_version="v2",
        )
    )
    by_model = {r["model"]: r for r in rows}
    assert by_model["hy3"]["corpus_version"] == "v2"
    assert by_model["hy3"]["caught"] is False
    assert by_model["glm-5.2"]["corpus_version"] == "v2"
    assert by_model["glm-5.2"]["caught"] is True


def test_infer_corpus_version_handles_v1_v2_hist_and_conflicts():
    """Verify corpus version inference across v1, v2 metadata/IDs, historical rows, and conflicts."""
    assert rq_runner.infer_corpus_version([]) == "v1"
    assert rq_runner.infer_corpus_version([_row("m", "10k", case="off_by_one-10k-0")]) == "v1"
    assert rq_runner.infer_corpus_version([_row("m", "10k", case="v2-off_by_one-10k")]) == "v2"
    assert (
        rq_runner.infer_corpus_version(
            [
                _row("m", "10k", case="v2-off_by_one-10k", corpus_version="v2"),
                _row("m", "hist", case="hist-42", kind="historical"),
            ]
        )
        == "v2"
    )

    with pytest.raises(ValueError, match="mixed corpus versions"):
        rq_runner.infer_corpus_version(
            [
                _row("m", "10k", case="off_by_one-10k-0"),
                _row("m", "10k", case="v2-off_by_one-10k"),
            ]
        )

    with pytest.raises(ValueError, match="conflicting row metadata"):
        rq_runner.infer_corpus_version([_row("m", "10k", case="v2-off_by_one-10k", corpus_version="v1")])

    with pytest.raises(ValueError, match="unknown corpus_version"):
        rq_runner.infer_corpus_version([_row("m", "10k", corpus_version="v9")])


def test_rows_cli_infers_version_from_jsonl_and_honors_explicit_override(tmp_path, monkeypatch, capsys):
    """Verify --rows reads JSONL, infers v1 vs v2 policy, allows explicit override, and rejects mixed files."""
    v2_jsonl = tmp_path / "v2_rows.jsonl"
    v2_rows = _model_pair_rows(corpus_version=None, case_prefix="v2-")
    v2_jsonl.write_text("\n".join(json.dumps(r) for r in v2_rows) + "\n", encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["rq_runner.py", "--rows", str(v2_jsonl)])
    rq_runner.main()
    out_v2 = capsys.readouterr().out
    assert "primary: glm-5.2" in out_v2
    assert "rejected: deepseek-v4.1-flash (think off) (FP on clean" in out_v2

    monkeypatch.setattr(sys, "argv", ["rq_runner.py", "--rows", str(v2_jsonl), "--corpus-version", "v1"])
    rq_runner.main()
    out_forced_v1 = capsys.readouterr().out
    assert "primary: deepseek-v4.1-flash (think off)" in out_forced_v1

    mixed = tmp_path / "mixed.json"
    mixed.write_text(
        json.dumps([_row("m", "10k", case="off_by_one-10k-0"), _row("m", "10k", case="v2-off_by_one-10k")]),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["rq_runner.py", "--rows", str(mixed)])
    with pytest.raises(SystemExit, match="mixed corpus versions"):
        rq_runner.main()


def test_max_plan_share_scales_for_v2_corpus_and_refuses_before_calls(monkeypatch):
    """Verify v2 plan-share exceeds v1 and --max-plan-share enforces the larger v2 budget."""
    model = "glm-5.2"
    v1_cases = rq_runner.load_corpus("v1", ("10k", "40k"))
    v2_cases = rq_runner.load_corpus("v2", ("10k", "40k"))
    d1, s1 = rq_runner.estimate_plan_share([model], reps=2, cases=v1_cases)
    d2, s2 = rq_runner.estimate_plan_share([model], reps=2, cases=v2_cases)
    assert d2 > d1 * 1.5
    assert s2 > s1 * 1.5

    midpoint = (s1 + s2) / 2.0
    rq_runner._check_plan([model], reps=2, cases=v1_cases, max_share=midpoint)
    with pytest.raises(SystemExit, match="--max-plan-share"):
        rq_runner._check_plan([model], reps=2, cases=v2_cases, max_share=midpoint)
    rq_runner._check_plan([model], reps=2, cases=v2_cases, max_share=s2 + 0.01)

    called = False

    async def fail_if_called(*_args, **_kwargs):
        nonlocal called
        called = True
        return {}

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-placeholder")
    monkeypatch.setattr(rq_runner, "call", fail_if_called)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rq_runner.py",
            "--corpus-version",
            "v2",
            "--models",
            model,
            "--reps",
            "2",
            "--max-plan-share",
            f"{midpoint:.6f}",
        ],
    )
    with pytest.raises(SystemExit, match="--max-plan-share"):
        rq_runner.main()
    assert not called


def test_main_v2_end_to_end_wires_v2_corpus_grade_and_recommend(tmp_path, monkeypatch, capsys):
    """Verify main() with --corpus-version v2 runs v2 corpus, stamps rows, and applies v2 recommendation."""
    out_dir = tmp_path / "run_v2"
    v2_10k_bug = [c for c in rq_corpus.build_corpus_v2(sizes=("10k",)) if c.has_bug][0]
    v2_10k_clean = [c for c in rq_corpus.build_corpus_v2(sizes=("10k",)) if not c.has_bug][0]
    v2_40k_bug = [c for c in rq_corpus.build_corpus_v2(sizes=("40k",)) if c.has_bug][0]
    v2_40k_clean = [c for c in rq_corpus.build_corpus_v2(sizes=("40k",)) if not c.has_bug][0]
    mini_v2 = [v2_10k_bug, v2_10k_clean, v2_40k_bug, v2_40k_clean]

    monkeypatch.setattr(rq_runner, "load_corpus", lambda ver, sizes: mini_v2 if ver == "v2" else [])

    async def fake_call(_client, _key, model, _extra, diff, _system=rq_runner.SYSTEM):
        for case in (v2_10k_bug, v2_40k_bug):
            if f"+++ b/{case.path}\n" in diff:
                payload = {
                    "findings": [
                        {
                            "path": case.path,
                            "line": case.line,
                            "severity": "high",
                            "message": f"found {case.keywords[0]}",
                        }
                    ]
                }
                return {"text": json.dumps(payload), "seconds": 1.0, "in_tok": 100, "out_tok": 20}
        noisy_fp = {
            "findings": [
                {"path": "services/billing/ledger.py", "line": 1, "severity": "high", "message": "fp"}
            ]
        }
        payload = noisy_fp if model == "deepseek-v4.1-flash" else {"findings": []}
        return {"text": json.dumps(payload), "seconds": 1.0, "in_tok": 100, "out_tok": 20}

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-placeholder")
    monkeypatch.setattr(rq_runner, "call", fake_call)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rq_runner.py",
            "--corpus-version",
            "v2",
            "--models",
            "deepseek-v4.1-flash (think off),glm-5.2",
            "--reps",
            "1",
            "--out",
            str(out_dir),
        ],
    )
    rq_runner.main()
    stdout = capsys.readouterr().out
    assert "primary: glm-5.2" in stdout
    assert "rejected: deepseek-v4.1-flash (think off) (FP on clean" in stdout

    saved = json.loads((out_dir / "rows.json").read_text(encoding="utf-8"))
    assert len(saved) == 8
    assert all(r["corpus_version"] == "v2" for r in saved)
