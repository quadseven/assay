"""Offline unit tests for lane_review raw evidence persistence (_write) and --rescore."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import lr_runner
import lr_score
import pytest


def _sample_fixture(
    fixture_id: str,
    *,
    label: str = "DAMAGING",
    classes: list[str] | None = None,
    title: str = "Fix ISSUE-5",
    elder_live: dict | None = None,
) -> dict:
    """Build a minimal lane_review fixture dict for offline persistence and rescore tests."""
    resolved_classes = (
        classes if classes is not None else (["intent-mismatch"] if label == "DAMAGING" else [])
    )
    return {
        "id": fixture_id,
        "label": label,
        "classes": resolved_classes,
        "title": title,
        "body": "Closes ISSUE-5",
        "diff": (
            "diff --git a/new.py b/new.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/new.py\n"
            "@@ -0,0 +1,1 @@\n"
            "+x = 1\n"
        ),
        "files": [{"path": "new.py", "status": "added", "additions": 1, "deletions": 0}],
        "linked": [
            {
                "number": 5,
                "health": label == "DAMAGING",
                "criteria": [{"state": "open", "text": "Keep ISSUE-5 working"}],
            }
        ],
        "elder_live": (
            elder_live if elder_live is not None else {"conclusion": "failure", "title": "Elder blocked"}
        ),
    }


def _make_synthetic_grug(root: Path) -> Path:
    """Create a minimal synthetic grug checkout under root for offline replay tests."""
    cr = root / "services" / "_shared" / "personas" / "code_reviewer"
    cr.mkdir(parents=True)
    (cr.parent / "__init__.py").write_text("", encoding="utf-8")
    (cr / "__init__.py").write_text("", encoding="utf-8")
    (cr / "diff_parser.py").write_text(
        "from typing import NamedTuple\n"
        "class FileChange(NamedTuple):\n"
        "    path: str\n"
        "    status: str\n"
        "    previous_path: str | None\n"
        "    patch: str | None\n"
        "    additions: int\n"
        "    deletions: int\n"
        "def parse_diff(diff):\n"
        "    return [diff]\n",
        encoding="utf-8",
    )
    (cr / "lane_work.py").write_text(
        "from types import SimpleNamespace\n"
        "def lane_work_findings(\n"
        "    *, diff_text, hunks, file_contents, base_line_counts, boxes,\n"
        "    pr_title, pr_body, changes, health_issues=(),\n"
        "):\n"
        "    if 'BOOM' in pr_title:\n"
        "        raise RuntimeError('synthetic failure')\n"
        "    if health_issues:\n"
        "        return [SimpleNamespace(rule_name='modern-rule', severity='high')]\n"
        "    return []\n",
        encoding="utf-8",
    )
    return root


@contextlib.contextmanager
def _isolated_grug_modules():
    """Restore sys.path and personas* modules after replaying a synthetic grug checkout."""
    saved_path = list(sys.path)
    saved_mods = {k: v for k, v in sys.modules.items() if k == "personas" or k.startswith("personas.")}
    for key in list(saved_mods):
        sys.modules.pop(key, None)
    try:
        yield
    finally:
        sys.path[:] = saved_path
        for key in [k for k in sys.modules if k == "personas" or k.startswith("personas.")]:
            sys.modules.pop(key, None)
        sys.modules.update(saved_mods)


def _block_all_replay_io(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if --rescore attempts corpus, checkout, pipeline, or subprocess IO."""

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("network/model/corpus/checkout IO must not run during --rescore")

    monkeypatch.setattr(lr_runner, "load_corpus", _forbidden)
    monkeypatch.setattr(lr_runner, "_replay_checkout", _forbidden)
    monkeypatch.setattr(lr_runner, "_replay_pipeline", _forbidden)
    monkeypatch.setattr(lr_runner.subprocess, "run", _forbidden)


def test_write_persists_classes_findings_error_and_creates_parent_dirs(tmp_path: Path) -> None:
    """Verify _write persists v.classes alongside id, label, findings, and error."""
    verdicts = [
        lr_score.Verdict("d-struct", "DAMAGING", ("intent-mismatch", "wrong-target"), (("r1", "high"),)),
        lr_score.Verdict("d-sem", "DAMAGING", ("semantic",), (("r2", "medium"),)),
        lr_score.Verdict("g-fp", "GOOD", (), (("fp-rule", "HIGH"),)),
        lr_score.Verdict("d-err", "DAMAGING", ("dead-on-arrival",), (), error="boom"),
    ]
    score = lr_score.score(verdicts)
    out_path = tmp_path / "nested" / "result.json"

    lr_runner._write(out_path, "synthetic-run", score, verdicts)
    saved = json.loads(out_path.read_text(encoding="utf-8"))

    assert saved["source"] == "synthetic-run"
    assert saved["score"] == score.as_dict()
    assert saved["verdicts"] == [
        {
            "id": "d-struct",
            "label": "DAMAGING",
            "classes": ["intent-mismatch", "wrong-target"],
            "findings": [["r1", "high"]],
            "error": "",
        },
        {
            "id": "d-sem",
            "label": "DAMAGING",
            "classes": ["semantic"],
            "findings": [["r2", "medium"]],
            "error": "",
        },
        {
            "id": "g-fp",
            "label": "GOOD",
            "classes": [],
            "findings": [["fp-rule", "HIGH"]],
            "error": "",
        },
        {
            "id": "d-err",
            "label": "DAMAGING",
            "classes": ["dead-on-arrival"],
            "findings": [],
            "error": "boom",
        },
    ]


def test_rescore_round_trip_offline_for_grug_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --grug --out persists classes and --rescore passes offline with zero IO."""
    checkout = _make_synthetic_grug(tmp_path / "grug")
    corpus_path = tmp_path / "corpus.jsonl"
    rows = [
        _sample_fixture("d1", label="DAMAGING", classes=["intent-mismatch", "unbacked-claim"]),
        _sample_fixture("d2", label="DAMAGING", classes=["semantic"]),
        _sample_fixture("d3", label="DAMAGING", classes=["dead-on-arrival"], title="BOOM"),
        _sample_fixture("g1", label="GOOD", classes=[]),
    ]
    corpus_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_path = tmp_path / "grug_out.json"

    monkeypatch.setattr(
        lr_runner.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(stdout="deadbeef\n", returncode=0),
    )

    with _isolated_grug_modules():
        rc = lr_runner.main(["--grug", str(checkout), "--corpus", str(corpus_path), "--out", str(out_path)])
    assert rc == 0
    original_out = capsys.readouterr().out

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in saved["verdicts"]}
    assert by_id["d1"]["classes"] == ["intent-mismatch", "unbacked-claim"]
    assert by_id["d2"]["classes"] == ["semantic"]
    assert by_id["d3"]["classes"] == ["dead-on-arrival"]
    assert by_id["g1"]["classes"] == []

    _block_all_replay_io(monkeypatch)
    rc_rescore = lr_runner.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc_rescore == 0
    assert captured.err == ""
    assert captured.out == original_out


def test_rescore_round_trip_offline_for_live_mode_and_show(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --live --out persists elder_live and --rescore re-runs live_verdict offline."""
    corpus_path = tmp_path / "live_corpus.jsonl"
    rows = [
        _sample_fixture(
            "d-blocked",
            label="DAMAGING",
            classes=["intent-mismatch"],
            elder_live={"conclusion": "failure", "title": "Elder blocked"},
        ),
        _sample_fixture(
            "d-degraded",
            label="DAMAGING",
            classes=["wrong-target"],
            elder_live={"conclusion": "neutral", "title": "Degraded review (timeout): not a verdict"},
        ),
        _sample_fixture(
            "g-clear",
            label="GOOD",
            classes=[],
            elder_live={"conclusion": "success", "title": "Elder clear - no markings"},
        ),
        _sample_fixture(
            "g-flagged",
            label="GOOD",
            classes=[],
            elder_live={"conclusion": "neutral", "title": "Elder left 2 markings"},
        ),
    ]
    corpus_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_path = tmp_path / "live_out.json"

    rc = lr_runner.main(["--live", "--corpus", str(corpus_path), "--out", str(out_path)])
    assert rc == 0
    original_out = capsys.readouterr().out

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in saved["verdicts"]}
    assert by_id["d-blocked"]["elder_live"] == {"conclusion": "failure", "title": "Elder blocked"}
    assert by_id["d-degraded"]["elder_live"]["title"] == "Degraded review (timeout): not a verdict"
    assert by_id["g-clear"]["classes"] == []

    _block_all_replay_io(monkeypatch)
    rc_rescore = lr_runner.main(["--rescore", str(out_path), "--show", "all"])
    captured = capsys.readouterr()
    assert rc_rescore == 0
    assert captured.err == ""
    assert captured.out.startswith(original_out)
    assert "d-blocked DAMAGING intent-mismatch" in captured.out
    assert "g-clear GOOD" in captured.out


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["score"]["damaging_blocked"].update({"hits": 0}),
        lambda d: d["score"]["structural_blocked"].update({"total": 99}),
        lambda d: d["score"]["per_class_blocked"]["intent-mismatch"].update({"hits": 0}),
        lambda d: d["score"].update({"rules_on_good": {"tampered": 1}}),
        lambda d: d["score"].update({"errors": 7}),
        lambda d: d["verdicts"][0].update({"classes": ["semantic"]}),
        lambda d: d["verdicts"][0].update({"findings": []}),
        lambda d: d["verdicts"][0].update({"elder_live": {"conclusion": "success", "title": "Elder clear"}}),
    ],
)
def test_rescore_exits_nonzero_with_diff_on_mutated_score_or_verdicts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mutator,
) -> None:
    """Verify --rescore detects any mismatch in stored score, classes, findings, or elder_live."""
    corpus_path = tmp_path / "corpus.jsonl"
    rows = [
        _sample_fixture(
            "d1",
            label="DAMAGING",
            classes=["intent-mismatch"],
            elder_live={"conclusion": "failure", "title": "Elder blocked"},
        ),
        _sample_fixture(
            "g1",
            label="GOOD",
            classes=[],
            elder_live={"conclusion": "success", "title": "Elder clear - no markings"},
        ),
    ]
    corpus_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_path = tmp_path / "mutated.json"

    assert lr_runner.main(["--live", "--corpus", str(corpus_path), "--out", str(out_path)]) == 0
    capsys.readouterr()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    mutator(data)
    out_path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")

    _block_all_replay_io(monkeypatch)
    rc = lr_runner.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc != 0
    assert "does not match offline re-grade" in captured.err
    assert "--- stored" in captured.err
    assert "+++ recomputed" in captured.err


def test_rescore_exits_nonzero_when_grader_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --rescore catches drift when lr_score.live_verdict changes behavior."""
    corpus_path = tmp_path / "corpus.jsonl"
    rows = [
        _sample_fixture(
            "d1",
            label="DAMAGING",
            classes=["intent-mismatch"],
            elder_live={"conclusion": "failure", "title": "Elder blocked"},
        ),
    ]
    corpus_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_path = tmp_path / "drift.json"

    assert lr_runner.main(["--live", "--corpus", str(corpus_path), "--out", str(out_path)]) == 0
    capsys.readouterr()

    _block_all_replay_io(monkeypatch)
    monkeypatch.setattr(
        lr_score,
        "live_verdict",
        lambda f: lr_score.Verdict(f["id"], f["label"], tuple(f["classes"]), (), error="new grader error"),
    )
    rc = lr_runner.main(["--rescore", str(out_path)])
    captured = capsys.readouterr()
    assert rc != 0
    assert "does not match offline re-grade" in captured.err
    assert "new grader error" in captured.err


def test_rescore_cli_validation_and_malformed_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --rescore rejects conflicting flags and malformed or legacy result files."""
    sample_file = tmp_path / "a.json"
    for bad_argv in (
        ["--rescore", str(sample_file), "--live"],
        ["--rescore", str(sample_file), "--out", str(tmp_path / "b.json")],
        ["--rescore", str(sample_file), "--only", "d1"],
        ["--rescore", str(sample_file), "--sample", "1"],
        ["--rescore", str(sample_file), "--cache", str(tmp_path / "cache")],
        ["--rescore", str(sample_file), "--pipeline"],
    ):
        with pytest.raises(SystemExit) as exc:
            lr_runner.main(bad_argv)
        assert exc.value.code == 2

    capsys.readouterr()
    rc_missing = lr_runner.main(["--rescore", str(tmp_path / "missing.json")])
    assert rc_missing != 0
    assert "failed to rescore" in capsys.readouterr().err

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert lr_runner.main(["--rescore", str(bad_json)]) != 0
    assert "failed to rescore" in capsys.readouterr().err

    missing_classes = tmp_path / "legacy_no_classes.json"
    missing_classes.write_text(
        json.dumps(
            {
                "source": "legacy",
                "score": lr_score.score([]).as_dict(),
                "verdicts": [{"id": "d1", "label": "DAMAGING", "findings": [], "error": ""}],
            }
        ),
        encoding="utf-8",
    )
    assert lr_runner.main(["--rescore", str(missing_classes)]) != 0
    assert "classes" in capsys.readouterr().err

    bad_findings = tmp_path / "bad_findings.json"
    bad_findings.write_text(
        json.dumps(
            {
                "source": "bad",
                "score": lr_score.score([]).as_dict(),
                "verdicts": [
                    {
                        "id": "d1",
                        "label": "DAMAGING",
                        "classes": ["semantic"],
                        "findings": ["oops"],
                        "error": "",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert lr_runner.main(["--rescore", str(bad_findings)]) != 0
    assert "invalid finding" in capsys.readouterr().err
