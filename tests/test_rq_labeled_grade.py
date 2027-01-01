"""Unit tests for rq_labeled_grade.py and opt-in --labeled-comments support in rq_runner.py."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import rq_corpus
import rq_labeled_corpus
import rq_labeled_grade
import rq_runner


def _graded_row(
    *,
    expected: str,
    predicted: str | None,
    status: str = "ok",
    change_kind: str = "bug_fix",
    model: str = "glm-5.2",
) -> dict:
    """Build one graded labeled-comment row dict for metric tests."""
    return {
        "model": model,
        "row_id": "rq-0001",
        "change_kind": change_kind,
        "rep": 0,
        "status": status,
        "expected": expected,
        "predicted": predicted,
        "correct": status == "ok" and predicted == expected,
    }


def test_parse_verdict_accepts_valid_plain_fenced_and_normalized_json():
    """Verify valid acted_on and declined verdicts parse from plain and fenced JSON."""
    assert rq_labeled_grade.parse_verdict('{"verdict": "acted_on", "reason": "fixes bug"}') == "acted_on"
    assert rq_labeled_grade.parse_verdict('{"verdict": "declined", "reason": "out of scope"}') == "declined"
    assert rq_labeled_grade.parse_verdict('```json\n{"verdict": " Acted_On "}\n```') == "acted_on"
    assert rq_labeled_grade.parse_verdict('```\n{"verdict": "DECLINED"}\n```') == "declined"


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "not json at all",
        '{"verdict": "acted_on"',
        '["acted_on"]',
        '"acted_on"',
        "{}",
        '{"judgment": "acted_on"}',
        '{"verdict": ""}',
        '{"verdict": "accepted"}',
        '{"verdict": null}',
        '{"verdict": 1}',
        '{"verdict": true}',
        '{"verdict": ["acted_on"]}',
    ],
)
def test_parse_verdict_rejects_malformed_missing_and_invalid_values(raw: str):
    """Verify malformed JSON, missing verdict fields, and invalid verdict values return None."""
    assert rq_labeled_grade.parse_verdict(raw) is None


def test_grade_verdict_scores_valid_malformed_and_failure_responses():
    """Verify grade_verdict handles TP/FP/TN/FN, bad_json, transport failures, and invalid expected."""
    tp = rq_labeled_grade.grade_verdict('{"verdict":"acted_on"}', expected="acted_on")
    assert tp == rq_labeled_grade.LabeledGraded("ok", "acted_on", "acted_on", True)

    fp = rq_labeled_grade.grade_verdict('{"verdict":"acted_on"}', expected="declined")
    assert fp == rq_labeled_grade.LabeledGraded("ok", "acted_on", "declined", False)

    tn = rq_labeled_grade.grade_verdict('{"verdict":"declined"}', expected="declined")
    assert tn == rq_labeled_grade.LabeledGraded("ok", "declined", "declined", True)

    fn = rq_labeled_grade.grade_verdict('{"verdict":"declined"}', expected="acted_on")
    assert fn == rq_labeled_grade.LabeledGraded("ok", "declined", "acted_on", False)

    bad = rq_labeled_grade.grade_verdict("looks good", expected="acted_on")
    assert bad == rq_labeled_grade.LabeledGraded("bad_json", None, "acted_on", False)

    timed_out = rq_labeled_grade.grade_verdict(None, expected="declined", failure="timeout")
    assert timed_out == rq_labeled_grade.LabeledGraded("timeout", None, "declined", False)

    errored = rq_labeled_grade.grade_verdict(None, expected="acted_on")
    assert errored == rq_labeled_grade.LabeledGraded("error", None, "acted_on", False)

    with pytest.raises(ValueError, match="unknown expected verdict"):
        rq_labeled_grade.grade_verdict('{"verdict":"acted_on"}', expected="maybe")


def test_score_rows_computes_separate_accuracy_precision_recall_and_per_kind_breakdowns():
    """Verify accuracy, separate precision and recall, and per-change_kind metrics."""
    rows = [
        # bug_fix: 2 TP, 1 FP, 1 TN -> acc=3/4, prec=2/3, rec=2/2
        _graded_row(expected="acted_on", predicted="acted_on", change_kind="bug_fix"),
        _graded_row(expected="acted_on", predicted="acted_on", change_kind="bug_fix"),
        _graded_row(expected="declined", predicted="acted_on", change_kind="bug_fix"),
        _graded_row(expected="declined", predicted="declined", change_kind="bug_fix"),
        # refactor: 1 TP, 1 FN, 1 bad_json on declined, 1 timeout -> eval=3, acc=1/3, prec=1/1, rec=1/2
        _graded_row(expected="acted_on", predicted="acted_on", change_kind="refactor"),
        _graded_row(expected="acted_on", predicted="declined", change_kind="refactor"),
        _graded_row(expected="declined", predicted=None, status="bad_json", change_kind="refactor"),
        _graded_row(expected="acted_on", predicted=None, status="timeout", change_kind="refactor"),
    ]
    scored = rq_labeled_grade.score_rows(rows)
    ov = scored.overall

    assert ov.total == 8
    assert ov.evaluated == 7
    assert ov.valid == 6
    assert ov.bad_json == 1
    assert ov.timeouts == 1
    assert ov.errors == 0
    assert (ov.tp, ov.fp, ov.tn, ov.fn) == (3, 1, 1, 1)
    assert ov.accuracy == pytest.approx(4 / 7)
    assert ov.precision == pytest.approx(3 / 4)
    assert ov.recall == pytest.approx(3 / 4)

    assert list(scored.by_kind) == ["refactor", "bug_fix"]
    bug = scored.by_kind["bug_fix"]
    assert bug.accuracy == pytest.approx(3 / 4)
    assert bug.precision == pytest.approx(2 / 3)
    assert bug.recall == pytest.approx(1.0)

    ref = scored.by_kind["refactor"]
    assert ref.evaluated == 3
    assert ref.timeouts == 1
    assert ref.accuracy == pytest.approx(1 / 3)
    assert ref.precision == pytest.approx(1.0)
    assert ref.recall == pytest.approx(0.5)


def test_compute_metrics_boundary_cases_zero_positives_zero_predictions_and_empty():
    """Verify boundary cases return None instead of dividing by zero."""
    empty = rq_labeled_grade.compute_metrics([])
    assert empty.total == 0
    assert empty.evaluated == 0
    assert empty.accuracy is None
    assert empty.precision is None
    assert empty.recall is None

    # All-zero positive predictions (model always predicts declined)
    no_pos_preds = rq_labeled_grade.compute_metrics(
        [
            _graded_row(expected="acted_on", predicted="declined"),
            _graded_row(expected="declined", predicted="declined"),
        ]
    )
    assert no_pos_preds.accuracy == pytest.approx(0.5)
    assert no_pos_preds.precision is None
    assert no_pos_preds.recall == pytest.approx(0.0)

    # All-zero ground-truth positives (only declined rows), with one false positive
    no_pos_truth = rq_labeled_grade.compute_metrics(
        [
            _graded_row(expected="declined", predicted="declined"),
            _graded_row(expected="declined", predicted="acted_on"),
        ]
    )
    assert no_pos_truth.accuracy == pytest.approx(0.5)
    assert no_pos_truth.precision == pytest.approx(0.0)
    assert no_pos_truth.recall is None

    # Bad JSON on an acted_on row counts as a missed positive (FN)
    bad_on_pos = rq_labeled_grade.compute_metrics(
        [_graded_row(expected="acted_on", predicted=None, status="bad_json")]
    )
    assert bad_on_pos.evaluated == 1
    assert bad_on_pos.fn == 1
    assert bad_on_pos.accuracy == pytest.approx(0.0)
    assert bad_on_pos.precision is None
    assert bad_on_pos.recall == pytest.approx(0.0)


def test_load_verified_corpus_succeeds_on_committed_files():
    """Verify committed labeled_review_comments.json passes digest and row_hashes verification."""
    rows, metadata = rq_labeled_grade.load_verified_corpus()
    assert len(rows) == rq_labeled_corpus.SLICE_SIZE == 50
    assert metadata["digest"] == rq_labeled_corpus.corpus_digest(rows)
    source = rq_labeled_corpus.read_labels_file(rq_labeled_corpus.LABELS_FILE)
    if source is None:
        assert metadata["label_source"] == "curated-synthetic-pending-maintainer-labeling"
    else:
        # after a maintainer's pass, the sidecar names the maintainer's source
        assert metadata["label_source"] == source[0]


def test_verify_labeled_corpus_fails_closed_on_digest_row_hash_and_total_mismatch(tmp_path: Path):
    """Verify digest, row_hashes, total_rows, and malformed file mismatches raise LabeledCorpusError."""
    rows, metadata = rq_labeled_grade.load_verified_corpus()

    bad_digest = copy.deepcopy(metadata)
    bad_digest["digest"] = "0" * 64
    with pytest.raises(rq_labeled_grade.LabeledCorpusError, match="digest mismatch"):
        rq_labeled_grade.verify_labeled_corpus(rows, bad_digest)

    bad_hashes = copy.deepcopy(metadata)
    bad_hashes["row_hashes"][0] = "deadbeefdeadbeef"
    with pytest.raises(rq_labeled_grade.LabeledCorpusError, match="row_hashes mismatch"):
        rq_labeled_grade.verify_labeled_corpus(rows, bad_hashes)

    bad_total = copy.deepcopy(metadata)
    bad_total["total_rows"] = 49
    with pytest.raises(rq_labeled_grade.LabeledCorpusError, match="total_rows mismatch"):
        rq_labeled_grade.verify_labeled_corpus(rows, bad_total)

    data_file = tmp_path / "corpus.json"
    meta_file = tmp_path / "corpus.metadata.json"
    data_file.write_text(json.dumps(rows), encoding="utf-8")
    meta_file.write_text(json.dumps(bad_digest), encoding="utf-8")
    with pytest.raises(rq_labeled_grade.LabeledCorpusError, match="digest mismatch"):
        rq_labeled_grade.load_verified_corpus(data_file, meta_file)

    meta_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(rq_labeled_grade.LabeledCorpusError, match="invalid JSON"):
        rq_labeled_grade.load_verified_corpus(data_file, meta_file)


def test_runner_default_invocation_does_not_load_or_run_labeled_slice(tmp_path, monkeypatch, capsys):
    """Verify invoking rq_runner.py without --labeled-comments leaves default behavior unchanged."""
    case = rq_corpus.build_case("off_by_one", "10k")
    out_dir = tmp_path / "default_out"

    def fail_if_loaded(*_args, **_kwargs):
        raise AssertionError("load_verified_corpus must not be called without --labeled-comments")

    async def fail_if_labeled(*_args, **_kwargs):
        raise AssertionError("run_labeled must not be called without --labeled-comments")

    async def fake_call(_client, _key, _model, _extra, _diff, _system=rq_runner.SYSTEM):
        payload = {
            "findings": [
                {
                    "path": case.path,
                    "line": case.line,
                    "severity": "high",
                    "message": case.keywords[0],
                }
            ]
        }
        return {"text": json.dumps(payload), "seconds": 0.5, "in_tok": 100, "out_tok": 20}

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-placeholder")
    monkeypatch.setattr(rq_labeled_grade, "load_verified_corpus", fail_if_loaded)
    monkeypatch.setattr(rq_runner, "run_labeled", fail_if_labeled)
    monkeypatch.setattr(rq_runner, "load_corpus", lambda _ver, _sizes: [case])
    monkeypatch.setattr(rq_runner, "call", fake_call)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rq_runner.py",
            "--models",
            "glm-5.2",
            "--reps",
            "1",
            "--sizes",
            "10k",
            "--max-plan-share",
            "1.0",
            "--out",
            str(out_dir),
        ],
    )

    rc = rq_runner.main()
    out = capsys.readouterr().out
    assert rc == 0
    assert "## Labeled review comments" not in out
    assert (out_dir / "rows.json").is_file()
    assert (out_dir / "summary.md").is_file()
    assert not (out_dir / "labeled_rows.json").exists()


def test_runner_labeled_comments_fails_closed_on_digest_mismatch_before_model_calls(monkeypatch):
    """Verify --labeled-comments refuses to run before any model calls when digest verification fails."""
    called = False

    async def fail_if_called(*_args, **_kwargs):
        nonlocal called
        called = True
        return {}

    def boom():
        raise rq_labeled_grade.LabeledCorpusError("corpus digest mismatch")

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-placeholder")
    monkeypatch.setattr(rq_labeled_grade, "load_verified_corpus", boom)
    monkeypatch.setattr(rq_runner, "call", fail_if_called)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rq_runner.py",
            "--models",
            "glm-5.2",
            "--reps",
            "1",
            "--sizes",
            "10k",
            "--max-plan-share",
            "1.0",
            "--labeled-comments",
        ],
    )

    with pytest.raises(rq_labeled_grade.LabeledCorpusError, match="digest mismatch"):
        rq_runner.main()
    assert called is False


def test_runner_labeled_comments_grades_and_renders_separate_section(tmp_path, monkeypatch, capsys):
    """Verify --labeled-comments runs grading, writes labeled_rows.json, and keeps synthetic chain intact."""
    synth_case = rq_corpus.build_case("off_by_one", "10k")
    rows, meta = rq_labeled_grade.load_verified_corpus()
    sample_labeled = rows[:4]
    out_dir = tmp_path / "labeled_out"

    async def fake_call(_client, _key, _model, _extra, prompt, system=rq_runner.SYSTEM):
        if system == rq_runner.LABELED_SYSTEM:
            verdict = "acted_on" if "Review comment:" in prompt else "declined"
            return {
                "text": json.dumps({"verdict": verdict, "reason": "test"}),
                "seconds": 0.2,
                "in_tok": 50,
                "out_tok": 10,
            }
        payload = {
            "findings": [
                {
                    "path": synth_case.path,
                    "line": synth_case.line,
                    "severity": "high",
                    "message": synth_case.keywords[0],
                }
            ]
        }
        return {"text": json.dumps(payload), "seconds": 0.5, "in_tok": 100, "out_tok": 20}

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-placeholder")
    monkeypatch.setattr(rq_runner, "load_corpus", lambda _ver, _sizes: [synth_case])
    monkeypatch.setattr(rq_labeled_grade, "load_verified_corpus", lambda: (sample_labeled, meta))
    monkeypatch.setattr(rq_runner, "call", fake_call)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rq_runner.py",
            "--models",
            "glm-5.2",
            "--reps",
            "1",
            "--sizes",
            "10k",
            "--max-plan-share",
            "1.0",
            "--labeled-comments",
            "--out",
            str(out_dir),
        ],
    )

    rc = rq_runner.main()
    out = capsys.readouterr().out
    assert rc == 0
    assert "## Labeled review comments" in out
    # the report names whatever label_source the sidecar holds, the
    # placeholder or a maintainer's
    assert meta["label_source"] in out
    assert "| model | n | evaluated | accuracy | precision | recall |" in out
    assert "### Per change_kind" in out
    labeled_file = out_dir / "labeled_rows.json"
    assert labeled_file.is_file()
    saved = json.loads(labeled_file.read_text(encoding="utf-8"))
    assert len(saved) == len(sample_labeled)
    assert all(r["status"] == "ok" and r["predicted"] == "acted_on" for r in saved)


def test_runner_labeled_comments_transport_error_exits_1(tmp_path, monkeypatch):
    """A transport error in the labeled slice alone fails the whole invocation."""
    synth_case = rq_corpus.build_case("off_by_one", "10k")
    rows, meta = rq_labeled_grade.load_verified_corpus()
    out_dir = tmp_path / "labeled_error_out"

    async def fake_call(_client, _key, _model, _extra, _prompt, system=rq_runner.SYSTEM):
        if system == rq_runner.LABELED_SYSTEM:
            # The shape call() returns for httpx.TransportError after its last attempt.
            return {"failure": "error", "detail": "ConnectError", "seconds": 0.1}
        return {"text": json.dumps({"findings": []}), "seconds": 0.1, "in_tok": 1, "out_tok": 1}

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-placeholder")
    monkeypatch.setattr(rq_runner, "load_corpus", lambda _ver, _sizes: [synth_case])
    monkeypatch.setattr(rq_labeled_grade, "load_verified_corpus", lambda: (rows[:1], meta))
    monkeypatch.setattr(rq_runner, "call", fake_call)
    argv = "rq_runner.py --models glm-5.2 --reps 1 --sizes 10k --max-plan-share 1.0 --labeled-comments"
    monkeypatch.setattr(sys, "argv", [*argv.split(), "--out", str(out_dir)])

    rc = rq_runner.main()
    synth_rows = json.loads((out_dir / "rows.json").read_text(encoding="utf-8"))
    labeled_rows = json.loads((out_dir / "labeled_rows.json").read_text(encoding="utf-8"))
    assert [r["status"] for r in labeled_rows] == ["error"]
    assert "error" not in [r["status"] for r in synth_rows]
    # rq_runner.py's rule for the main run, applied to the labeled slice: any transport error is rc 1.
    assert rc == 1
