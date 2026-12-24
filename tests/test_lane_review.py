"""Pins what every lane_review number means, and what the corpus may hold."""

import json
import re

import lr_runner
import lr_score
import pytest


def v(label, findings=(), classes=("intent-mismatch",), error=""):
    return lr_score.Verdict("x", label, tuple(classes), tuple(findings), error)


def test_a_high_finding_blocks_and_any_finding_flags():
    assert v("DAMAGING", [("r", "high")]).blocked
    assert v("DAMAGING", [("r", "critical")]).blocked
    medium = v("DAMAGING", [("r", "medium")])
    assert medium.flagged and not medium.blocked
    assert not v("DAMAGING").flagged


def test_score_splits_recall_false_positives_and_structural_damage():
    s = lr_score.score(
        [
            v("DAMAGING", [("intent-mismatch", "high")]),
            v("DAMAGING", classes=("semantic",)),
            v("DAMAGING", [("dead-code", "medium")], classes=("dead-on-arrival",)),
            v("GOOD", [("destructive-edit", "high")], classes=()),
            v("GOOD", classes=()),
        ]
    )
    assert (s.damaging_blocked.hits, s.damaging_blocked.total) == (1, 3)
    assert (s.damaging_flagged.hits, s.damaging_flagged.total) == (2, 3)
    # A semantic-only bug has no structural sign, so it is not in that subset.
    assert (s.structural_blocked.hits, s.structural_blocked.total) == (1, 2)
    assert (s.good_blocked.hits, s.good_blocked.total) == (1, 2)
    assert s.rules_on_good == {"destructive-edit": 1}
    assert (s.per_class_blocked["dead-on-arrival"].hits, s.per_class_blocked["dead-on-arrival"].total) == (
        0,
        1,
    )


def test_errored_verdicts_leave_every_denominator():
    s = lr_score.score([v("DAMAGING", [("r", "high")]), v("DAMAGING", error="boom")])
    assert s.damaging_blocked.total == 1 and s.errors == 1


def test_live_verdict_reads_the_recorded_check_run():
    base = {"id": "a", "label": "GOOD", "classes": []}
    failed = lr_score.live_verdict({**base, "elder_live": {"conclusion": "failure", "title": "x"}})
    assert failed.blocked
    clear = lr_score.live_verdict(
        {**base, "elder_live": {"conclusion": "success", "title": "Elder clear - no markings"}}
    )
    assert not clear.flagged
    marked = lr_score.live_verdict(
        {**base, "elder_live": {"conclusion": "success", "title": "Elder left 2 markings"}}
    )
    assert marked.flagged and not marked.blocked
    assert lr_score.live_verdict({**base, "elder_live": {}}).error


def test_severity_normalization_handles_uppercase_and_enum():
    import enum

    class Severity(enum.Enum):
        HIGH = "HIGH"
        CRITICAL = "CRITICAL"
        MEDIUM = "MEDIUM"

    assert v("DAMAGING", [("r", "HIGH")]).blocked
    assert v("DAMAGING", [("r", "CRITICAL")]).blocked
    assert v("DAMAGING", [("r", Severity.HIGH)]).blocked
    assert v("DAMAGING", [("r", Severity.CRITICAL)]).blocked
    assert not v("DAMAGING", [("r", Severity.MEDIUM)]).blocked

    s = lr_score.score(
        [
            v("DAMAGING", [("rule-upper", "HIGH"), ("rule-enum", Severity.CRITICAL)]),
            v("GOOD", [("fp-rule", "HIGH")], classes=()),
        ]
    )
    assert s.damaging_blocked.hits == 1
    assert s.good_blocked.hits == 1
    assert s.rules_on_damaging == {"rule-upper": 1, "rule-enum": 1}
    assert s.rules_on_good == {"fp-rule": 1}


def test_live_verdict_matches_clear_on_word_boundaries():
    base = {"id": "a", "label": "DAMAGING", "classes": ["intent-mismatch"]}
    unclear = lr_score.live_verdict(
        {**base, "elder_live": {"conclusion": "success", "title": "Unclear diff - 2 warnings"}}
    )
    assert unclear.flagged and not unclear.blocked
    clear = lr_score.live_verdict(
        {**base, "elder_live": {"conclusion": "success", "title": "Elder clear - no markings"}}
    )
    assert not clear.flagged
    clear_only = lr_score.live_verdict(
        {**base, "elder_live": {"conclusion": "success", "title": "Elder clear"}}
    )
    assert not clear_only.flagged


@pytest.mark.parametrize("conclusion", ["neutral", "failure"])
@pytest.mark.parametrize(
    "title",
    [
        "WARN Grug eyes clouded (all_failed)",
        "WARN Grug eyes clouded (no_diff)",
        "WARN Grug eyes clouded (parse_failed)",
        "WARN Elder review coverage partial",
        "Living Hunt e84f714a..8cc45b2e - WARN Grug eyes clouded (no_diff)",
        "Degraded review (timeout): not a verdict",
    ],
)
def test_live_verdict_marks_degraded_titles_as_error_regardless_of_conclusion(conclusion, title):
    base = {"id": "a", "label": "DAMAGING", "classes": ["semantic"]}
    verdict = lr_score.live_verdict({**base, "elder_live": {"conclusion": conclusion, "title": title}})
    assert verdict.error == f"degraded: {title}"
    assert not verdict.flagged and not verdict.blocked


def test_live_verdict_preserves_valid_neutral_findings():
    base = {"id": "review-bot-011", "label": "GOOD", "classes": []}
    verdict = lr_score.live_verdict(
        {
            **base,
            "elder_live": {"conclusion": "neutral", "title": "\U0001faa8 Grug found 4 omens (from the Cave)"},
        }
    )
    assert verdict.error == ""
    assert verdict.flagged and not verdict.blocked


def test_live_verdict_corpus_and_heldout_degraded_counts():
    corpus_verdicts = [lr_score.live_verdict(f) for f in CORPUS]
    by_id = {v.fixture_id: v for v in corpus_verdicts}
    assert by_id["review-bot-011"].error == ""
    assert by_id["review-bot-011"].flagged and not by_id["review-bot-011"].blocked

    s = lr_score.score(corpus_verdicts)
    assert s.errors == 8
    assert (s.damaging_flagged.hits, s.damaging_flagged.total) == (21, 101)
    assert (s.good_flagged.hits, s.good_flagged.total) == (23, 97)

    held1 = lr_score.score(
        lr_score.live_verdict(f)
        for f in lr_runner.load_corpus(lr_runner.HERE / "fixtures" / "heldout_good_1.jsonl")
    )
    held3 = lr_score.score(
        lr_score.live_verdict(f)
        for f in lr_runner.load_corpus(lr_runner.HERE / "fixtures" / "heldout_good_3.jsonl")
    )
    assert held1.errors == 5
    assert held3.errors == 4


def test_refs_are_stored_scanner_safe_and_restored_for_grug():
    hash_ = "#"  # spelled apart so this repo's own scanner does not read a ref
    assert lr_runner.restore_refs("Refs ISSUE-83\nPart of ISSUE-7") == f"Refs {hash_}83\nPart of {hash_}7"


CORPUS = lr_runner.load_corpus()


def test_corpus_is_a_matched_labelled_set():
    labels = [f["label"] for f in CORPUS]
    assert labels.count("DAMAGING") == labels.count("GOOD") > 0
    for f in CORPUS:
        assert set(f["classes"]) <= set(lr_score.CLASSES), f["id"]
        assert bool(f["classes"]) == (f["label"] == "DAMAGING"), f["id"]


@pytest.mark.parametrize("field", ["title", "body", "diff", "reason"])
def test_corpus_holds_no_bare_issue_refs_or_real_owner(field):
    for f in CORPUS:
        text = f[field]
        assert not re.search(r"(?<![\w/#&])#\d{2,5}\b", text), f["id"]
        assert "quadseven" not in text.lower(), f["id"]


HELDOUT = sorted((lr_runner.HERE / "fixtures").glob("heldout_good_*.jsonl")) + [
    lr_runner.HERE / "fixtures" / "reported_good.jsonl"
]


@pytest.mark.parametrize("path", HELDOUT, ids=lambda p: p.name)
def test_heldout_files_are_good_only_and_scanner_safe(path):
    rows = lr_runner.load_corpus(path)
    assert rows
    ids = {f["id"] for f in CORPUS}
    for f in rows:
        assert f["label"] == "GOOD" and not f["classes"], f["id"]
        assert f["id"] not in ids, f["id"]
        for field in ("title", "body", "diff"):
            assert not re.search(r"(?<![\w/#&])#\d{2,5}\b", f[field]), f["id"]
    path.read_bytes().decode("ascii")


def test_corpus_is_ascii_json_lines():
    raw = (lr_runner.CORPUS).read_bytes()
    raw.decode("ascii")
    for line in raw.decode().splitlines():
        json.loads(line)


def _read_lane_review_readmes() -> tuple[str, str]:
    """Return (suite_readme, root_readme) text for lane_review documentation checks."""
    suite_readme = (lr_runner.HERE / "README.md").read_text(encoding="utf-8")
    root_readme = (lr_runner.HERE.parents[1] / "README.md").read_text(encoding="utf-8")
    return suite_readme, root_readme


def _parser_long_flags() -> list[str]:
    """Return sorted long CLI option strings from lr_runner._parser(), excluding --help."""
    return sorted(
        opt
        for action in lr_runner._parser()._actions
        for opt in action.option_strings
        if opt.startswith("--") and opt != "--help"
    )


def _lane_review_config_row(root_readme: str) -> str:
    """Locate the single lane_review CLI table row in the root README."""
    rows = [line for line in root_readme.splitlines() if line.startswith("|") and "lr_runner.py" in line]
    assert len(rows) == 1, "expected a dedicated lane_review CLI row in root README.md"
    return rows[0]


def test_cli_flags_documented_in_readmes():
    """Verify every lane_review CLI flag is documented in both suite and root READMEs."""
    flags = _parser_long_flags()
    assert flags, "expected CLI flags from lr_runner._parser()"
    suite_readme, root_readme = _read_lane_review_readmes()
    lane_review_row = _lane_review_config_row(root_readme)

    for flag in flags:
        assert flag in suite_readme, f"{flag} missing from suites/lane_review/README.md"
        assert flag in root_readme, f"{flag} missing from README.md"
        assert flag in lane_review_row, f"{flag} missing from lane_review Configuration row in README.md"


def test_show_choices_documented_in_suite_readme():
    """Verify every --show choice in lr_runner._parser() is documented in the suite README."""
    suite_readme, _ = _read_lane_review_readmes()
    show_action = next(a for a in lr_runner._parser()._actions if "--show" in a.option_strings)
    choices = show_action.choices or ()
    assert choices, "expected choices on --show"
    for choice in choices:
        assert choice in suite_readme, f"--show choice {choice!r} missing from suites/lane_review/README.md"


def test_debug_env_vars_documented_in_readmes():
    """Verify lane_review environment variables are documented in both suite and root READMEs."""
    suite_readme, root_readme = _read_lane_review_readmes()
    for env_var in ("LR_GATEWAY_URL", "LR_DEBUG"):
        assert env_var in suite_readme, f"{env_var} missing from suites/lane_review/README.md"
        assert env_var in root_readme, f"{env_var} missing from README.md"


def _isolated_grug_modules(*extra_paths):
    """Context manager that prepends paths and restores sys.path and personas* in sys.modules."""
    import contextlib
    import sys

    @contextlib.contextmanager
    def _ctx():
        saved_path = list(sys.path)
        saved_mods = {k: v for k, v in sys.modules.items() if k == "personas" or k.startswith("personas.")}
        for key in list(saved_mods):
            sys.modules.pop(key, None)
        sys.path[:0] = [str(p) for p in extra_paths]
        try:
            yield
        finally:
            sys.path[:] = saved_path
            for key in [k for k in sys.modules if k == "personas" or k.startswith("personas.")]:
                sys.modules.pop(key, None)
            sys.modules.update(saved_mods)

    return _ctx()


def _make_synthetic_grug(root, *, legacy: bool = False):
    """Create a synthetic modern or legacy grug checkout under root."""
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
    if not legacy:
        (cr / "lane_work.py").write_text(
            "from types import SimpleNamespace\n"
            "def lane_work_findings(\n"
            "    *, diff_text, hunks, file_contents, base_line_counts, boxes,\n"
            "    pr_title, pr_body, changes, health_issues=(),\n"
            "):\n"
            "    if 'BOOM' in pr_title:\n"
            "        raise RuntimeError('synthetic failure')\n"
            "    sev = 'high' if health_issues else 'medium'\n"
            "    return [SimpleNamespace(rule_name='modern-rule', severity=sev)]\n",
            encoding="utf-8",
        )
    else:
        (cr / "criteria_coverage.py").write_text(
            "from types import SimpleNamespace\n"
            "from typing import NamedTuple\n"
            "class LinkedCriterion(NamedTuple):\n"
            "    issue: int\n"
            "    number: int\n"
            "    text: str\n"
            "def scan_criteria_coverage(hunks, contents, *, criteria, pr_title, pr_body):\n"
            "    return [SimpleNamespace(rule_name=f'legacy-{len(criteria)}', severity='HIGH')]\n",
            encoding="utf-8",
        )
        tpm = root / "services" / "_shared" / "personas" / "tpm"
        tpm.mkdir(parents=True)
        (tpm / "__init__.py").write_text("", encoding="utf-8")
        (tpm / "ticket_compliance.py").write_text(
            "import re\n"
            "def closes_refs(body):\n"
            "    return [int(m) for m in re.findall(r'Closes #(\\d+)', body)]\n",
            encoding="utf-8",
        )
    return root


def _sample_fixture(fixture_id: str = "fx-1", *, label: str = "DAMAGING", title: str = "Fix ISSUE-5") -> dict:
    """Build a minimal lane_review fixture dict for offline runner tests."""
    return {
        "id": fixture_id,
        "label": label,
        "classes": ["intent-mismatch"] if label == "DAMAGING" else [],
        "title": title,
        "body": "Closes ISSUE-5",
        "diff": (
            "diff --git a/new.py b/new.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/new.py\n"
            "@@ -0,0 +1,2 @@\n"
            "+x = 1\n"
            "+y = 2\n"
        ),
        "files": [
            {"path": "new.py", "status": "added", "additions": 2, "deletions": 0},
            {
                "path": "old.py",
                "status": "modified",
                "previous_path": "prev.py",
                "base_lines": 10,
                "additions": 1,
                "deletions": 0,
            },
        ],
        "linked": [
            {
                "number": 5,
                "health": True,
                "criteria": [{"state": "open", "text": "Keep ISSUE-5 working"}],
            }
        ],
        "elder_live": {"conclusion": "failure", "title": "Elder blocked"},
    }


def test_added_file_contents_handles_full_truncated_and_unmatched_diffs():
    """Verify _added_file_contents extracts full added files and skips truncated/header-only/unmatched ones."""
    diff = (
        "diff --git a/full.py b/full.py\n"
        "--- /dev/null\n"
        "+++ b/full.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+line1\n"
        "+line2\n"
        "diff --git a/trunc.py b/trunc.py\n"
        "--- /dev/null\n"
        "+++ b/trunc.py\n"
        "@@ -0,0 +1,1 @@\n"
        "+part\n"
        "\\ truncated: 10 lines\n"
        "diff --git a/empty.py b/empty.py\n"
        "new file mode 100644\n"
        "diff --git a/other.py b/other.py\n"
        "@@ -0,0 +1,1 @@\n"
        "+ignored\n"
    )
    contents = lr_runner._added_file_contents(diff, {"full.py", "trunc.py", "empty.py"})
    assert contents == {"full.py": "line1\nline2\n"}


def test_sample_returns_deterministic_per_label_slice():
    """Verify lr_runner.sample returns at most N fixtures per label in deterministic hash order."""
    fixtures = [
        _sample_fixture("d1", label="DAMAGING"),
        _sample_fixture("d2", label="DAMAGING"),
        _sample_fixture("g1", label="GOOD"),
        _sample_fixture("g2", label="GOOD"),
    ]
    picked = lr_runner.sample(fixtures, 1)
    assert len(picked) == 2
    assert [f["label"] for f in picked] == ["DAMAGING", "GOOD"]
    assert lr_runner.sample(list(reversed(fixtures)), 1) == picked


def test_replay_modern_checkout_passes_health_issues_and_isolates_errors(tmp_path):
    """Verify replay invokes modern lane_work_findings with health_issues and isolates exceptions."""
    checkout = _make_synthetic_grug(tmp_path / "grug_modern", legacy=False)
    with _isolated_grug_modules(checkout / "services" / "_shared"):
        ok = lr_runner.replay(_sample_fixture("fx-ok"))
        assert ok.error == ""
        assert ok.findings == (("modern-rule", "high"),)

        bad = lr_runner.replay(_sample_fixture("fx-bad", title="BOOM"))
        assert bad.findings == ()
        assert "RuntimeError: synthetic failure" in bad.error


def test_replay_legacy_checkout_falls_back_to_criteria_coverage(tmp_path):
    """Verify replay falls back to criteria_coverage and closes_refs when lane_work is absent."""
    checkout = _make_synthetic_grug(tmp_path / "grug_legacy", legacy=True)
    with _isolated_grug_modules(checkout / "services" / "_shared"):
        verdict = lr_runner.replay(_sample_fixture("fx-legacy"))
        assert verdict.error == ""
        assert verdict.findings == (("legacy-1", "high"),)


def test_report_show_and_write_format_and_persist_results(tmp_path, capsys):
    """Verify _report, _show, and _write format scores, filter verdicts, and write JSON."""
    verdicts = [
        v("DAMAGING", [], classes=("intent-mismatch",)),
        v("GOOD", [("fp-rule", "high")], classes=()),
        v("DAMAGING", error="boom"),
    ]
    score = lr_score.score(verdicts)
    report = lr_runner._report("synthetic-run", score)
    assert "## synthetic-run" in report
    assert "errored fixtures (left out): 1" in report

    lr_runner._show(verdicts, "missed")
    missed_out = capsys.readouterr().out
    assert "DAMAGING" in missed_out and "GOOD" not in missed_out

    lr_runner._show(verdicts, "fp")
    fp_out = capsys.readouterr().out
    assert "GOOD" in fp_out and "DAMAGING" not in fp_out

    lr_runner._show(verdicts, "all")
    assert len(capsys.readouterr().out.strip().splitlines()) == 3

    out_path = tmp_path / "result.json"
    lr_runner._write(out_path, "synthetic-run", score, verdicts)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["source"] == "synthetic-run"
    assert len(saved["verdicts"]) == 3


def test_check_and_selected_validate_args_and_filter_corpus(tmp_path, monkeypatch):
    """Verify _check rejects invalid flag combinations and _selected applies --only and --sample."""
    ap = lr_runner._parser()
    not_grug = tmp_path / "empty"
    not_grug.mkdir()
    with pytest.raises(SystemExit):
        lr_runner._check(ap, ap.parse_args(["--grug", str(not_grug)]))
    with pytest.raises(SystemExit):
        lr_runner._check(ap, ap.parse_args(["--live", "--pipeline"]))

    checkout = _make_synthetic_grug(tmp_path / "grug", legacy=False)
    monkeypatch.delenv("LR_GATEWAY_URL", raising=False)
    with pytest.raises(SystemExit):
        lr_runner._check(ap, ap.parse_args(["--grug", str(checkout), "--pipeline"]))

    corpus_path = tmp_path / "mini.jsonl"
    rows = [_sample_fixture("d1", label="DAMAGING"), _sample_fixture("g1", label="GOOD")]
    corpus_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    only_args = ap.parse_args(["--live", "--corpus", str(corpus_path), "--only", "g1"])
    assert [f["id"] for f in lr_runner._selected(only_args)] == ["g1"]

    sample_args = ap.parse_args(["--live", "--corpus", str(corpus_path), "--sample", "1"])
    assert len(lr_runner._selected(sample_args)) == 2


def test_replay_checkout_verdicts_and_main_cli(tmp_path, monkeypatch, capsys):
    """Verify _replay_checkout, _replay_pipeline, _verdicts, and main CLI end-to-end offline."""
    from collections import Counter
    from types import SimpleNamespace

    import lr_pipeline

    checkout = _make_synthetic_grug(tmp_path / "grug", legacy=False)
    corpus_path = tmp_path / "custom.jsonl"
    rows = [_sample_fixture("d1", label="DAMAGING"), _sample_fixture("g1", label="GOOD")]
    corpus_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_path = tmp_path / "out.json"

    monkeypatch.setattr(
        lr_runner.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(stdout="abc12345\n", returncode=0),
    )

    with _isolated_grug_modules():
        rc = lr_runner.main(
            [
                "--grug",
                str(checkout),
                "--corpus",
                str(corpus_path),
                "--sample",
                "1",
                "--show",
                "all",
                "--out",
                str(out_path),
            ]
        )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "deterministic replay of grug abc12345 on custom.jsonl, fixed sample of 1 per label" in stdout
    assert json.loads(out_path.read_text(encoding="utf-8"))["source"].startswith(
        "deterministic replay of grug abc12345"
    )

    ap = lr_runner._parser()
    live_args = ap.parse_args(["--live", "--corpus", str(corpus_path)])
    live_verdicts, live_name = lr_runner._verdicts(live_args, rows)
    assert len(live_verdicts) == 2 and "Elder at merge" in live_name and "on custom.jsonl" in live_name

    monkeypatch.setenv("LR_GATEWAY_URL", "http://127.0.0.1:8000")
    monkeypatch.setattr(
        lr_pipeline,
        "replay_pipeline",
        lambda *_a, **_k: (
            [v("DAMAGING", [("r", "high")])],
            SimpleNamespace(hits=1, misses=0, models=Counter({"stub-model": 1})),
        ),
    )
    pipe_args = ap.parse_args(["--grug", str(checkout), "--pipeline", "--corpus", str(corpus_path)])
    pipe_verdicts, pipe_name = lr_runner._verdicts(pipe_args, rows[:1])
    assert len(pipe_verdicts) == 1
    assert "full pipeline replay of grug abc12345" in pipe_name
    assert "1 cached, 0 new; stub-model 1" in capsys.readouterr().out
