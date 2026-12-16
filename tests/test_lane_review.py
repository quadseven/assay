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
