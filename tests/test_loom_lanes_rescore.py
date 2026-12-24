"""Offline unit tests for loom_lanes unfiltered review persistence, scoring-time filtering, and --rescore."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import lanes_collect
import lanes_score
import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "suites" / "loom_lanes" / "fixtures" / "collected.json"


def _raw_comment(
    comment_id: int,
    login: str | None,
    body: str,
    *,
    user_type: str = "Bot",
    in_reply_to_id: int | None = None,
    path: str = "src/app.py",
) -> dict:
    """Build a raw GitHub pull-request review comment payload."""
    user = {"login": login, "type": user_type} if login is not None else None
    return {
        "id": comment_id,
        "user": user,
        "body": body,
        "in_reply_to_id": in_reply_to_id,
        "path": path,
        "line": 12,
        "commit_id": "abc123def456",
        "created_at": "2026-10-10T11:00:00Z",
        "author_association": "NONE",
    }


def _block_all_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if --rescore attempts any GitHub CLI or subprocess IO."""

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("network/gh IO must not run during --rescore")

    monkeypatch.setattr(lanes_collect, "gh", _forbidden)
    monkeypatch.setattr(lanes_collect, "gh_json", _forbidden)
    monkeypatch.setattr(lanes_collect, "collect_repo", _forbidden)
    monkeypatch.setattr(lanes_collect.subprocess, "run", _forbidden)


def _sample_live_repo_payload(pr_created: str, pr_merged: str, claim_at: str, opened_at: str) -> dict:
    """Build raw gh_json/gh payloads for a single in-window Loom PR with mixed review comments."""
    pr = {
        "number": 50,
        "title": "Add widget parser",
        "headRefName": "loom/50-widget-parser",
        "state": "MERGED",
        "createdAt": pr_created,
        "mergedAt": pr_merged,
        "url": "https://github.com/example/widgets/pull/50",
        "body": (
            "## Why\nAdd widget parser.\n\n---\n"
            "Loom ticket example.widgets-50, lane codex, model gpt-6-luna.\n"
            "Refs example/widgets#50"  # leak-guard-allow: placeholder repo
        ),
    }
    ticket = {
        "number": 50,
        "title": "Add widget parser",
        "body": "Difficulty: easy",
        "createdAt": claim_at,
        "url": "https://github.com/example/widgets/issues/50",
        "comments": [
            {
                "author": {"login": "station-bot"},
                "body": "Claimed for lane codex (body sha256 0123456789ab)",
                "createdAt": claim_at,
            },
            {
                "author": {"login": "station-bot"},
                "body": "Lane codex opened a pull request: https://github.com/example/widgets/pull/50",
                "createdAt": opened_at,
            },
            {
                "author": {"login": "untrusted-user"},
                "body": "Claimed for lane zai (body sha256 0123456789ab)",
                "createdAt": opened_at,
            },
        ],
    }
    comments = [
        _raw_comment(1, "grug-tribe[bot]", "high | _security_ | `sqli`", user_type="Bot"),
        _raw_comment(2, "grug-tribe[bot]", "medium | _bug_ | `edge`", user_type="Bot"),
        _raw_comment(3, "grug-tribe[bot]", "Fixed in abc123", user_type="Bot", in_reply_to_id=1),
        _raw_comment(4, "human-reviewer", "high | _style_ | `nit`", user_type="User"),
        _raw_comment(5, "alt-reviewer[bot]", "critical | _perf_ | `n-plus-one`", user_type="Bot"),
        _raw_comment(6, None, "high | _deleted_ | `ghost`"),
    ]
    return {"pr": pr, "ticket": ticket, "comments": comments}


def _run_mocked_collection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    trusted_authors: list[str] | None = None,
) -> tuple[Path, Path, dict]:
    """Run lanes_collect.main against mocked gh responses and return (collected_path, out_path, payload)."""
    now = datetime.now(UTC).replace(microsecond=0)
    claim_at = (now - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    opened_at = (now - timedelta(hours=2, minutes=40)).strftime("%Y-%m-%dT%H:%M:%SZ")
    pr_created = (now - timedelta(hours=2, minutes=41)).strftime("%Y-%m-%dT%H:%M:%SZ")
    pr_merged = (now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = _sample_live_repo_payload(pr_created, pr_merged, claim_at, opened_at)

    def fake_gh_json(*args, **_kwargs):
        if args[:2] == ("repo", "view"):
            return {"isPrivate": False}
        if args[:2] == ("pr", "list"):
            return [payload["pr"]]
        if args[:2] == ("issue", "list"):
            return [payload["ticket"]]
        raise AssertionError(f"unexpected gh_json call: {args}")

    def fake_gh(*args, **_kwargs):
        assert args[:2] == ("api", "--paginate")
        assert "pulls/50/comments?per_page=100" in args[2]
        assert args[3:] == ("--jq", ".[]")
        return "\n".join(json.dumps(c) for c in payload["comments"]) + "\n"

    monkeypatch.setattr(lanes_collect, "HERE", tmp_path)
    monkeypatch.setattr(lanes_collect, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(lanes_collect, "gh_json", fake_gh_json)
    monkeypatch.setattr(lanes_collect, "gh", fake_gh)

    out_path = tmp_path / "scoreboard.json"
    argv = ["--repo", "example/widgets", "--out", str(out_path), "--gh-workers", "1"]
    for author in trusted_authors or ():
        argv.extend(["--trusted-author", author])

    rc = lanes_collect.main(argv)
    assert rc == 0
    collected_files = list((tmp_path / "results").glob("collected-*.json"))
    assert len(collected_files) == 1
    return collected_files[0], out_path, payload


def test_collect_persists_unfiltered_raw_reviews_trusted_authors_and_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Collection stores all raw PR review comments unfiltered alongside trusted_authors and summary."""
    collected_path, out_path, payload = _run_mocked_collection(
        monkeypatch, tmp_path, trusted_authors=["station-bot"]
    )
    capsys.readouterr()

    saved = json.loads(collected_path.read_text(encoding="utf-8"))
    published = json.loads(out_path.read_text(encoding="utf-8"))

    assert saved["trusted_authors"] == ["station-bot"]
    assert saved["bot"] == "grug-tribe[bot]"
    assert saved["summary"] == published
    persisted_comments = saved["repos"][0]["reviews"]["50"]
    assert persisted_comments == payload["comments"]
    assert [c["user"]["login"] if c["user"] else None for c in persisted_comments] == [
        "grug-tribe[bot]",
        "grug-tribe[bot]",
        "grug-tribe[bot]",
        "human-reviewer",
        "alt-reviewer[bot]",
        None,
    ]
    assert persisted_comments[3]["user"]["type"] == "User"
    assert persisted_comments[3]["path"] == "src/app.py"

    # Scoring filtered out human-reviewer, alt-reviewer[bot], reply, deleted user, and untrusted-user.
    assert len(published["rows"]) == 1
    row = published["rows"][0]
    assert (row["lane"], row["model"]) == ("codex", "gpt-6-luna")
    assert row["findings_per_pr"] == 2.0
    assert row["high_findings_per_pr"] == 1.0


def test_scoring_filters_raw_and_legacy_review_comments_and_supports_bot_override() -> None:
    """review_findings handles both raw GitHub payloads and legacy flattened dicts."""
    raw_comments = [
        _raw_comment(1, "grug-tribe[bot]", "high | _sec_ | `r1`", user_type="Bot"),
        _raw_comment(2, "grug-tribe[bot]", "low | _style_ | `r2`", user_type="Bot"),
        _raw_comment(3, "grug-tribe[bot]", "high | _reply_ | `r3`", user_type="Bot", in_reply_to_id=1),
        _raw_comment(4, "human-reviewer", "critical | _human_ | `r4`", user_type="User"),
        _raw_comment(5, "alt-reviewer[bot]", "critical | _alt_ | `r5`", user_type="Bot"),
        _raw_comment(6, None, "high | _ghost_ | `r6`"),
        "not-a-dict",
    ]
    assert lanes_score.review_findings(raw_comments, "grug-tribe[bot]") == (2, 1)
    assert lanes_score.review_findings(raw_comments, "alt-reviewer[bot]") == (1, 1)
    assert lanes_score.review_findings(raw_comments, "human-reviewer") == (1, 1)

    legacy_comments = [
        {"login": "grug-tribe[bot]", "body": "high | _sec_ | `r1`", "reply": None},
        {"login": "grug-tribe[bot]", "body": "high | _sec_ | `r2`", "reply": 99},
        {"login": "human-reviewer", "body": "high | _human_ | `r3`", "reply": None},
    ]
    assert lanes_score.review_findings(legacy_comments, "grug-tribe[bot]") == (1, 1)


def test_rescore_round_trip_offline_and_bot_override_zero_network_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--rescore verifies stored summary offline without touching scoreboard.json and supports --bot override."""
    collected_path, _out_path, _payload = _run_mocked_collection(
        monkeypatch, tmp_path, trusted_authors=["station-bot"]
    )
    capsys.readouterr()

    default_scoreboard = tmp_path / "results" / "scoreboard.json"
    assert not default_scoreboard.exists()

    _block_all_network(monkeypatch)
    rc_default = lanes_collect.main(["--rescore", str(collected_path)])
    captured = capsys.readouterr()
    assert rc_default == 0
    assert captured.err == ""
    assert "codex" in captured.out
    assert not default_scoreboard.exists()

    rc_verify = lanes_collect.main(["--rescore", str(collected_path), "--verify"])
    captured_verify = capsys.readouterr()
    assert rc_verify == 0
    assert captured_verify.err == ""

    # Re-scoring offline with --bot alt-reviewer[bot] picks up the alternate bot's raw comment.
    alt_out = tmp_path / "alt-scoreboard.json"
    rc_alt = lanes_collect.main(
        ["--rescore", str(collected_path), "--bot", "alt-reviewer[bot]", "--out", str(alt_out)]
    )
    capsys.readouterr()
    assert rc_alt == 0
    alt_doc = json.loads(alt_out.read_text(encoding="utf-8"))
    assert alt_doc["rows"][0]["findings_per_pr"] == 1.0
    assert alt_doc["rows"][0]["high_findings_per_pr"] == 1.0


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["summary"]["rows"][0].update({"merged": 99}),
        lambda d: d["summary"]["rows"][0].update({"findings_per_pr": 0.0}),
        lambda d: d["summary"]["dropped_cross_repo_tickets"].update({"total": 5}),
        lambda d: d["summary"].update({"measured": "1999-01-01"}),
    ],
)
def test_rescore_exits_nonzero_with_diff_on_mutated_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mutator,
) -> None:
    """--rescore exits non-zero and prints a unified diff when the stored summary is tampered with."""
    collected_path, _out_path, _payload = _run_mocked_collection(
        monkeypatch, tmp_path, trusted_authors=["station-bot"]
    )
    capsys.readouterr()

    data = json.loads(collected_path.read_text(encoding="utf-8"))
    mutator(data)
    collected_path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    _block_all_network(monkeypatch)
    rc = lanes_collect.main(["--rescore", str(collected_path)])
    captured = capsys.readouterr()
    assert rc != 0
    assert "does not match offline re-grade" in captured.err
    assert "--- stored" in captured.err
    assert "+++ recomputed" in captured.err


def test_rescore_exits_nonzero_when_grader_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--rescore detects drift when lanes_score.review_findings changes behavior."""
    collected_path, _out_path, _payload = _run_mocked_collection(
        monkeypatch, tmp_path, trusted_authors=["station-bot"]
    )
    capsys.readouterr()

    _block_all_network(monkeypatch)
    monkeypatch.setattr(lanes_score, "review_findings", lambda _comments, _bot: (9, 9))
    rc = lanes_collect.main(["--rescore", str(collected_path)])
    captured = capsys.readouterr()
    assert rc != 0
    assert "does not match offline re-grade" in captured.err
    assert "--- stored" in captured.err
    assert "+++ recomputed" in captured.err


def test_legacy_fixture_rescore_compatibility_and_verify_rejection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Legacy collected.json without trusted_authors or summary rescores cleanly, and fails --verify."""
    _block_all_network(monkeypatch)
    out_file = tmp_path / "legacy-out.json"
    rc = lanes_collect.main(["--rescore", str(FIXTURE), "--out", str(out_file)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "trusted_authors" in captured.err
    doc = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(doc["rows"]) == 6

    rc_verify = lanes_collect.main(["--rescore", str(FIXTURE), "--verify"])
    captured_verify = capsys.readouterr()
    assert rc_verify != 0
    assert "missing object 'summary'" in captured_verify.err

    # Upgrading a legacy snapshot with its computed summary makes --verify pass offline.
    upgraded = copy.deepcopy(json.loads(FIXTURE.read_text(encoding="utf-8")))
    upgraded["trusted_authors"] = None
    upgraded["summary"] = doc
    upgraded_path = tmp_path / "upgraded.json"
    upgraded_path.write_text(json.dumps(upgraded, indent=1), encoding="utf-8")

    rc_upgraded = lanes_collect.main(["--rescore", str(upgraded_path), "--verify"])
    captured_upgraded = capsys.readouterr()
    assert rc_upgraded == 0
    assert captured_upgraded.err == ""


def test_rescore_cli_validation_and_malformed_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--rescore rejects conflicting flags and reports clean errors for missing or malformed files."""
    sample = tmp_path / "collected.json"
    for bad_argv in (
        ["--verify"],
        ["--rescore", str(sample), "--repo", "example/widgets"],
        ["--rescore", str(sample), "--allow-cross-repo", "example/other"],
        ["--rescore", str(sample), "--trusted-author", "a", "--all-authors"],
    ):
        with pytest.raises(SystemExit) as exc:
            lanes_collect.main(bad_argv)
        assert exc.value.code == 2

    capsys.readouterr()
    assert lanes_collect.main(["--rescore", str(tmp_path / "missing.json")]) != 0
    assert "failed to rescore" in capsys.readouterr().err

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    assert lanes_collect.main(["--rescore", str(bad_json)]) != 0
    assert "failed to rescore" in capsys.readouterr().err

    bad_shape = tmp_path / "bad_shape.json"
    bad_shape.write_text(json.dumps({"repos": "nope"}), encoding="utf-8")
    assert lanes_collect.main(["--rescore", str(bad_shape)]) != 0
    assert "failed to rescore" in capsys.readouterr().err
