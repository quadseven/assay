"""loom_lanes: recorded pull requests and tickets in, per-lane rows out.

The fixture (`suites/loom_lanes/fixtures/collected.json`) is a collection in
the shape `lanes_collect.py` records from `gh`, with the comment and footer
wording Loom's station and lane runner write. No test here touches the
network.
"""

from __future__ import annotations

import copy
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lanes_collect
import lanes_score

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "suites" / "loom_lanes" / "fixtures" / "collected.json"
STATION = {"station-bot"}


def _load():
    d = json.loads(FIXTURE.read_text())
    return d["repos"], tuple(d["window"]), d["bot"]


def _rows(trusted=STATION):
    repos, window, bot = _load()
    return {(r["lane"], r["model"]): r for r in lanes_score.score(repos, window, bot, trusted)}


class TestFooter(unittest.TestCase):
    def test_reads_ticket_lane_model_and_refs(self):
        body = "## Why\nx\n\n---\nLoom ticket owner.repo-105, lane opencode-go, model opencode-go/kimi-k2.7-code.\nRefs owner/repo#105"  # leak-guard-allow: placeholder repo
        self.assertEqual(
            lanes_score.parse_footer(body),
            {
                "ticket": "owner.repo-105",
                "lane": "opencode-go",
                "model": "opencode-go/kimi-k2.7-code",
                "issue": ("owner/repo", 105),
            },
        )

    def test_a_model_id_with_dots_keeps_them(self):
        f = lanes_score.parse_footer("Loom ticket o.r-1, lane zai, model zai/glm-4.7-flash.")
        self.assertEqual(f["model"], "zai/glm-4.7-flash")

    def test_without_refs_the_issue_comes_from_a_rebriefed_ticket_id(self):
        f = lanes_score.parse_footer("Loom ticket owner.my.repo-94-r3, lane codex, model gpt-6-luna.")
        self.assertEqual(f["issue"], ("owner/my.repo", 94))

    def test_a_body_with_no_footer_is_not_a_lane_pull_request(self):
        self.assertIsNone(lanes_score.parse_footer("Loom ticket, but not the footer"))
        self.assertIsNone(lanes_score.parse_footer(None))

    def test_the_last_footer_wins(self):
        body = "Loom ticket o.r-1, lane codex, model a.\nquoted\nLoom ticket o.r-1, lane zai, model b."
        self.assertEqual(lanes_score.parse_footer(body)["lane"], "zai")


class TestCollectorVisibility(unittest.TestCase):
    def test_missing_visibility_stops_collection_before_private_data_can_be_published(self):
        for visibility in (None, {}, {"isPrivate": None}):
            with (
                self.subTest(visibility=visibility),
                patch.object(lanes_collect, "gh_json", return_value=visibility),
            ):
                with self.assertRaisesRegex(ValueError, "repository visibility"):
                    lanes_collect.collect_repo("example/widgets", "2026-10-01", "review-bot")


class TestGitHubRetry(unittest.TestCase):
    def test_retries_transient_github_errors_with_bounded_backoff(self):
        success = SimpleNamespace(returncode=0, stdout="[]", stderr="")
        for error in ("HTTP 502: 502 Bad Gateway", "unexpected end of JSON input"):
            transient = SimpleNamespace(returncode=1, stdout="", stderr=error)
            with (
                self.subTest(error=error),
                patch.object(lanes_collect.subprocess, "run", side_effect=[transient, success]) as run,
                patch.object(lanes_collect.time, "sleep") as sleep,
            ):
                self.assertEqual(lanes_collect.gh("issue", "list"), "[]")
                self.assertEqual(run.call_count, 2)
                sleep.assert_called_once_with(0.5)

    def test_does_not_retry_a_nontransient_error(self):
        failure = SimpleNamespace(returncode=1, stdout="", stderr="HTTP 401: Bad credentials")
        with patch.object(lanes_collect.subprocess, "run", return_value=failure) as run:
            with self.assertRaisesRegex(SystemExit, "HTTP 401"):
                lanes_collect.gh("issue", "list")
        run.assert_called_once()


class TestFixRounds(unittest.TestCase):
    def test_each_push_onto_the_pull_request_is_one_round(self):
        repos, _, _ = _load()
        ticket = next(t for t in repos[0]["tickets"] if t["number"] == 10)
        events = lanes_score.ticket_events(ticket["comments"])
        self.assertEqual(lanes_score.fix_rounds(events, ("example/widgets", 20)), 2)
        self.assertEqual(lanes_score.fix_rounds(events, ("example/widgets", 99)), 0)

    def test_a_fix_request_alone_is_not_a_round(self):
        events = lanes_score.ticket_events(
            [
                {
                    "body": "<!-- loom:fix v1 -->\nPull request: o/r#3, branch loom/1-x",
                    "createdAt": "2026-10-10T00:00:00Z",
                }
            ]
        )
        self.assertEqual(events, [])

    def test_slots_fold_into_their_lane(self):
        events = lanes_score.ticket_events(
            [{"body": "Claimed for lane anthropic-3 (body sha256 0123456789ab)", "createdAt": "t"}]
        )
        self.assertEqual(events[0]["lane"], "anthropic")


class TestFailureClasses(unittest.TestCase):
    def test_reasons_the_runner_and_station_write(self):
        cases = {
            "agent exited 124": "timeout",
            "agent exited 1": "agent_exit",
            "agent made no commit on loom/1-x": "no_commit",
            "stopped by the operator's brain: rewritten": "stopped",
            "model gemini-x is not in the agy catalog (gemini-*, claude-*, gpt-oss-*)": "brief_or_config",
            "model foo is not a codex model": "brief_or_config",
            "zai lane runs the free Flash models only (zai/glm-4.7-flash), not zai/glm-5": "brief_or_config",
            "o/r is private; lane zai with m trains on prompts and takes public repos only": "brief_or_config",
            "push failed": "git_or_github",
            "pr create failed; branch loom/1-x is pushed": "git_or_github",
            "pull request #7 is no longer open on loom/1-x (MERGED loom/1-x)": "git_or_github",
            "no reason was recorded": "unrecorded",
            "something new": "other",
        }
        for reason, want in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(lanes_score.classify_failure(reason), want)


class TestRows(unittest.TestCase):
    def test_one_row_per_lane_and_model_that_took_a_ticket(self):
        self.assertEqual(
            sorted(_rows()),
            [
                ("agy", "agy/gemini-3.5-pro"),
                ("agy", "unknown"),
                ("anthropic", "claude-opus-5-5"),
                ("codex", "gpt-6-luna"),
                ("zai", "zai/glm-4.7-flash"),
            ],
        )

    def test_codex_counts_across_repos(self):
        r = _rows()[("codex", "gpt-6-luna")]
        self.assertEqual(r["tickets_taken"], 2)
        self.assertEqual(r["prs_opened"], 2)
        self.assertEqual(r["merged"], 2)
        self.assertEqual(r["merged_no_fix"], 1)
        self.assertEqual(r["fix_rounds_per_merged"], 1.0)
        self.assertEqual(r["median_minutes_claim_to_pr"], 22.5)  # 30 and 15
        self.assertEqual(r["findings_per_pr"], 1.5)  # 2 + 1 over 2; the bot's reply is not one
        self.assertEqual(r["high_findings_per_pr"], 1.0)
        self.assertEqual(r["failures"], {})

    def test_a_clean_merge(self):
        r = _rows()[("anthropic", "claude-opus-5-5")]
        self.assertEqual((r["prs_opened"], r["merged"], r["merged_no_fix"]), (1, 1, 1))
        self.assertEqual(r["fix_rounds_per_merged"], 0.0)
        self.assertEqual(r["median_minutes_claim_to_pr"], 40.0)
        self.assertEqual((r["findings_per_pr"], r["high_findings_per_pr"]), (1.0, 0.0))

    def test_a_lane_that_only_failed_still_has_rows(self):
        rows = _rows()
        self.assertEqual(rows[("agy", "agy/gemini-3.5-pro")]["failures"], {"timeout": 1})
        self.assertEqual(rows[("agy", "unknown")]["failures"], {"no_commit": 1})
        self.assertEqual(rows[("agy", "unknown")]["prs_opened"], 0)
        self.assertIsNone(rows[("agy", "unknown")]["findings_per_pr"])

    def test_outside_the_window_is_not_counted(self):
        r = _rows()[("codex", "gpt-6-luna")]
        self.assertNotIn("git_or_github", r["failures"])

    def test_untrusted_authors_cannot_claim(self):
        self.assertNotIn(("zai", "unknown"), _rows())
        self.assertIn(("zai", "unknown"), _rows(trusted=None))

    def test_a_hand_written_pull_request_on_a_loom_branch_is_not_a_lane_pr(self):
        self.assertEqual(
            _rows()[("anthropic", "claude-opus-5-5")]["prs"],
            ["example/widgets#21"],  # leak-guard-allow: placeholder
        )


class TestPrivateRepoContributesCountsOnly(unittest.TestCase):
    def setUp(self):
        repos, window, bot = _load()
        self.doc = lanes_score.publish(repos, window, bot, "2026-10-12", STATION)
        self.text = json.dumps(self.doc)

    def test_no_text_from_a_private_repo_is_published(self):
        for needle in ("SECRET", "secret-repo", "secret-branch"):
            self.assertNotIn(needle, self.text)
        sys.path.insert(0, str(ROOT / "tools"))
        import scoreboard

        self.assertNotIn("secret", scoreboard.render_loom_lanes(self.doc).lower())

    def test_its_counts_are_published(self):
        self.assertEqual(self.doc["repos"], {"public": ["example/widgets"], "private": 1})
        rows = {(r["lane"], r["model"]): r for r in self.doc["rows"]}
        self.assertEqual(rows[("codex", "gpt-6-luna")]["prs_opened"], 2)
        self.assertEqual(rows[("zai", "zai/glm-4.7-flash")]["failures"], {"other": 1})

    def test_public_pull_requests_are_named(self):
        rows = {(r["lane"], r["model"]): r for r in self.doc["rows"]}
        self.assertEqual(
            rows[("codex", "gpt-6-luna")]["prs"],
            ["example/widgets#20"],  # leak-guard-allow: placeholder
        )


class TestPublishedScoreboard(unittest.TestCase):
    def test_it_carries_date_window_and_caveat(self):
        d = json.loads((ROOT / "suites" / "loom_lanes" / "results" / "scoreboard.json").read_text())
        self.assertEqual(d["suite"], "loom_lanes")
        for key in ("table", "note", "measured", "window", "repos", "caveat", "rows"):
            self.assertIn(key, d)
        if d["rows"]:
            self.assertTrue(d["window"]["start"] < d["window"]["end"])
        else:
            # Not run yet: no date or window may be claimed for it.
            self.assertEqual(d["measured"], "not run")


class TestTimestampParsing(unittest.TestCase):
    def test_in_uses_utc_instants_for_iso8601_offsets(self):
        window = ("2026-10-05T00:00:00Z", "2026-10-12T00:00:00Z")
        # 2026-10-05T01:00:00+02:00 is 2026-10-04T23:00:00Z, before window[0].
        self.assertFalse(lanes_score._in("2026-10-05T01:00:00+02:00", window))
        # 2026-10-05T02:00:00+02:00 is 2026-10-05T00:00:00Z, exactly at window[0].
        self.assertTrue(lanes_score._in("2026-10-05T02:00:00+02:00", window))
        # 2026-10-11T23:30:00-02:00 is 2026-10-12T01:30:00Z, after window[1].
        self.assertFalse(lanes_score._in("2026-10-11T23:30:00-02:00", window))

    def test_ticket_events_and_claim_to_pr_handle_offsets(self):
        comments = [
            {
                "author": {"login": "station-bot"},
                "body": "Lane codex opened a pull request: https://github.com/example/widgets/pull/50",
                # 10:30Z
                "createdAt": "2026-10-10T12:30:00+02:00",
            },
            {
                "author": {"login": "station-bot"},
                "body": "Claimed for lane codex (body sha256 0123456789ab)",
                # 10:00Z (lexicographically after "2026-10-10T10:30:00Z" if shifted, but earlier in UTC)
                "createdAt": "2026-10-10T13:00:00+03:00",
            },
        ]
        events = lanes_score.ticket_events(comments, STATION)
        self.assertEqual([e["kind"] for e in events], ["claim", "opened"])
        minutes = lanes_score._claim_to_pr(events, ("example/widgets", 50), "codex")
        self.assertEqual(minutes, 30.0)


class TestDeterministicScoring(unittest.TestCase):
    def test_reversing_prs_produces_identical_rows_and_failure_attributions(self):
        repos, window, bot = _load()
        # Add two conflicting in-window PRs on the same (repo, ticket, lane)
        # plus a failed ticket run, so order-dependent pr_model overwrites would drift.
        conflict_repo = {
            "repo": "example/conflict",
            "private": False,
            "prs": [
                {
                    "number": 30,
                    "title": "Attempt A",
                    "headRefName": "loom/1-a",
                    "state": "CLOSED",
                    "createdAt": "2026-10-10T10:00:00Z",
                    "mergedAt": None,
                    "url": "https://github.com/example/conflict/pull/30",
                    "body": "Loom ticket example.conflict-1, lane codex, model model-a.\nRefs example/conflict#1",  # leak-guard-allow: placeholder repo
                },
                {
                    "number": 31,
                    "title": "Attempt B",
                    "headRefName": "loom/1-b",
                    "state": "CLOSED",
                    "createdAt": "2026-10-10T11:00:00Z",
                    "mergedAt": None,
                    "url": "https://github.com/example/conflict/pull/31",
                    "body": "Loom ticket example.conflict-1, lane codex, model model-b.\nRefs example/conflict#1",  # leak-guard-allow: placeholder repo
                },
                {
                    "number": 32,
                    "title": "Attempt C",
                    "headRefName": "loom/2-c",
                    "state": "CLOSED",
                    "createdAt": "2026-10-10T12:00:00Z",
                    "mergedAt": None,
                    "url": "https://github.com/example/conflict/pull/32",
                    "body": "Loom ticket example.conflict-2, lane codex, model model-a.\nRefs example/conflict#2",  # leak-guard-allow: placeholder repo
                },
                {
                    "number": 33,
                    "title": "Attempt D",
                    "headRefName": "loom/2-d",
                    "state": "CLOSED",
                    "createdAt": "2026-10-10T13:00:00Z",
                    "mergedAt": None,
                    "url": "https://github.com/example/conflict/pull/33",
                    "body": "Loom ticket example.conflict-2, lane codex, model model-b.\nRefs example/conflict#2",  # leak-guard-allow: placeholder repo
                },
            ],
            "tickets": [
                {
                    "number": 1,
                    "title": "Has Model line",
                    "body": "Model: ticket-declared-model",
                    "comments": [
                        {
                            "author": {"login": "station-bot"},
                            "body": "Lane codex failed: agent exited 1",
                            "createdAt": "2026-10-10T11:30:00Z",
                        }
                    ],
                },
                {
                    "number": 2,
                    "title": "No Model line",
                    "body": "Difficulty: easy",
                    "comments": [
                        {
                            "author": {"login": "station-bot"},
                            "body": "Lane codex failed: agent exited 124",
                            "createdAt": "2026-10-10T13:30:00Z",
                        }
                    ],
                },
            ],
            "reviews": {},
        }
        forward_repos = copy.deepcopy(repos) + [copy.deepcopy(conflict_repo)]
        reversed_repos = copy.deepcopy(forward_repos)
        for r in reversed_repos:
            r["prs"] = list(reversed(r["prs"]))

        forward = lanes_score.score(forward_repos, window, bot, STATION)
        backward = lanes_score.score(reversed_repos, window, bot, STATION)
        self.assertEqual(forward, backward)

        by_key = {(r["lane"], r["model"]): r for r in forward}
        # Ticket 1 falls back to its Model: line; ticket 2 falls back to unknown.
        self.assertEqual(by_key[("codex", "ticket-declared-model")]["failures"], {"agent_exit": 1})
        self.assertEqual(by_key[("codex", "unknown")]["failures"], {"timeout": 1})

    def test_out_of_window_pr_does_not_override_ticket_model_or_leak_into_pr_model(self):
        window = ("2026-10-05T00:00:00Z", "2026-10-12T00:00:00Z")
        repo = {
            "repo": "example/widgets",
            "private": False,
            "prs": [
                {
                    "number": 40,
                    "title": "Old PR",
                    "headRefName": "loom/12-old",
                    "state": "CLOSED",
                    "createdAt": "2026-09-20T10:00:00Z",
                    "mergedAt": None,
                    "url": "https://github.com/example/widgets/pull/40",
                    "body": "Loom ticket example.widgets-12, lane agy, model stale-model.\nRefs example/widgets#12",  # leak-guard-allow: placeholder repo
                }
            ],
            "tickets": [
                {
                    "number": 12,
                    "title": "Retried in window",
                    "body": "Model: agy/gemini-3.5-pro",
                    "comments": [
                        {
                            "author": {"login": "station-bot"},
                            "body": "Lane agy failed: agent exited 124",
                            "createdAt": "2026-10-10T09:00:00Z",
                        }
                    ],
                }
            ],
            "reviews": {},
        }
        _, lane_models, pr_model = lanes_score._lane_prs([repo], window)
        self.assertEqual(lane_models, {})
        self.assertEqual(pr_model, {})

        rows = {
            (r["lane"], r["model"]): r for r in lanes_score.score([repo], window, "grug-tribe[bot]", STATION)
        }
        self.assertIn(("agy", "agy/gemini-3.5-pro"), rows)
        self.assertNotIn(("agy", "stale-model"), rows)
        self.assertEqual(rows[("agy", "agy/gemini-3.5-pro")]["failures"], {"timeout": 1})

    def test_pr_merged_after_window_end_is_not_counted_as_merged(self):
        repos, window, bot = _load()
        repos = copy.deepcopy(repos)
        # Move PR 21 (anthropic) mergedAt past window[1] (2026-10-12T00:00:00Z).
        pr21 = next(p for p in repos[0]["prs"] if p["number"] == 21)
        pr21["mergedAt"] = "2026-10-12T00:00:00Z"

        rows = {(r["lane"], r["model"]): r for r in lanes_score.score(repos, window, bot, STATION)}
        r = rows[("anthropic", "claude-opus-5-5")]
        self.assertEqual(r["prs_opened"], 1)
        self.assertEqual(r["merged"], 0)
        self.assertEqual(r["merged_no_fix"], 0)
        self.assertIsNone(r["fix_rounds_per_merged"])

    def test_missing_ticket_does_not_inflate_merged_no_fix_or_skew_fix_rounds(self):
        repos, window, bot = _load()
        # Case 1: Drop ticket 11 (sole anthropic merged PR) -> merged=1, merged_with_ticket=0,
        # merged_unlinked=1, merged_no_fix=0, fix_rounds_per_merged=None.
        repos_missing_sole = copy.deepcopy(repos)
        repos_missing_sole[0]["tickets"] = [t for t in repos_missing_sole[0]["tickets"] if t["number"] != 11]
        rows_sole = {
            (r["lane"], r["model"]): r for r in lanes_score.score(repos_missing_sole, window, bot, STATION)
        }
        anth = rows_sole[("anthropic", "claude-opus-5-5")]
        self.assertEqual(anth["merged"], 1)
        self.assertEqual(anth["merged_with_ticket"], 0)
        self.assertEqual(anth["merged_unlinked"], 1)
        self.assertEqual(anth["merged_no_fix"], 0)
        self.assertIsNone(anth["fix_rounds_per_merged"])

        # Case 2: Drop ticket 6 from secret-repo (one of two codex merged PRs; the other had 2 fix rounds).
        # Codex has merged=2, merged_with_ticket=1, merged_unlinked=1, merged_no_fix=0,
        # and fix_rounds_per_merged=2.0 (2 / 1, dividing by linked merges).
        repos_missing_one = copy.deepcopy(repos)
        repos_missing_one[1]["tickets"] = [t for t in repos_missing_one[1]["tickets"] if t["number"] != 6]
        rows_one = {
            (r["lane"], r["model"]): r for r in lanes_score.score(repos_missing_one, window, bot, STATION)
        }
        codex = rows_one[("codex", "gpt-6-luna")]
        self.assertEqual(codex["merged"], 2)
        self.assertEqual(codex["merged_with_ticket"], 1)
        self.assertEqual(codex["merged_unlinked"], 1)
        self.assertEqual(codex["merged_no_fix"], 0)
        self.assertEqual(codex["fix_rounds_per_merged"], 2.0)


class TestRescoreTrustPersistence(unittest.TestCase):
    def test_collect_persists_trusted_authors_and_rescore_restores_without_flag(self):
        repos, window, bot = _load()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_collect = tmp_path / "scoreboard-collect.json"
            out_rescore = tmp_path / "scoreboard-rescore.json"
            out_override = tmp_path / "scoreboard-override.json"
            out_all = tmp_path / "scoreboard-all.json"

            with (
                patch.object(lanes_collect, "HERE", tmp_path),
                patch.object(lanes_collect, "RESULTS", tmp_path / "results"),
                patch.object(lanes_collect, "collect_repo", side_effect=repos),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = lanes_collect.main(
                    [
                        "--repo",
                        "example/widgets",
                        "--repo",
                        "example/secret-repo",
                        "--trusted-author",
                        "station-bot",
                        "--trusted-author",
                        "alpha-bot",
                        "--out",
                        str(out_collect),
                    ]
                )
            self.assertEqual(rc, 0)

            collected_files = list((tmp_path / "results").glob("collected-*.json"))
            self.assertEqual(len(collected_files), 1)
            saved = json.loads(collected_files[0].read_text())
            self.assertEqual(saved["trusted_authors"], ["alpha-bot", "station-bot"])

            # Pin window to fixture window so rows match fixture events, then rescore without --trusted-author.
            saved["window"] = list(window)
            saved["bot"] = bot
            collected_files[0].write_text(json.dumps(saved))

            stderr_rescore = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(stderr_rescore):
                rc = lanes_collect.main(["--rescore", str(collected_files[0]), "--out", str(out_rescore)])
            self.assertEqual(rc, 0)
            self.assertNotIn("warning:", stderr_rescore.getvalue().lower())
            rescore_doc = json.loads(out_rescore.read_text())
            rescore_keys = {(r["lane"], r["model"]) for r in rescore_doc["rows"]}
            self.assertNotIn(("zai", "unknown"), rescore_keys)

            # Explicit --all-authors disables saved trust filtering so spoofed stranger comment appears.
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = lanes_collect.main(
                    ["--rescore", str(collected_files[0]), "--all-authors", "--out", str(out_all)]
                )
            self.assertEqual(rc, 0)
            all_doc = json.loads(out_all.read_text())
            all_keys = {(r["lane"], r["model"]) for r in all_doc["rows"]}
            self.assertIn(("zai", "unknown"), all_keys)

            # Explicit --trusted-author overrides saved trusted_authors.
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = lanes_collect.main(
                    [
                        "--rescore",
                        str(collected_files[0]),
                        "--trusted-author",
                        "stranger",
                        "--out",
                        str(out_override),
                    ]
                )
            self.assertEqual(rc, 0)
            override_doc = json.loads(out_override.read_text())
            override_keys = {(r["lane"], r["model"]) for r in override_doc["rows"]}
            self.assertIn(("zai", "unknown"), override_keys)
            self.assertNotIn(("agy", "unknown"), override_keys)

    def test_collect_persists_null_when_unfiltered(self):
        repos, _, _ = _load()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_file = tmp_path / "scoreboard.json"
            with (
                patch.object(lanes_collect, "HERE", tmp_path),
                patch.object(lanes_collect, "RESULTS", tmp_path / "results"),
                patch.object(lanes_collect, "collect_repo", return_value=repos[0]),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = lanes_collect.main(["--repo", "example/widgets", "--out", str(out_file)])
            self.assertEqual(rc, 0)
            collected_files = list((tmp_path / "results").glob("collected-*.json"))
            saved = json.loads(collected_files[0].read_text())
            self.assertIn("trusted_authors", saved)
            self.assertIsNone(saved["trusted_authors"])

    def test_rescore_legacy_snapshot_warns_on_stderr_without_trust_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "scoreboard.json"
            stderr_buf = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(stderr_buf):
                rc = lanes_collect.main(["--rescore", str(FIXTURE), "--out", str(out_file)])
            self.assertEqual(rc, 0)
            self.assertIn("trusted_authors", stderr_buf.getvalue())
            doc = json.loads(out_file.read_text())
            keys = {(r["lane"], r["model"]) for r in doc["rows"]}
            self.assertIn(("zai", "unknown"), keys)

    def test_cannot_combine_trusted_author_and_all_authors(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            lanes_collect.main(
                ["--rescore", str(FIXTURE), "--trusted-author", "station-bot", "--all-authors"]
            )


class TestCollectorTruncationAndCrossRepo(unittest.TestCase):
    def test_collect_repo_raises_when_pr_list_hits_limit(self):
        limit = int(lanes_collect.LIMIT)
        full_prs = [{"number": i, "headRefName": "main"} for i in range(limit)]

        def fake_gh_json(*args):
            if args[:2] == ("repo", "view"):
                return {"isPrivate": False}
            if args[:2] == ("pr", "list"):
                return full_prs
            if args[:2] == ("issue", "list"):
                return []
            raise AssertionError(f"unexpected gh_json args: {args}")

        with patch.object(lanes_collect, "gh_json", side_effect=fake_gh_json):
            with self.assertRaisesRegex(RuntimeError, "truncated"):
                lanes_collect.collect_repo("example/widgets", "2026-10-05T00:00:00Z", "grug-tribe[bot]")

    def test_collect_repo_raises_when_issue_list_hits_limit(self):
        limit = int(lanes_collect.LIMIT)
        full_issues = [{"number": i, "comments": []} for i in range(limit)]

        def fake_gh_json(*args):
            if args[:2] == ("repo", "view"):
                return {"isPrivate": False}
            if args[:2] == ("pr", "list"):
                return []
            if args[:2] == ("issue", "list"):
                return full_issues
            raise AssertionError(f"unexpected gh_json args: {args}")

        with patch.object(lanes_collect, "gh_json", side_effect=fake_gh_json):
            with self.assertRaisesRegex(RuntimeError, "truncated"):
                lanes_collect.collect_repo("example/widgets", "2026-10-05T00:00:00Z", "grug-tribe[bot]")

    def test_collect_repo_fetches_cross_repo_ticket_and_preserves_private_isolation(self):
        pr_body = (
            "## Why\nCross-repo work.\n\n---\n"
            "Loom ticket example.secret-tracker-42, lane codex, model gpt-6-luna.\n"
            "Refs example/secret-tracker#42"  # leak-guard-allow: placeholder repo
        )
        cross_ticket = {
            "number": 42,
            "title": "SECRET-CROSS-TITLE",
            "body": "SECRET-CROSS-BODY",
            "comments": [
                {
                    "author": {"login": "station-bot"},
                    "body": "Claimed for lane codex (body sha256 0123456789ab)",
                    "createdAt": "2026-10-10T10:00:00Z",
                },
                {
                    "author": {"login": "station-bot"},
                    "body": "Lane codex opened a pull request: https://github.com/example/widgets/pull/77",
                    "createdAt": "2026-10-10T10:20:00Z",
                },
                {
                    "author": {"login": "station-bot"},
                    "body": "Lane codex pushed fixes to a pull request: https://github.com/example/widgets/pull/77",
                    "createdAt": "2026-10-10T10:40:00Z",
                },
                {
                    "author": {"login": "station-bot"},
                    "body": "Lane codex failed: SECRET-CROSS-FAILURE",
                    "createdAt": "2026-10-10T10:50:00Z",
                },
            ],
            "createdAt": "2026-10-10T09:00:00Z",
            "url": "https://github.com/example/secret-tracker/issues/42",
        }
        seen_repo_views: list[str] = []

        def fake_gh_json(*args):
            if args[:2] == ("repo", "view"):
                self.assertEqual(args[:5], ("repo", "view", "--json", "isPrivate", "--"))
                seen_repo_views.append(args[5])
                if args[5] == "example/widgets":
                    return {"isPrivate": False}
                if args[5] == "example/secret-tracker":
                    return {"isPrivate": True}
            if args[:2] == ("pr", "list"):
                return [
                    {
                        "number": 77,
                        "title": "Public PR",
                        "headRefName": "loom/42-cross",
                        "body": pr_body,
                        "state": "MERGED",
                        "createdAt": "2026-10-10T10:19:00Z",
                        "mergedAt": "2026-10-10T11:00:00Z",
                        "url": "https://github.com/example/widgets/pull/77",
                    }
                ]
            if args[:2] == ("issue", "list"):
                return []
            if args[:3] == ("issue", "view", "42") and "-R" in args and "example/secret-tracker" in args:
                return cross_ticket
            raise AssertionError(f"unexpected gh_json args: {args}")

        with (
            patch.object(lanes_collect, "gh_json", side_effect=fake_gh_json),
            patch.object(lanes_collect, "gh", return_value=""),
        ):
            collected = lanes_collect.collect_repo(
                "example/widgets",
                "2026-10-05T00:00:00Z",
                "grug-tribe[bot]",
                allowed_cross_repos={"example/secret-tracker"},
            )

        self.assertEqual(seen_repo_views, ["example/widgets", "example/secret-tracker"])
        self.assertEqual(len(collected["tickets"]), 1)
        self.assertEqual(collected["tickets"][0]["repo"], "example/secret-tracker")
        self.assertTrue(collected["tickets"][0]["private"])

        doc = lanes_score.publish(
            [collected],
            ("2026-10-05T00:00:00Z", "2026-10-12T00:00:00Z"),
            "grug-tribe[bot]",
            "2026-10-12",
            STATION,
        )
        text = json.dumps(doc)
        for needle in ("SECRET", "secret-tracker", "SECRET-CROSS-FAILURE"):
            self.assertNotIn(needle, text)
        rows = {(r["lane"], r["model"]): r for r in doc["rows"]}
        codex = rows[("codex", "gpt-6-luna")]
        self.assertEqual(codex["tickets_taken"], 1)
        self.assertEqual(codex["merged"], 1)
        self.assertEqual(codex["merged_no_fix"], 0)
        self.assertEqual(codex["fix_rounds_per_merged"], 1.0)
        self.assertEqual(codex["median_minutes_claim_to_pr"], 20.0)
        self.assertEqual(codex["failures"], {"other": 1})

    def test_collect_repo_fails_closed_when_cross_repo_visibility_is_missing(self):
        pr_body = (
            "Loom ticket example.other-9, lane codex, model gpt-6-luna.\n"
            "Refs example/other#9"  # leak-guard-allow: placeholder repo
        )

        def fake_gh_json(*args):
            if args[:2] == ("repo", "view"):
                self.assertEqual(args[:5], ("repo", "view", "--json", "isPrivate", "--"))
                if args[5] == "example/widgets":
                    return {"isPrivate": False}
                return {"isPrivate": None}
            if args[:2] == ("pr", "list"):
                return [
                    {
                        "number": 88,
                        "title": "Public PR",
                        "headRefName": "loom/9-cross",
                        "body": pr_body,
                        "state": "OPEN",
                        "createdAt": "2026-10-10T10:00:00Z",
                        "mergedAt": None,
                        "url": "https://github.com/example/widgets/pull/88",
                    }
                ]
            if args[:2] == ("issue", "list"):
                return []
            raise AssertionError(f"unexpected gh_json args: {args}")

        with (
            patch.object(lanes_collect, "gh_json", side_effect=fake_gh_json),
            patch.object(lanes_collect, "gh", return_value=""),
        ):
            with self.assertRaisesRegex(ValueError, "repository visibility"):
                lanes_collect.collect_repo(
                    "example/widgets",
                    "2026-10-05T00:00:00Z",
                    "grug-tribe[bot]",
                    allowed_cross_repos={"example/other"},
                )


class TestCollectorPhaseOverlap(unittest.TestCase):
    @staticmethod
    def _sample_prs() -> list[dict]:
        return [
            {
                "number": 70 + i,
                "title": f"PR {i}",
                "headRefName": f"loom/{i}-work",
                "body": f"Loom ticket example.widgets-{100 + i}, lane codex, model gpt-6-luna.",
                "state": "MERGED",
                "createdAt": "2026-10-10T10:00:00Z",
                "mergedAt": "2026-10-10T11:00:00Z",
                "url": f"https://github.com/example/widgets/pull/{70 + i}",
            }
            for i in range(3)
        ]

    @staticmethod
    def _ticket_payload(num: int) -> dict:
        return {
            "number": num,
            "title": f"Ticket {num}",
            "body": "",
            "comments": [],
            "createdAt": "2026-10-10T09:00:00Z",
            "url": f"https://github.com/example/widgets/issues/{num}",
        }

    def _run_tracked_collect(self, gh_workers: int, barrier: threading.Barrier | None = None):
        lock = threading.Lock()
        state = {"active": 0, "peak": 0, "barrier_tripped": False}
        phases: list[str] = []

        def track(kind: str, fn):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
                phases.append(kind)
            try:
                time.sleep(0.005)
                return fn()
            finally:
                with lock:
                    state["active"] -= 1

        def handle_issue_view(num_str: str):
            if barrier is not None and num_str == "100":
                barrier.wait()
                state["barrier_tripped"] = True
            return self._ticket_payload(int(num_str))

        json_handlers = {
            ("repo", "view"): lambda _args: track("repo", lambda: {"isPrivate": False}),
            ("pr", "list"): lambda _args: track("pr_list", self._sample_prs),
            ("issue", "list"): lambda _args: track("issue_list", list),
            ("issue", "view"): lambda args: track("ticket", lambda: handle_issue_view(args[2])),
        }

        def fake_gh_json(*args):
            return json_handlers[args[:2]](args)

        def fake_gh(*args):
            def _comment():
                if barrier is not None and "pulls/70/comments" in args[2]:
                    barrier.wait()
                return json.dumps({"login": "grug-tribe[bot]", "body": "note", "reply": None}) + "\n"

            return track("review", _comment)

        with (
            patch.object(lanes_collect, "gh_json", side_effect=fake_gh_json),
            patch.object(lanes_collect, "gh", side_effect=fake_gh),
        ):
            result = lanes_collect.collect_repo(
                "example/widgets", "2026-10-05T00:00:00Z", "grug-tribe[bot]", gh_workers=gh_workers
            )
        return result, state, phases

    def test_missing_tickets_and_pr_reviews_overlap_and_respect_semaphore_bound(self):
        collected, state, _ = self._run_tracked_collect(2, barrier=threading.Barrier(2, timeout=2.0))
        self.assertTrue(state["barrier_tripped"])
        self.assertLessEqual(state["peak"], 2)
        self.assertEqual([t["number"] for t in collected["tickets"]], [100, 101, 102])
        self.assertEqual(list(collected["reviews"]), ["70", "71", "72"])

    def test_collect_repo_stays_sequential_at_gh_workers_one_and_matches_concurrent_output(self):
        seq_result, seq_state, seq_phases = self._run_tracked_collect(1)
        par_result, par_state, _ = self._run_tracked_collect(4)

        self.assertEqual(seq_state["peak"], 1)
        self.assertEqual(
            seq_phases,
            ["repo", "pr_list", "issue_list", "ticket", "ticket", "ticket", "review", "review", "review"],
        )
        self.assertGreater(par_state["peak"], 1)
        self.assertLessEqual(par_state["peak"], 4)
        self.assertEqual(par_result, seq_result)

    def test_collect_repo_releases_semaphore_during_retry_sleep(self):
        completed = lanes_collect.subprocess.CompletedProcess
        lock = threading.Lock()
        state = {"active": 0, "peak": 0, "pr_attempts": 0}
        other_ran = threading.Event()

        def fake_run(cmd, capture_output=True, text=True, timeout=None):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                sub = tuple(cmd[1:3])
                if sub == ("repo", "view"):
                    return completed(cmd, 0, json.dumps({"isPrivate": False}), "")
                if sub == ("pr", "list"):
                    with lock:
                        state["pr_attempts"] += 1
                        first_try = state["pr_attempts"] == 1
                    if first_try:
                        return completed(cmd, 1, "", "HTTP 503 Service Unavailable")
                    return completed(cmd, 0, "[]", "")
                if sub == ("issue", "list"):
                    other_ran.set()
                    return completed(cmd, 0, "[]", "")
                raise AssertionError(f"unexpected cmd: {cmd}")
            finally:
                with lock:
                    state["active"] -= 1

        def fake_sleep(_delay: float) -> None:
            self.assertTrue(
                other_ran.wait(timeout=2.0),
                "semaphore permit remained held across retry sleep",
            )

        sem = threading.Semaphore(1)
        with (
            patch.object(lanes_collect.subprocess, "run", side_effect=fake_run),
            patch.object(lanes_collect.time, "sleep", side_effect=fake_sleep),
        ):
            result = lanes_collect.collect_repo(
                "example/widgets",
                "2026-10-05T00:00:00Z",
                "grug-tribe[bot]",
                gh_workers=2,
                semaphore=sem,
            )

        self.assertTrue(other_ran.is_set())
        self.assertEqual(state["peak"], 1)
        self.assertEqual(state["pr_attempts"], 2)
        self.assertEqual(result["prs"], [])


class TestRepoSlugValidationAndAllowlist(unittest.TestCase):
    def test_validate_repo_slug_accepts_valid_and_rejects_malformed_slugs(self):
        for valid in ("o/r", "example/public-repo", "my-org/my.repo_1", "a1/.hidden"):
            with self.subTest(valid=valid):
                self.assertEqual(lanes_score.validate_repo_slug(valid), valid)
        for bad in (
            "-z/injected-flag",
            "owner-/repo",
            "owner/-repo",
            "owner/..",
            "owner/.",
            "owner/repo/extra",
            "owner/repo with space",
            "../etc",
            "only-one-segment",
        ):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "invalid repository slug"):
                    lanes_score.validate_repo_slug(bad)

    def test_parse_footer_rejects_leading_dash_refs_and_ticket_owners(self):
        pr_101 = (
            "Loom ticket example.public-repo-1, lane codex, model test-model.\n"
            "Refs -z/injected-flag#1\n"  # leak-guard-allow: placeholder repo
        )
        parsed_101 = lanes_score.parse_footer(pr_101)
        self.assertIsNotNone(parsed_101)
        self.assertEqual(parsed_101["issue"], ("example/public-repo", 1))

        pr_102 = "Loom ticket -z.ticket-flag-2, lane codex, model test-model.\n"
        parsed_102 = lanes_score.parse_footer(pr_102)
        self.assertIsNotNone(parsed_102)
        self.assertIsNone(parsed_102["issue"])

        leading_dash_repo = (
            "Loom ticket example.-bad-repo-3, lane codex, model test-model.\n"
            "Refs example/-bad-repo#3\n"  # leak-guard-allow: placeholder repo
        )
        parsed_dash_repo = lanes_score.parse_footer(leading_dash_repo)
        self.assertIsNotNone(parsed_dash_repo)
        self.assertIsNone(parsed_dash_repo["issue"])

    def test_repo_is_private_validates_slug_and_uses_flag_separator(self):
        calls: list[tuple[str, ...]] = []

        def fake_call(_fn, *args: str):
            calls.append(args)
            return {"isPrivate": False}

        self.assertFalse(lanes_collect._repo_is_private("example/public-repo", fake_call))
        self.assertEqual(
            calls,
            [("repo", "view", "--json", "isPrivate", "--", "example/public-repo")],
        )

        calls.clear()
        with self.assertRaisesRegex(ValueError, "invalid repository slug"):
            lanes_collect._repo_is_private("-z/injected-flag", fake_call)
        self.assertEqual(calls, [])

    def test_fetch_missing_tickets_skips_unrequested_cross_repo_without_calling_gh(self):
        prs = [
            {
                "number": 103,
                "body": (
                    "Loom ticket example.public-repo-7, lane codex, model test-model.\n"
                    "Refs unrequested-org/private-secret-repo#7\n"  # leak-guard-allow: placeholder repo
                ),
            }
        ]
        calls: list[tuple[str, ...]] = []

        def fake_call(_fn, *args: str):
            calls.append(args)
            raise AssertionError(f"gh should not be called: {args}")

        fetched = lanes_collect._fetch_missing_tickets(
            "example/public-repo",
            prs,
            [],
            "number,title,body,comments,createdAt,url",
            fake_call,
            1,
        )
        self.assertEqual(fetched, [])
        self.assertEqual(calls, [])

    def test_main_blocks_flag_injection_and_unrequested_cross_repo_fetches(self):
        prs = [
            {
                "number": 101,
                "title": "Injected Refs",
                "headRefName": "loom/1-injected-refs",
                "body": (
                    "Loom ticket example.public-repo-1, lane codex, model test-model.\n"
                    "Refs -z/injected-flag#1\n"  # leak-guard-allow: placeholder repo
                ),
                "state": "OPEN",
                "createdAt": "2026-10-10T10:00:00Z",
                "mergedAt": None,
                "url": "https://github.com/example/public-repo/pull/101",
            },
            {
                "number": 102,
                "title": "Injected Ticket",
                "headRefName": "loom/2-injected-ticket",
                "body": "Loom ticket -z.ticket-flag-2, lane codex, model test-model.\n",
                "state": "OPEN",
                "createdAt": "2026-10-10T10:05:00Z",
                "mergedAt": None,
                "url": "https://github.com/example/public-repo/pull/102",
            },
            {
                "number": 103,
                "title": "Unrequested Cross Repo",
                "headRefName": "loom/3-unrequested",
                "body": (
                    "Loom ticket example.public-repo-7, lane codex, model test-model.\n"
                    "Refs unrequested-org/private-secret-repo#7\n"  # leak-guard-allow: placeholder repo
                ),
                "state": "OPEN",
                "createdAt": "2026-10-10T10:10:00Z",
                "mergedAt": None,
                "url": "https://github.com/example/public-repo/pull/103",
            },
        ]
        seen_calls: list[tuple[str, ...]] = []

        def fake_gh_json(*args, **_kwargs):
            seen_calls.append(args)
            if args == ("repo", "view", "--json", "isPrivate", "--", "example/public-repo"):
                return {"isPrivate": False}
            if args[:2] == ("pr", "list"):
                return prs
            if args[:2] == ("issue", "list"):
                return []
            if args[:3] == ("issue", "view", "1") and "example/public-repo" in args:
                return {
                    "number": 1,
                    "title": "Public ticket",
                    "body": "ok",
                    "comments": [],
                    "createdAt": "2026-10-10T09:00:00Z",
                    "url": "https://github.com/example/public-repo/issues/1",
                }
            raise AssertionError(f"unexpected gh_json call: {args}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_file = tmp_path / "scoreboard.json"
            with (
                patch.object(lanes_collect, "HERE", tmp_path),
                patch.object(lanes_collect, "RESULTS", tmp_path / "results"),
                patch.object(lanes_collect, "gh_json", side_effect=fake_gh_json),
                patch.object(lanes_collect, "gh", return_value=""),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = lanes_collect.main(
                    ["--repo", "example/public-repo", "--out", str(out_file), "--gh-workers", "1"]
                )
            self.assertEqual(rc, 0)
            for call_args in seen_calls:
                self.assertNotIn("-z/injected-flag", call_args)
                self.assertNotIn("unrequested-org/private-secret-repo", call_args)
            collected_files = list((tmp_path / "results").glob("collected-*.json"))
            self.assertEqual(len(collected_files), 1)
            raw_data = json.loads(collected_files[0].read_text())
            ticket_repos = {t.get("repo", "example/public-repo") for t in raw_data["repos"][0]["tickets"]}
            self.assertEqual(ticket_repos, {"example/public-repo"})

    def test_main_allow_cross_repo_flag_and_invalid_cli_slug_rejection(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            lanes_collect.main(["--repo", "-z/injected-flag"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            lanes_collect.main(["--repo", "example/public-repo", "--allow-cross-repo", "bad/.."])

        seen_allowlists: list[set[str]] = []

        def fake_collect(repo, since, bot, *, until=None, gh_workers, semaphore, allowed_cross_repos):
            self.assertIsNotNone(until)
            seen_allowlists.append(set(allowed_cross_repos))
            return {"repo": repo, "private": False, "prs": [], "tickets": [], "reviews": {}}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_file = tmp_path / "scoreboard.json"
            with (
                patch.object(lanes_collect, "HERE", tmp_path),
                patch.object(lanes_collect, "RESULTS", tmp_path / "results"),
                patch.object(lanes_collect, "collect_repo", side_effect=fake_collect),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = lanes_collect.main(
                    [
                        "--repo",
                        "example/public-repo",
                        "--allow-cross-repo",
                        "example/external-tracker",
                        "--out",
                        str(out_file),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(
                seen_allowlists,
                [{"example/public-repo", "example/external-tracker"}],
            )

    def test_cross_repo_lookup_errors_warn_without_aborting_collection(self):
        prs = [
            {
                "number": 10,
                "body": (
                    "Loom ticket example.inaccessible-1, lane codex, model test-model.\n"
                    "Refs example/inaccessible#1\n"  # leak-guard-allow: placeholder repo
                ),
            },
            {
                "number": 11,
                "body": (
                    "Loom ticket example.tracker-2, lane codex, model test-model.\n"
                    "Refs example/tracker#2\n"  # leak-guard-allow: placeholder repo
                ),
            },
            {
                "number": 12,
                "body": (
                    "Loom ticket example.tracker-3, lane codex, model test-model.\n"
                    "Refs example/tracker#3\n"  # leak-guard-allow: placeholder repo
                ),
            },
        ]

        def fake_call(_fn, *args: str):
            if args == ("repo", "view", "--json", "isPrivate", "--", "example/inaccessible"):
                raise SystemExit("HTTP 404: Not Found")
            if args == ("repo", "view", "--json", "isPrivate", "--", "example/tracker"):
                return {"isPrivate": False}
            if args[:3] == ("issue", "view", "2"):
                raise lanes_collect.gh_client.GitHubError("HTTP 404: Not Found")
            if args[:3] == ("issue", "view", "3"):
                return {"number": 3, "title": "Found", "body": "", "comments": []}
            raise AssertionError(f"unexpected call: {args}")

        stderr_buf = io.StringIO()
        with redirect_stderr(stderr_buf):
            fetched = lanes_collect._fetch_missing_tickets(
                "example/public-repo",
                prs,
                [],
                "number,title,body,comments,createdAt,url",
                fake_call,
                1,
                allowed_cross_repos={"example/inaccessible", "example/tracker"},
            )

        self.assertEqual(len(fetched), 1)
        self.assertEqual(fetched[0]["number"], 3)
        self.assertEqual(fetched[0]["repo"], "example/tracker")
        self.assertFalse(fetched[0]["private"])
        warnings = stderr_buf.getvalue()
        self.assertIn("example/inaccessible", warnings)
        self.assertIn("example/tracker#2", warnings)  # leak-guard-allow: placeholder repo


class TestReviewFetchFiltering(unittest.TestCase):
    @staticmethod
    def _make_pr(number: int, created_at: str | None, *, with_footer: bool = True) -> dict:
        body = (
            f"Loom ticket example.widgets-{100 + number}, lane codex, model gpt-6-luna."
            if with_footer
            else "Manual pull request without a Loom footer."
        )
        return {
            "number": number,
            "title": f"PR {number}",
            "headRefName": f"loom/{number}-work",
            "body": body,
            "state": "MERGED",
            "createdAt": created_at,
            "mergedAt": created_at,
            "url": f"https://github.com/example/widgets/pull/{number}",
        }

    @staticmethod
    def _make_ticket(number: int) -> dict:
        return {
            "number": number,
            "title": f"Ticket {number}",
            "body": "",
            "comments": [],
            "createdAt": "2026-10-01T00:00:00Z",
            "url": f"https://github.com/example/widgets/issues/{number}",
        }

    def test_collect_repo_skips_out_of_window_footerless_and_malformed_pr_reviews(self):
        """collect_repo fetches reviews only for in-window Loom PRs and preserves scoring output."""
        window = ("2026-10-05T00:00:00Z", "2026-10-12T00:00:00Z")
        prs = [
            self._make_pr(1, "2026-10-08T12:00:00Z"),
            self._make_pr(2, "2026-10-04T23:59:59Z"),
            self._make_pr(3, "2026-10-12T00:00:00Z"),
            self._make_pr(4, "2026-10-09T12:00:00Z", with_footer=False),
            self._make_pr(5, None),
            self._make_pr(6, "not-a-timestamp"),
        ]
        review_calls: list[tuple[str, ...]] = []
        bot_comment = {"login": "grug-tribe[bot]", "body": "high | _bug_ | `r`", "reply": None}

        def fake_gh_json(*args):
            if args[:2] == ("repo", "view"):
                return {"isPrivate": False}
            if args[:2] == ("pr", "list"):
                return prs
            if args[:2] == ("issue", "list"):
                return []
            if args[:2] == ("issue", "view"):
                return self._make_ticket(int(args[2]))
            raise AssertionError(f"unexpected gh_json args: {args}")

        def fake_gh(*args):
            review_calls.append(args)
            return json.dumps(bot_comment) + "\n"

        with (
            patch.object(lanes_collect, "gh_json", side_effect=fake_gh_json),
            patch.object(lanes_collect, "gh", side_effect=fake_gh),
        ):
            collected = lanes_collect.collect_repo(
                "example/widgets",
                window[0],
                "grug-tribe[bot]",
                until=window[1],
                gh_workers=1,
            )

        self.assertEqual(len(review_calls), 1)
        self.assertIn("pulls/1/comments?per_page=100", review_calls[0][2])
        self.assertEqual(list(collected["reviews"]), ["1"])
        self.assertEqual([p["number"] for p in collected["prs"]], [1, 2, 3, 4, 5, 6])
        self.assertEqual([t["number"] for t in collected["tickets"]], [101, 102, 103, 105, 106])

        unfiltered = {
            **collected,
            "reviews": {str(p["number"]): [bot_comment] for p in prs},
        }
        self.assertEqual(
            lanes_score.score([collected], window, "grug-tribe[bot]"),
            lanes_score.score([unfiltered], window, "grug-tribe[bot]"),
        )

    def test_collect_repo_without_until_handles_date_only_since_and_malformed_created_at(self):
        """Direct callers without `until` fetch reviews for `createdAt >= since` and skip malformed timestamps."""
        prs = [
            self._make_pr(10, "2026-10-01T00:00:00Z"),
            self._make_pr(11, "2026-09-30T23:59:59Z"),
            self._make_pr(12, "bad-date"),
        ]
        review_endpoints: list[str] = []

        def fake_gh_json(*args):
            if args[:2] == ("repo", "view"):
                return {"isPrivate": False}
            if args[:2] == ("pr", "list"):
                return prs
            if args[:2] == ("issue", "list"):
                return []
            if args[:2] == ("issue", "view"):
                return self._make_ticket(int(args[2]))
            raise AssertionError(f"unexpected gh_json args: {args}")

        def fake_gh(*args):
            review_endpoints.append(args[2])
            return ""

        with (
            patch.object(lanes_collect, "gh_json", side_effect=fake_gh_json),
            patch.object(lanes_collect, "gh", side_effect=fake_gh),
        ):
            collected = lanes_collect.collect_repo(
                "example/widgets", "2026-10-01", "grug-tribe[bot]", gh_workers=1
            )

        self.assertEqual(review_endpoints, ["repos/example/widgets/pulls/10/comments?per_page=100"])
        self.assertEqual(list(collected["reviews"]), ["10"])

    def test_fetch_pr_reviews_requests_per_page_100_and_persists_unfiltered_comments(self):
        """_fetch_pr_reviews passes per_page=100 and --jq .[], preserving all authors unfiltered."""
        seen_calls: list[tuple[str, ...]] = []
        human_comment = {
            "id": 101,
            "user": {"login": "human-reviewer", "type": "User"},
            "body": "looks good",
            "in_reply_to_id": None,
            "path": "a.py",
        }
        bot_comment = {
            "id": 102,
            "user": {"login": "grug-tribe[bot]", "type": "Bot"},
            "body": "high | _bug_ | `r`",
            "in_reply_to_id": None,
            "path": "a.py",
        }
        mixed_output = "\n".join([json.dumps(human_comment), json.dumps(bot_comment)])

        def fake_call(_fn, *args: str) -> str:
            seen_calls.append(args)
            return mixed_output

        reviews = lanes_collect._fetch_pr_reviews(
            "example/widgets",
            [{"number": 70}],
            fake_call,
            1,
        )

        self.assertEqual(
            seen_calls,
            [
                (
                    "api",
                    "--paginate",
                    "repos/example/widgets/pulls/70/comments?per_page=100",
                    "--jq",
                    ".[]",
                )
            ],
        )
        self.assertEqual(reviews, {"70": [human_comment, bot_comment]})


class TestCrossRepoOmissionProvenance(unittest.TestCase):
    """Verify cross-repo omission provenance, linked-merge scoring, rescore, and privacy."""

    @staticmethod
    def _pr(number: int, issue_ref: str, *, created_at: str = "2026-10-10T10:00:00Z") -> dict:
        return {
            "number": number,
            "title": f"PR {number}",
            "headRefName": f"loom/{number}-work",
            "body": (
                f"Loom ticket example.widgets-{number}, lane codex, model gpt-6-luna.\nRefs {issue_ref}\n"
            ),
            "state": "MERGED",
            "createdAt": created_at,
            "mergedAt": "2026-10-10T11:00:00Z",
            "url": f"https://github.com/example/widgets/pull/{number}",
        }

    @staticmethod
    def _linked_ticket_with_two_fix_rounds() -> dict:
        return {
            "number": 10,
            "title": "Local ticket",
            "body": "",
            "comments": [
                {
                    "author": {"login": "station-bot"},
                    "body": "Claimed for lane codex (body sha256 0123456789ab)",
                    "createdAt": "2026-10-10T09:30:00Z",
                },
                {
                    "author": {"login": "station-bot"},
                    "body": "Lane codex opened a pull request: https://github.com/example/widgets/pull/10",
                    "createdAt": "2026-10-10T10:00:00Z",
                },
                {
                    "author": {"login": "station-bot"},
                    "body": "Lane codex pushed fixes to a pull request: https://github.com/example/widgets/pull/10",
                    "createdAt": "2026-10-10T10:15:00Z",
                },
                {
                    "author": {"login": "station-bot"},
                    "body": "Lane codex pushed fixes to a pull request: https://github.com/example/widgets/pull/10",
                    "createdAt": "2026-10-10T10:30:00Z",
                },
            ],
            "createdAt": "2026-10-10T09:00:00Z",
            "url": "https://github.com/example/widgets/issues/10",
        }

    def test_collect_repo_records_unallowlisted_visibility_failed_and_fetch_failed_omissions(self):
        """collect_repo records structured omissions for all three reasons and warns without leaking slugs."""
        prs = [
            self._pr(1, "example/private-unlisted#71"),  # leak-guard-allow: placeholder repo
            self._pr(2, "example/private-unlisted#71"),  # leak-guard-allow: placeholder repo
            self._pr(3, "example/vis-broken#72"),  # leak-guard-allow: placeholder repo
            self._pr(4, "example/fetch-broken#73"),  # leak-guard-allow: placeholder repo
        ]

        def fake_gh_json(*args):
            if args == ("repo", "view", "--json", "isPrivate", "--", "example/widgets"):
                return {"isPrivate": False}
            if args == ("repo", "view", "--json", "isPrivate", "--", "example/vis-broken"):
                raise SystemExit("HTTP 503: SECRET-VIS-ERR")
            if args == ("repo", "view", "--json", "isPrivate", "--", "example/fetch-broken"):
                return {"isPrivate": True}
            if args[:2] == ("pr", "list"):
                return prs
            if args[:2] == ("issue", "list"):
                return []
            if args[:3] == ("issue", "view", "73"):
                raise lanes_collect.gh_client.GitHubError("HTTP 503: SECRET-FETCH-ERR")
            raise AssertionError(f"unexpected gh_json args: {args}")

        stderr_buf = io.StringIO()
        with (
            patch.object(lanes_collect, "gh_json", side_effect=fake_gh_json),
            patch.object(lanes_collect, "gh", return_value=""),
            redirect_stderr(stderr_buf),
        ):
            collected = lanes_collect.collect_repo(
                "example/widgets",
                "2026-10-05T00:00:00Z",
                "grug-tribe[bot]",
                until="2026-10-12T00:00:00Z",
                gh_workers=1,
                allowed_cross_repos={"example/vis-broken", "example/fetch-broken"},
            )

        self.assertEqual(
            collected["omitted_cross_repo_tickets"],
            [
                {"repo": "example/fetch-broken", "number": 73, "reason": "fetch_failed"},
                {"repo": "example/private-unlisted", "number": 71, "reason": "unallowlisted"},
                {"repo": "example/vis-broken", "number": 72, "reason": "visibility_failed"},
            ],
        )
        warnings = stderr_buf.getvalue()
        self.assertIn("--allow-cross-repo", warnings)
        self.assertIn("1 unallowlisted cross-repo ticket(s) across 1 repo(s)", warnings)
        self.assertNotIn("private-unlisted", warnings)
        self.assertNotIn("71", warnings)

    def test_three_pr_cross_repo_unallowlisted_and_503_keep_fix_rounds_per_merged_at_two(self):
        """Three-PR cross-repo workload reports fix_rounds_per_merged=2.0 instead of 0.67 under omissions."""
        window = ("2026-10-05T00:00:00Z", "2026-10-12T00:00:00Z")
        prs = [
            self._pr(10, "example/widgets#10"),  # leak-guard-allow: placeholder repo
            self._pr(11, "example/secret-tracker#81"),  # leak-guard-allow: placeholder repo
            self._pr(12, "example/secret-tracker#82"),  # leak-guard-allow: placeholder repo
        ]
        local_tickets = [self._linked_ticket_with_two_fix_rounds()]

        def run_case(allow_cross: set[str], expected_reason: str) -> dict:
            def fake_gh_json(*args):
                if args == ("repo", "view", "--json", "isPrivate", "--", "example/widgets"):
                    return {"isPrivate": False}
                if args == ("repo", "view", "--json", "isPrivate", "--", "example/secret-tracker"):
                    return {"isPrivate": True}
                if args[:2] == ("pr", "list"):
                    return prs
                if args[:2] == ("issue", "list"):
                    return list(local_tickets)
                if args[:2] == ("issue", "view"):
                    raise lanes_collect.gh_client.GitHubError("HTTP 503: SECRET-503-BODY")
                raise AssertionError(f"unexpected gh_json args: {args}")

            with (
                patch.object(lanes_collect, "gh_json", side_effect=fake_gh_json),
                patch.object(lanes_collect, "gh", return_value=""),
                redirect_stderr(io.StringIO()),
            ):
                collected = lanes_collect.collect_repo(
                    "example/widgets",
                    window[0],
                    "grug-tribe[bot]",
                    until=window[1],
                    gh_workers=1,
                    allowed_cross_repos=allow_cross,
                )
            doc = lanes_score.publish([collected], window, "grug-tribe[bot]", "2026-10-12", STATION)
            row = doc["rows"][0]
            self.assertEqual(row["merged"], 3)
            self.assertEqual(row["merged_with_ticket"], 1)
            self.assertEqual(row["merged_unlinked"], 2)
            self.assertEqual(row["merged_no_fix"], 0)
            self.assertEqual(row["fix_rounds_per_merged"], 2.0)
            self.assertEqual(doc["dropped_cross_repo_tickets"]["total"], 2)
            self.assertEqual(doc["dropped_cross_repo_tickets"][expected_reason], 2)
            return doc

        doc_unallowlisted = run_case(set(), "unallowlisted")
        doc_503 = run_case({"example/secret-tracker"}, "fetch_failed")
        self.assertEqual(doc_unallowlisted["rows"], doc_503["rows"])

    def test_main_persists_allowed_cross_repos_and_rescore_reproduces_provenance(self):
        """main persists allowed_cross_repos and --rescore reproduces identical scoreboard and legacy defaults."""
        window = ("2026-10-05T00:00:00Z", "2026-10-12T00:00:00Z")
        collected_repo = {
            "repo": "example/widgets",
            "private": False,
            "prs": [
                self._pr(10, "example/widgets#10"),  # leak-guard-allow: placeholder repo
                self._pr(11, "example/secret-tracker#81"),  # leak-guard-allow: placeholder repo
            ],
            "tickets": [self._linked_ticket_with_two_fix_rounds()],
            "reviews": {},
            "omitted_cross_repo_tickets": [
                {"repo": "example/secret-tracker", "number": 81, "reason": "unallowlisted"}
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_collect = tmp_path / "scoreboard-collect.json"
            out_rescore = tmp_path / "scoreboard-rescore.json"
            out_legacy = tmp_path / "scoreboard-legacy.json"

            with (
                patch.object(lanes_collect, "HERE", tmp_path),
                patch.object(lanes_collect, "RESULTS", tmp_path / "results"),
                patch.object(lanes_collect, "collect_repo", return_value=collected_repo),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = lanes_collect.main(
                    [
                        "--repo",
                        "example/widgets",
                        "--allow-cross-repo",
                        "example/alpha-tracker",
                        "--trusted-author",
                        "station-bot",
                        "--out",
                        str(out_collect),
                    ]
                )
            self.assertEqual(rc, 0)
            collected_file = next((tmp_path / "results").glob("collected-*.json"))
            saved = json.loads(collected_file.read_text())
            self.assertEqual(saved["allowed_cross_repos"], ["example/alpha-tracker", "example/widgets"])

            saved["window"] = list(window)
            collected_file.write_text(json.dumps(saved))
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = lanes_collect.main(["--rescore", str(collected_file), "--out", str(out_rescore)])
            self.assertEqual(rc, 0)
            rescored = json.loads(out_rescore.read_text())
            self.assertEqual(
                rescored["dropped_cross_repo_tickets"],
                {"total": 1, "unallowlisted": 1, "visibility_failed": 0, "fetch_failed": 0},
            )
            self.assertEqual(rescored["rows"][0]["fix_rounds_per_merged"], 2.0)

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = lanes_collect.main(["--rescore", str(FIXTURE), "--out", str(out_legacy)])
            self.assertEqual(rc, 0)
            legacy_doc = json.loads(out_legacy.read_text())
            self.assertEqual(
                legacy_doc["dropped_cross_repo_tickets"],
                {"total": 0, "unallowlisted": 0, "visibility_failed": 0, "fetch_failed": 0},
            )

    def test_omission_outputs_never_leak_private_slug_title_or_error_and_render_note(self):
        """Published scoreboard and render_loom_lanes expose only counts and linked-merge denominators."""
        sys.path.insert(0, str(ROOT / "tools"))
        import scoreboard

        window = ("2026-10-05T00:00:00Z", "2026-10-12T00:00:00Z")
        repo = {
            "repo": "example/widgets",
            "private": False,
            "prs": [
                self._pr(10, "example/widgets#10"),  # leak-guard-allow: placeholder repo
                self._pr(11, "example/secret-tracker#81"),  # leak-guard-allow: placeholder repo
                self._pr(12, "example/secret-tracker#82"),  # leak-guard-allow: placeholder repo
            ],
            "tickets": [self._linked_ticket_with_two_fix_rounds()],
            "reviews": {},
            "omitted_cross_repo_tickets": [
                {"repo": "example/secret-tracker", "number": 81, "reason": "unallowlisted"},
                {"repo": "example/secret-tracker", "number": 82, "reason": "fetch_failed"},
            ],
        }
        doc = lanes_score.publish([repo], window, "grug-tribe[bot]", "2026-10-12", STATION)
        rendered = scoreboard.render_loom_lanes(doc)
        payload = json.dumps(doc)
        for needle in ("secret-tracker", "81", "82", "HTTP 503"):
            self.assertNotIn(needle, payload)
            self.assertNotIn(needle, rendered)
        self.assertIn("| 0/1 (2 unlinked) | 2.0 |", rendered)
        self.assertIn("Note: 2 cross-repo ticket(s) were omitted during collection", rendered)
        self.assertIn("unallowlisted 1, fetch_failed 1", rendered)

        clean_doc = copy.deepcopy(doc)
        clean_doc["dropped_cross_repo_tickets"] = {
            "total": 0,
            "unallowlisted": 0,
            "visibility_failed": 0,
            "fetch_failed": 0,
        }
        self.assertNotIn("omitted during collection", scoreboard.render_loom_lanes(clean_doc))


class TestDisabledIssues(unittest.TestCase):
    def test_collect_repo_treats_disabled_issues_as_empty_ticket_list(self):
        def fake_gh_json(*args):
            if args == ("repo", "view", "--json", "isPrivate", "--", "example/no-issues"):
                return {"isPrivate": False}
            if args[:2] == ("pr", "list"):
                return [
                    {
                        "number": 7,
                        "title": "feat: example",
                        "headRefName": "loom/7-example",
                        "body": "Body\n",
                        "state": "OPEN",
                        "createdAt": "2026-10-10T10:00:00Z",
                        "mergedAt": None,
                        "url": "https://github.com/example/no-issues/pull/7",
                    }
                ]
            if args[:2] == ("issue", "list"):
                raise SystemExit(
                    "gh issue list -R failed: the 'example/no-issues' repository has disabled issues"
                )
            raise AssertionError(f"unexpected gh_json args: {args}")

        err_buf = io.StringIO()
        with (
            patch.object(lanes_collect, "gh_json", side_effect=fake_gh_json),
            patch.object(lanes_collect, "gh", return_value=""),
            redirect_stderr(err_buf),
        ):
            collected = lanes_collect.collect_repo(
                "example/no-issues",
                "2026-10-05T00:00:00Z",
                "grug-tribe[bot]",
                until="2026-10-12T00:00:00Z",
                gh_workers=1,
            )
        self.assertEqual(collected["repo"], "example/no-issues")
        self.assertFalse(collected["private"])
        self.assertEqual(len(collected["prs"]), 1)
        self.assertEqual(collected["tickets"], [])
        self.assertIn("disabled issues", err_buf.getvalue().lower())

    def test_collect_repo_still_raises_on_other_issue_list_errors(self):
        def fake_gh_json(*args):
            if args == ("repo", "view", "--json", "isPrivate", "--", "example/broken"):
                return {"isPrivate": False}
            if args[:2] == ("pr", "list"):
                return []
            if args[:2] == ("issue", "list"):
                raise SystemExit("gh issue list -R failed: HTTP 404 Not Found")
            raise AssertionError(f"unexpected gh_json args: {args}")

        with (
            patch.object(lanes_collect, "gh_json", side_effect=fake_gh_json),
            patch.object(lanes_collect, "gh", return_value=""),
            self.assertRaises(SystemExit),
        ):
            lanes_collect.collect_repo(
                "example/broken",
                "2026-10-05T00:00:00Z",
                "grug-tribe[bot]",
                until="2026-10-12T00:00:00Z",
                gh_workers=1,
            )


class TestDocumentationAlignment(unittest.TestCase):
    def test_readme_documents_cli_flags(self):
        readme = (ROOT / "suites" / "loom_lanes" / "README.md").read_text()
        for flag in (
            "--allow-cross-repo",
            "--out",
            "--trusted-author",
            "--all-authors",
            "--gh-workers",
            "--rescore",
            "--bot",
            "merged_with_ticket",
            "merged_unlinked",
            "dropped_cross_repo_tickets",
        ):
            with self.subTest(flag=flag):
                self.assertIn(flag, readme)

    def test_cli_help_documents_rescore_and_worker_flags(self):
        stdout_buf = io.StringIO()
        with (
            patch.dict(os.environ, {"COLUMNS": "200"}),
            redirect_stdout(stdout_buf),
            self.assertRaises(SystemExit) as ctx,
        ):
            lanes_collect.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = " ".join(stdout_buf.getvalue().split())
        for needle in (
            "--allow-cross-repo",
            "--trusted-author",
            "--all-authors",
            "--gh-workers",
            "Omitting it counts all authors on fresh runs; --rescore reuses saved trusted_authors unless --all-authors is passed.",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, help_text)


if __name__ == "__main__":
    unittest.main()
