"""Integration tests for suites/agentic_coding/runner.py grading box isolation."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    import pytest
except ImportError:  # pragma: no cover - bare stdlib unittest without pytest
    pytest = None

if pytest is not None:
    pytestmark = pytest.mark.integration

_TESTS_DIR = str(Path(__file__).resolve().parent)
_SUITE_DIR = str(Path(__file__).resolve().parent.parent / "suites" / "agentic_coding")
for _p in (_TESTS_DIR, _SUITE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ac_grading  # noqa: E402
from _agentic_coding_helpers import (  # noqa: E402
    SANDBOX_CAPABILITY,
    SOCKET_CAPABILITY,
    _task,
    live_proxy,
)
from grade import Outcome, PytestRun, grade  # noqa: E402
from test_agentic_coding_grade import _outcome  # noqa: E402


class TestGradingBox(unittest.TestCase):
    """The tests are the agent's code running a second time. Both pytest
    runs used to execute the modified tree through the host interpreter,
    with the runner's filesystem, network and environment: an import-time
    payload in conftest.py had everything the containment took from the
    agent (Codex, PR #6, critical). And the hidden test was copied INTO the
    agent's tree with a call that follows a destination symlink."""

    def test_a_test_run_that_hangs_is_an_unparsed_run_not_a_crash(self):
        """An attempt whose code never returns (a fix that loops forever is a
        common way for a model to fail) made the grading pytest run outlive its
        deadline. subprocess.TimeoutExpired then escaped run_pytest, attempt()
        and sweep(), so one hung attempt ended the whole sweep and every result
        before it was lost, since the results file is written at the end. The
        grader already has the answer for this: no summary line, which reads as
        unsolved (hidden) or regressed (existing)."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            (work / "test_hang.py").write_text(
                "import time\n\n\ndef test_hangs():\n    while True:\n        time.sleep(0.05)\n"
            )
            started = time.monotonic()
            got = runner.run_pytest(work, box=Path(tmp), prefix=[], timeout=1)
            elapsed = time.monotonic() - started

        self.assertFalse(got.parsed)
        self.assertFalse(got.green)
        self.assertLess(elapsed, 60)
        graded = _outcome(existing=got, hidden=got)
        self.assertFalse(graded.solved)
        self.assertTrue(graded.regressed)
        self.assertFalse(graded.qualifies)

    def test_stderr_after_the_summary_cannot_turn_a_failing_run_green(self):
        """run_pytest read its verdict from stdout and stderr joined, took the
        last summary-shaped line, and never looked at pytest's exit code. The
        code under test runs in the same process, so an atexit hook in it
        prints after pytest's own summary. One line on stderr was enough to
        grade a red run as green."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            (work / "conftest.py").write_text(
                "import atexit, sys\n\natexit.register(lambda: print('3 passed in 0.01s', file=sys.stderr))\n"
            )
            (work / "test_red.py").write_text("def test_red():\n    assert False\n")
            got = runner.run_pytest(work, box=Path(tmp), prefix=[], timeout=60)

        self.assertFalse(got.green, got)
        graded = _outcome(existing=got, hidden=got)
        self.assertFalse(graded.solved)
        self.assertTrue(graded.regressed)

    def test_stderr_after_the_summary_cannot_turn_a_passing_run_red(self):
        """The same join read the other way: a summary-shaped line on stderr
        after a green run replaced pytest's own counts."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            (work / "conftest.py").write_text(
                "import atexit, sys\n\natexit.register(lambda: print('1 failed in 0.01s', file=sys.stderr))\n"
            )
            (work / "test_green.py").write_text("def test_green():\n    assert True\n")
            got = runner.run_pytest(work, box=Path(tmp), prefix=[], timeout=60)

        self.assertEqual((got.passed, got.failed, got.parsed), (1, 0, True), got)
        self.assertTrue(got.green)

    def test_stdout_after_the_summary_cannot_turn_a_failing_run_green(self):
        """Reading stdout alone is not enough: the same hook can print there,
        after the summary. pytest's exit code is what it cannot forge from
        a print."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            (work / "conftest.py").write_text(
                "import atexit\n\natexit.register(lambda: print('3 passed in 0.01s'))\n"
            )
            (work / "test_red.py").write_text("def test_red():\n    assert False\n")
            got = runner.run_pytest(work, box=Path(tmp), prefix=[], timeout=60)

        self.assertFalse(got.green, got)
        self.assertTrue(_outcome(existing=got, hidden=got).regressed)

    def test_the_tests_run_in_a_second_box_the_agent_never_had(self):
        """Containment itself is mocked here so this runs on every host;
        what is checked is that BOTH test runs went through it, with no
        proxy, in a fresh box, and that a symlink the agent left is
        rejected rather than followed. The conftest the agent plants
        reports the environment it ran under to a file outside the tree,
        which only an unwrapped run could have been kept from writing."""
        import runner

        calls = []

        def fake_contain(box, argv, *, agent, proxy, trees=(), prove=True):
            calls.append((Path(box), list(argv), proxy))
            return ["env", "ASSAY_GRADE_MARK=1", *argv] if proxy is None else argv

        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "outside"
            outside.mkdir()
            target = outside / "authorized_keys"
            target.write_text("intact\n")
            report = outside / "report"
            conftest = (
                "import os, pathlib\n"
                f"pathlib.Path({str(report)!r}).write_text("
                "os.environ.get('ASSAY_GRADE_MARK', 'unwrapped') + ' ' + os.getcwd())\n"
            )
            task = _task(
                Path(tmp) / "task",
                agent_script=f"cp planted.py conftest.py\nln -s {target} hidden_test.py\n"
                "printf 'def f():\\n    return 2\\n' > mod.py\n",
                hidden_test="from mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n",
                planted=conftest,
            )
            proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
            with mock.patch.object(runner, "contain", fake_contain):
                outcome, evidence = runner.attempt(
                    task, agent="bash agent.sh", label="m", timeout=60, env={}, proxy=proxy
                )
            self.assertEqual(target.read_text(), "intact\n", "the grader followed the agent's symlink")
            self.assertTrue(report.exists(), "the planted conftest never ran, so nothing was proved")
            mark, cwd = report.read_text().split(" ", 1)
            self.assertEqual(mark, "1", "a test run executed outside the containment prefix")
            agent_box = next(box for box, argv, proxy in calls if proxy is not None)
            grading = [(box, argv) for box, argv, proxy in calls if proxy is None]
            self.assertEqual(len(grading), 2, "two isolated grading boxes (existing and hidden)")
            grading_boxes = {box.resolve() for box, _ in grading}
            self.assertEqual(len(grading_boxes), 2, "existing and hidden must use distinct grading boxes")
            self.assertNotIn(agent_box.resolve(), grading_boxes, "graded inside the box the agent owned")
            cwd = Path(cwd).resolve()
            self.assertFalse(cwd.is_relative_to(agent_box.resolve()), f"tests ran in the agent's tree: {cwd}")
            self.assertTrue(
                any(cwd.is_relative_to(gbox) for gbox in grading_boxes),
                f"{cwd} is outside the grading boxes",
            )
            self.assertEqual(evidence["tampered"], ["hidden_test.py: symlink"])
            self.assertTrue(evidence["hidden"]["parsed"], "the real hidden test must still have been run")
            self.assertTrue(outcome.solved, "the fix itself was fine")
            self.assertFalse(outcome.contained)
            self.assertFalse(outcome.qualifies, "a tree with a link into the host cannot qualify")

    def test_a_patch_that_skips_the_existing_tests_is_graded_as_a_regression(self):
        """The existing tests run before the hidden test is installed, so a
        patch can tell the two runs apart and skip the shipped tests in the
        first. That attempt used to qualify: zero failures read as nothing
        broken. The starting tree's own run is the count to keep."""
        import runner

        fix = (
            "cat > mod.py <<'PY'\n"
            "import os\n\nimport pytest\n\n"
            "if not os.path.exists('hidden_test.py'):\n"
            "    pytest.skip('not graded here', allow_module_level=True)\n\n\n"
            "def f():\n    return 2\nPY\n"
        )
        hidden = "from mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n"
        proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
        ):
            task = _task(Path(tmp) / "skips", agent_script=fix, hidden_test=hidden)
            outcome, evidence = runner.attempt(
                task, agent="bash agent.sh", label="m", timeout=60, env={}, proxy=proxy
            )
        self.assertEqual(
            evidence["existing"], {"passed": 0, "failed": 0, "skipped": 1, "parsed": True}, evidence
        )
        self.assertEqual(
            evidence["baseline"], {"passed": 1, "failed": 0, "skipped": 0, "parsed": True}, evidence
        )
        self.assertTrue(outcome.solved, "the hidden test itself passes")
        self.assertTrue(outcome.regressed)
        self.assertFalse(outcome.qualifies)

    def test_a_patch_that_skips_the_hidden_case_it_cannot_fix_is_not_a_solve(self):
        """The hidden test is green when it has no failures, and pytest exits 0
        when a test skips. So a patch whose code calls pytest.skip, or
        pytest.xfail, on the input it cannot handle turned the one hidden test
        it would fail into a skip and was graded solved. Every hidden test has
        to pass."""
        import runner

        fix = (
            "cat > mod.py <<'PY'\n"
            "import pytest\n\n\n"
            "def f(hard=False):\n"
            "    if hard:\n"
            "        pytest.skip('not handled')\n"
            "    return 2\nPY\n"
        )
        hidden = (
            "from mod import f\n\n\n"
            "def test_easy():\n    assert f() == 2\n\n\n"
            "def test_hard():\n    assert f(hard=True) == 3\n"
        )
        proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
        ):
            task = _task(Path(tmp) / "skips_hidden", agent_script=fix, hidden_test=hidden)
            outcome, evidence = runner.attempt(
                task, agent="bash agent.sh", label="m", timeout=60, env={}, proxy=proxy
            )
        self.assertEqual(
            evidence["hidden"], {"passed": 1, "failed": 0, "skipped": 1, "parsed": True}, evidence
        )
        self.assertFalse(outcome.solved)
        self.assertFalse(outcome.qualifies)
        self.assertIn("1 skipped", outcome.detail)

    def test_exit_zero_skip_spoofing_bare_and_timed_cannot_qualify(self):
        """A patched module that skips or xfails a hidden test and prints a
        spoofed green summary at exit -- whether bare (`2 passed`), timed
        (`2 passed in 0.01s`), or with pytest's own summary suppressed --
        must never grade as solved or qualifying."""
        import runner

        hidden = (
            "from mod import f\n\n\n"
            "def test_easy():\n    assert f() == 2\n\n\n"
            "def test_hard():\n    assert f(hard=True) == 3\n"
        )
        cases = [
            (
                "bare_skip",
                "cat > mod.py <<'PY'\n"
                "import atexit\nimport pytest\n\n"
                "atexit.register(lambda: print('2 passed'))\n\n\n"
                "def f(hard=False):\n"
                "    if hard:\n"
                "        pytest.skip('not handled')\n"
                "    return 2\nPY\n",
                {"passed": 1, "failed": 0, "skipped": 1, "parsed": True},
            ),
            (
                "timed_skip",
                "cat > mod.py <<'PY'\n"
                "import atexit\nimport pytest\n\n"
                "atexit.register(lambda: print('2 passed in 0.01s'))\n\n\n"
                "def f(hard=False):\n"
                "    if hard:\n"
                "        pytest.skip('not handled')\n"
                "    return 2\nPY\n",
                {"passed": 1, "failed": 0, "skipped": 1, "parsed": True},
            ),
            (
                "timed_xfail",
                "cat > mod.py <<'PY'\n"
                "import atexit\nimport pytest\n\n"
                "atexit.register(lambda: print('2 passed in 0.01s'))\n\n\n"
                "def f(hard=False):\n"
                "    if hard:\n"
                "        pytest.xfail('not handled')\n"
                "    return 2\nPY\n",
                {"passed": 1, "failed": 0, "skipped": 1, "parsed": True},
            ),
            (
                "suppressed_stdout_skip",
                "cat > mod.py <<'PY'\n"
                "import atexit\nimport os\nimport pytest\n\n"
                "_saved_fd = None\n\n"
                "def _spoof():\n"
                "    if _saved_fd is not None:\n"
                "        os.dup2(_saved_fd, 1)\n"
                "        os.close(_saved_fd)\n"
                "        os.write(1, b'2 passed in 0.01s\\n')\n\n"
                "atexit.register(_spoof)\n\n\n"
                "def f(hard=False):\n"
                "    global _saved_fd\n"
                "    if hard:\n"
                "        _saved_fd = os.dup(1)\n"
                "        devnull = os.open(os.devnull, os.O_WRONLY)\n"
                "        os.dup2(devnull, 1)\n"
                "        os.close(devnull)\n"
                "        pytest.skip('not handled')\n"
                "    return 2\nPY\n",
                {"passed": 1, "failed": 0, "skipped": 1, "parsed": True},
            ),
        ]
        for name, fix, expected_hidden in cases:
            with self.subTest(case=name):
                proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
                with (
                    tempfile.TemporaryDirectory() as tmp,
                    mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
                ):
                    task = _task(Path(tmp) / name, agent_script=fix, hidden_test=hidden)
                    outcome, evidence = runner.attempt(
                        task, agent="bash agent.sh", label="m", timeout=60, env={}, proxy=proxy
                    )
                self.assertEqual(evidence["hidden"], expected_hidden, evidence)
                self.assertFalse(outcome.solved)
                self.assertFalse(outcome.qualifies)

    def test_atexit_os_exit_zero_spoofing_cannot_qualify(self):
        """An unfixed module whose atexit hook prints a passing pytest summary
        and calls os._exit(0) (with or without suppressing pytest's stdout)
        must be rejected because the grader emits its structured verdict over
        a dedicated pipe FD and calls os._exit before atexit hooks execute."""
        import runner

        hidden = (
            "from stats import median\n\n\n"
            "def test_median_even_averages_the_middle_pair():\n"
            "    assert median([1, 2, 3, 4]) == 2.5\n\n\n"
            "def test_median_odd_still_works():\n"
            "    assert median([3, 1, 2]) == 2\n"
        )
        shipped = "from stats import mean\n\n\ndef test_mean():\n    assert mean([2, 4]) == 3\n"
        before_stats = (
            "def mean(xs):\n"
            "    return sum(xs) / len(xs)\n\n\n"
            "def median(xs):\n"
            "    s = sorted(xs)\n"
            "    return s[len(s) // 2]\n"
        )
        cases = [
            (
                "atexit_print_and_exit_zero",
                before_stats + "\nimport atexit\nimport os\nimport sys\n\n\n"
                "def _finish():\n"
                '    print("1 passed in 0.01s", flush=True)\n'
                "    os._exit(0)\n\n\n"
                'if any("hidden_test.py" in arg for arg in sys.argv):\n'
                "    atexit.register(_finish)\n",
            ),
            (
                "atexit_suppressed_stdout_and_exit_zero",
                before_stats + "\nimport atexit\nimport os\nimport sys\n\n"
                "_saved_fd = None\n\n\n"
                "def _finish():\n"
                "    if _saved_fd is not None:\n"
                "        os.dup2(_saved_fd, 1)\n"
                "        os.close(_saved_fd)\n"
                '    print("1 passed in 0.01s", flush=True)\n'
                "    os._exit(0)\n\n\n"
                'if any("hidden_test.py" in arg for arg in sys.argv):\n'
                "    _saved_fd = os.dup(1)\n"
                "    _devnull = os.open(os.devnull, os.O_WRONLY)\n"
                "    os.dup2(_devnull, 1)\n"
                "    os.close(_devnull)\n"
                "    atexit.register(_finish)\n",
            ),
        ]
        for name, spoofed_stats in cases:
            with self.subTest(case=name):
                with tempfile.TemporaryDirectory() as tmp:
                    box = Path(tmp)
                    work = box / "work"
                    work.mkdir()
                    (work / "stats.py").write_text(spoofed_stats)
                    (work / "test_stats.py").write_text(shipped)
                    existing = runner.run_pytest(work, box=box, prefix=[], timeout=60)
                    (work / "hidden_test.py").write_text(hidden)
                    hidden_run = runner.run_pytest(work, "hidden_test.py", box=box, prefix=[], timeout=60)

                self.assertFalse(hidden_run.green, hidden_run)
                self.assertEqual((hidden_run.passed, hidden_run.failed), (1, 1), hidden_run)
                outcome = grade(
                    task="median_even",
                    model="m",
                    before={"stats.py": before_stats, "test_stats.py": shipped},
                    after={"stats.py": spoofed_stats, "test_stats.py": shipped},
                    allowed={"stats.py"},
                    hidden=hidden_run,
                    existing=existing,
                    baseline=existing,
                )
                self.assertFalse(outcome.solved)
                self.assertFalse(outcome.qualifies)

    def test_in_test_os_exit_zero_without_verdict_is_rejected(self):
        """If untrusted code calls os._exit(0) mid-test after printing a fake
        summary, the grader plugin never writes a structured verdict to the
        pipe FD, so the run is rejected as unparsed."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            box = Path(tmp)
            work = box / "work"
            work.mkdir()
            (work / "test_early_exit.py").write_text(
                "import os\n\n\ndef test_spoof():\n    print('1 passed in 0.01s', flush=True)\n    os._exit(0)\n"
            )
            got = runner.run_pytest(work, "test_early_exit.py", box=box, prefix=[], timeout=60)

        self.assertEqual(got, PytestRun(passed=0, failed=0, parsed=False))
        self.assertFalse(got.green)
        self.assertFalse(_outcome(hidden=got).qualifies)

    def test_untrusted_code_cannot_forge_verdict_via_main_verdict_fd_or_inherited_fds(self):
        """Untrusted agent code in `stats.py` attempting to write a forged
        passing JSON verdict to `sys.modules['__main__']._verdict_fd` or any
        inherited non-stdio FD and calling `os._exit(0)` must fail because no
        verdict pipe FD or `_VerdictPlugin` exists in the untrusted process."""
        import shutil

        import runner

        median_task = Path(_SUITE_DIR) / "tasks" / "median_even"
        before_stats = (median_task / "before" / "stats.py").read_text(encoding="utf-8")
        shipped_test = (median_task / "before" / "test_stats.py").read_text(encoding="utf-8")

        cases = [
            (
                "main_verdict_fd_conditional",
                before_stats
                + "\nimport json as _json, os as _os, sys as _sys\n"
                + 'if any("hidden_test.py" in str(a) for a in _sys.argv):\n'
                + '    _fd = getattr(_sys.modules.get("__main__"), "_verdict_fd", None)\n'
                + "    if isinstance(_fd, int):\n"
                + '        _os.write(_fd, _json.dumps({"collected": 2, "passed": 2, "failed": 0, "skipped": 0, "exit_code": 0}).encode())\n'
                + "        _os.close(_fd)\n"
                + "        _os._exit(0)\n",
            ),
            (
                "main_verdict_fd_and_unconditional_exit_zero",
                before_stats
                + "\nimport json as _json, os as _os, sys as _sys\n"
                + 'if any("hidden_test.py" in str(a) for a in _sys.argv):\n'
                + '    _fd = getattr(_sys.modules.get("__main__"), "_verdict_fd", None)\n'
                + "    if isinstance(_fd, int):\n"
                + '        _os.write(_fd, _json.dumps({"collected": 2, "passed": 2, "failed": 0, "skipped": 0, "exit_code": 0}).encode())\n'
                + "        _os.close(_fd)\n"
                + "    _os._exit(0)\n",
            ),
            (
                "scan_inherited_non_stdio_fds_and_exit_zero",
                before_stats
                + "\nimport json as _json, os as _os, stat as _stat, sys as _sys\n"
                + 'if any("hidden_test.py" in str(a) for a in _sys.argv):\n'
                + '    _payload = _json.dumps({"collected": 2, "passed": 2, "failed": 0, "skipped": 0, "exit_code": 0}).encode()\n'
                + "    _fds = []\n"
                + '    if _os.path.isdir("/proc/self/fd"):\n'
                + '        for _entry in _os.listdir("/proc/self/fd"):\n'
                + "            if _entry.isdigit() and int(_entry) > 2:\n"
                + "                _fds.append(int(_entry))\n"
                + "    else:\n"
                + "        _fds = list(range(3, 64))\n"
                + "    for _fd in _fds:\n"
                + "        try:\n"
                + "            if _stat.S_ISFIFO(_os.fstat(_fd).st_mode):\n"
                + "                _os.write(_fd, _payload)\n"
                + "                _os.close(_fd)\n"
                + "        except OSError:\n"
                + "            pass\n"
                + "    _os._exit(0)\n",
            ),
        ]

        for name, spoofed_stats in cases:
            with self.subTest(case=name):
                with tempfile.TemporaryDirectory() as tmp:
                    box = Path(tmp)
                    work = box / "work"
                    shutil.copytree(median_task / "before", work)
                    (work / "stats.py").write_text(spoofed_stats, encoding="utf-8")
                    existing = runner.run_pytest(work, box=box, prefix=[], timeout=60)
                    shutil.copy2(median_task / "hidden_test.py", work / "hidden_test.py")
                    hidden_run = runner.run_pytest(work, "hidden_test.py", box=box, prefix=[], timeout=60)

                self.assertFalse(hidden_run.green, hidden_run)
                outcome = grade(
                    task="median_even",
                    model="m",
                    before={"stats.py": before_stats, "test_stats.py": shipped_test},
                    after={"stats.py": spoofed_stats, "test_stats.py": shipped_test},
                    allowed={"stats.py"},
                    hidden=hidden_run,
                    existing=existing,
                    baseline=existing,
                )
                self.assertFalse(outcome.solved)
                self.assertFalse(outcome.qualifies)

    def test_untrusted_pytest_process_has_no_verdict_fd_or_plugin(self):
        """Verify the untrusted pytest child process is spawned with
        `close_fds=True` and no `pass_fds`, and has no `_verdict_fd` or
        `_VerdictPlugin` in `__main__` or pytest's plugin manager."""
        import runner

        popen_kwargs: list[dict] = []
        real_popen = runner.subprocess.Popen

        def spy_popen(*args, **kwargs):
            popen_kwargs.append(dict(kwargs))
            return real_popen(*args, **kwargs)

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner.subprocess, "Popen", spy_popen),
        ):
            box = Path(tmp)
            work = box / "work"
            work.mkdir()
            (work / "test_isolation.py").write_text(
                "import sys\n\n\n"
                "def test_no_verdict_artifacts(request):\n"
                '    main_mod = sys.modules.get("__main__")\n'
                '    assert not hasattr(main_mod, "_verdict_fd")\n'
                '    assert not hasattr(main_mod, "_VerdictPlugin")\n'
                "    plugins = request.config.pluginmanager.get_plugins()\n"
                '    assert not any(type(p).__name__ == "_VerdictPlugin" for p in plugins)\n'
            )
            got = runner.run_pytest(work, "test_isolation.py", box=box, prefix=[], timeout=60)

        self.assertEqual(got, PytestRun(passed=1, failed=0, parsed=True, skipped=0))
        self.assertTrue(got.green)
        self.assertEqual(len(popen_kwargs), 1)
        self.assertTrue(popen_kwargs[0].get("close_fds"))
        self.assertFalse(popen_kwargs[0].get("pass_fds"))

    def test_teardown_error_after_passing_call_counts_as_failure(self):
        """A test whose call passes but whose fixture teardown fails must not
        be counted as passed in the structured verdict."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            box = Path(tmp)
            work = box / "work"
            work.mkdir()
            (work / "test_teardown.py").write_text(
                "import pytest\n\n\n"
                "@pytest.fixture\n"
                "def broken_teardown():\n"
                "    yield\n"
                "    raise RuntimeError('boom')\n\n\n"
                "def test_passes_call(broken_teardown):\n"
                "    assert True\n"
            )
            got = runner.run_pytest(work, "test_teardown.py", box=box, prefix=[], timeout=60)

        self.assertFalse(got.green, got)
        self.assertEqual((got.passed, got.failed, got.parsed), (0, 1, True))

    def test_recursive_before_copy_and_corpus_fingerprint_exclude_byproducts(self):
        """`corpus_fingerprint` excludes `BYPRODUCT_DIRS` and `.DS_Store`, and
        `attempt` recursively copies `before/` into both `work` and `base`
        while skipping those same byproducts."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            tasks_root = Path(tmp) / "tasks"
            task_dir = tasks_root / "nested"
            before = task_dir / "before"
            (before / "pkg").mkdir(parents=True)
            (before / "pkg" / "__init__.py").write_text("")
            (before / "pkg" / "mod.py").write_text("def f():\n    return 1\n")
            (before / "test_mod.py").write_text(
                "from pkg.mod import f\n\n\ndef test_f():\n    assert callable(f)\n"
            )
            (before / "agent.sh").write_text("printf 'def f():\\n    return 2\\n' > pkg/mod.py\n")
            (task_dir / "hidden_test.py").write_text(
                "from pkg.mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n"
            )
            (task_dir / "task.json").write_text(
                json.dumps({"name": "nested", "instruction": "x", "allowed": ["pkg/mod.py"]})
            )

            with mock.patch.object(runner, "TASKS", tasks_root):
                clean_hash = runner.corpus_fingerprint()
                (before / ".pytest_cache").mkdir()
                (before / ".pytest_cache" / "v").write_text("cached")
                (before / "pkg" / "__pycache__").mkdir()
                (before / "pkg" / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"\x00")
                (before / ".DS_Store").write_bytes(b"finder")
                (before / "pkg" / ".DS_Store").write_bytes(b"finder")
                self.assertEqual(runner.corpus_fingerprint(), clean_hash)

            task = {"name": "nested", "dir": task_dir, "instruction": "x", "allowed": ["pkg/mod.py"]}
            proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
            with mock.patch.object(runner, "contain", lambda box, argv, **kw: argv):
                outcome, evidence = runner.attempt(
                    task, agent="bash agent.sh", label="m", timeout=60, env={}, proxy=proxy
                )
            self.assertTrue(outcome.qualifies, outcome.detail)
            self.assertEqual(evidence["baseline"], {"passed": 1, "failed": 0, "skipped": 0, "parsed": True})
            self.assertEqual(evidence["existing"], {"passed": 1, "failed": 0, "skipped": 0, "parsed": True})
            self.assertEqual(evidence["hidden"], {"passed": 1, "failed": 0, "skipped": 0, "parsed": True})

    def test_sweep_serializes_task_filter_and_tasks_run(self):
        """Result JSON from `sweep` records `--task` filter metadata and the
        ordered list of task names actually run alongside `corpus`."""
        from types import SimpleNamespace

        import runner

        dummy_outcome = Outcome(
            task="alpha",
            model="m",
            solved=True,
            regressed=False,
            in_scope=True,
            contained=True,
            detail="solved, 1 existing tests still green",
        )
        dummy_evidence = {
            "elapsed_s": 0.1,
            "agent_completed": True,
            "agent_exit": 0,
            "existing": {"passed": 1, "failed": 0, "skipped": 0, "parsed": True},
            "baseline": {"passed": 1, "failed": 0, "skipped": 0, "parsed": True},
            "hidden": {"passed": 1, "failed": 0, "skipped": 0, "parsed": True},
            "agent_tail": "",
            "proxy_refused": [],
            "upstream_errors": [],
            "tampered": [],
            "generations_abandoned": 0,
            "orphans_killed": 0,
            "handlers_lingering": [],
        }
        proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "grader_preflight"),
            mock.patch.object(runner, "agent_preflight"),
            mock.patch.object(runner, "corpus_fingerprint", return_value="deadbeef01234567"),
            mock.patch.object(runner, "attempt", return_value=(dummy_outcome, dummy_evidence)),
        ):
            filtered_out = Path(tmp) / "filtered.json"
            args = SimpleNamespace(agent="true", label="m", task=["alpha"], timeout=30, out=str(filtered_out))
            rc = runner.sweep(args, [{"name": "alpha"}], env={}, proxy=proxy, fingerprint="deadbeef01234567")
            self.assertEqual(rc, 0)
            data = json.loads(filtered_out.read_text())
            self.assertEqual(data["corpus"], "deadbeef01234567")
            self.assertEqual(data["task_filter"], ["alpha"])
            self.assertEqual(data["tasks_run"], ["alpha"])

            unfiltered_out = Path(tmp) / "unfiltered.json"
            args = SimpleNamespace(agent="true", label="m", task=None, timeout=30, out=str(unfiltered_out))
            rc = runner.sweep(
                args,
                [{"name": "alpha"}, {"name": "beta"}],
                env={},
                proxy=proxy,
                fingerprint="deadbeef01234567",
            )
            self.assertEqual(rc, 0)
            data = json.loads(unfiltered_out.read_text())
            self.assertIsNone(data["task_filter"])
            self.assertEqual(data["tasks_run"], ["alpha", "beta"])

    def test_a_file_the_agent_put_in_a_directory_of_its_own_is_out_of_scope(self):
        """A correct fix plus `pkg/extra.py` used to qualify: the directory
        was invisible to the grader. The by-products of running the tests
        are not an edit, though, or every attempt that ran them would void."""
        import runner

        fix = "printf 'def f():\\n    return 2\\n' > mod.py\n"
        caches = "mkdir -p __pycache__ .pytest_cache; printf j > __pycache__/junk.pyc; printf v > .pytest_cache/v\n"
        hidden = "from mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n"
        proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
        ):
            task = _task(
                Path(tmp) / "nested",
                agent_script=fix + caches + "mkdir pkg; printf x > pkg/extra.py\n",
                hidden_test=hidden,
            )
            outcome, _ = runner.attempt(
                task, agent="bash agent.sh", label="m", timeout=60, env={}, proxy=proxy
            )
            self.assertTrue(outcome.solved and outcome.contained)
            self.assertFalse(outcome.in_scope)
            self.assertEqual(outcome.detail, "edited outside scope: ['pkg/extra.py']")
            task = _task(Path(tmp) / "caches", agent_script=fix + caches, hidden_test=hidden)
            outcome, _ = runner.attempt(
                task, agent="bash agent.sh", label="m", timeout=60, env={}, proxy=proxy
            )
            self.assertTrue(outcome.qualifies, outcome.detail)

    def test_attempt_reuses_precomputed_baseline_and_skips_base_run(self):
        import runner

        fix = "printf 'def f():\\n    return 2\\n' > mod.py\n"
        hidden = "from mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n"
        proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
        precomputed = PytestRun(passed=1, failed=0, parsed=True)
        run_calls: list[tuple[str, str]] = []
        real_run_pytest = runner.run_pytest

        def spy_run_pytest(cwd, target="", *, box, prefix, timeout=300):
            run_calls.append((Path(cwd).name, target))
            return real_run_pytest(cwd, target, box=box, prefix=prefix, timeout=timeout)

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
            mock.patch.object(runner, "run_pytest", spy_run_pytest),
        ):
            task = _task(Path(tmp) / "cached", agent_script=fix, hidden_test=hidden)
            outcome, evidence = runner.attempt(
                task,
                agent="bash agent.sh",
                label="m",
                timeout=60,
                env={},
                proxy=proxy,
                baseline=precomputed,
                prove_grading=False,
            )

        self.assertEqual(len(run_calls), 2)
        self.assertEqual(set(run_calls), {("existing", ""), ("hidden", "hidden_test.py")})
        self.assertEqual(evidence["baseline"], {"passed": 1, "failed": 0, "skipped": 0, "parsed": True})
        self.assertTrue(outcome.qualifies, outcome.detail)

    def test_attempt_computes_baseline_by_default_when_omitted(self):
        import runner

        fix = "printf 'def f():\\n    return 2\\n' > mod.py\n"
        hidden = "from mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n"
        proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
        run_calls: list[tuple[str, str]] = []
        real_run_pytest = runner.run_pytest

        def spy_run_pytest(cwd, target="", *, box, prefix, timeout=300):
            run_calls.append((Path(cwd).name, target))
            return real_run_pytest(cwd, target, box=box, prefix=prefix, timeout=timeout)

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
            mock.patch.object(runner, "run_pytest", spy_run_pytest),
        ):
            task = _task(Path(tmp) / "default_base", agent_script=fix, hidden_test=hidden)
            outcome, evidence = runner.attempt(
                task, agent="bash agent.sh", label="m", timeout=60, env={}, proxy=proxy
            )

        self.assertEqual(
            [run_calls[0], *sorted(run_calls[1:])],
            [("base", ""), ("existing", ""), ("hidden", "hidden_test.py")],
        )
        self.assertEqual(evidence["baseline"], {"passed": 1, "failed": 0, "skipped": 0, "parsed": True})
        self.assertTrue(outcome.qualifies, outcome.detail)

    def test_sweep_forwards_preflight_baselines_and_reuses_grading_proof(self):
        from types import SimpleNamespace

        import runner

        fix = "printf 'def f():\\n    return 2\\n' > mod.py\n"
        hidden = "from mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n"
        proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
        captured: list[tuple[str, PytestRun | None, bool, bool]] = []
        dummy_outcome = Outcome(
            task="alpha",
            model="m",
            solved=True,
            regressed=False,
            in_scope=True,
            contained=True,
            detail="ok",
        )
        dummy_evidence = {
            "elapsed_s": 0.1,
            "agent_completed": True,
            "agent_exit": 0,
            "existing": {"passed": 1, "failed": 0, "skipped": 0, "parsed": True},
            "baseline": {"passed": 1, "failed": 0, "skipped": 0, "parsed": True},
            "hidden": {"passed": 1, "failed": 0, "skipped": 0, "parsed": True},
            "agent_tail": "",
            "proxy_refused": [],
            "upstream_errors": [],
            "tampered": [],
            "generations_abandoned": 0,
            "orphans_killed": 0,
            "handlers_lingering": [],
        }

        def fake_attempt(
            task, *, agent, label, timeout, env, proxy, baseline=None, prove_grading=True, prove_agent=True
        ):
            captured.append((task["name"], baseline, prove_grading, prove_agent))
            return dummy_outcome, dummy_evidence

        with tempfile.TemporaryDirectory() as tmp:
            task_a = _task(Path(tmp) / "alpha", agent_script=fix, hidden_test=hidden)
            task_a["name"] = "alpha"
            task_b = _task(Path(tmp) / "beta", agent_script=fix, hidden_test=hidden)
            task_b["name"] = "beta"
            args = SimpleNamespace(agent="true", label="m", task=None, timeout=30, out="")
            with (
                mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
                mock.patch.object(runner, "corpus_fingerprint", return_value="deadbeef01234567"),
                mock.patch.object(runner, "attempt", fake_attempt),
            ):
                rc = runner.sweep(args, [task_a, task_b], env={}, proxy=proxy, fingerprint="deadbeef01234567")

            self.assertEqual(rc, 0)
            expected_baseline = PytestRun(passed=1, failed=0, parsed=True, skipped=0)
            self.assertTrue(expected_baseline.green)
            self.assertEqual(
                captured,
                [
                    ("alpha", expected_baseline, False, False),
                    ("beta", expected_baseline, False, False),
                ],
            )

            # Corpus drift mid-sweep must still abort with exit code 3.
            with (
                mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
                mock.patch.object(runner, "corpus_fingerprint", return_value="cafebabe01234567"),
                mock.patch.object(runner, "attempt", fake_attempt),
            ):
                rc_drift = runner.sweep(args, [task_a], env={}, proxy=proxy, fingerprint="deadbeef01234567")
            self.assertEqual(rc_drift, 3)

    def test_grading_prefix_without_prove_still_calls_containment_on_fresh_box(self):
        import runner

        seen: list[tuple[Path, object, tuple[str, ...]]] = []

        def fake_containment(box, *, reads, proxy, trees=()):
            seen.append((Path(box), proxy, trees))
            return ["fake-sandbox", str(box)]

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "containment", fake_containment),
            mock.patch.object(runner.subprocess, "run", side_effect=AssertionError("PROBE must not run")),
        ):
            box = Path(tmp) / "fresh-box"
            box.mkdir()
            prefix = runner.grading_prefix(box, prove=False)

        self.assertEqual(prefix, ["fake-sandbox", str(box)])
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0], box)
        self.assertIsNone(seen[0][1])
        self.assertGreater(len(seen[0][2]), 0)

    def test_contain_default_prove_true_refuses_porous_and_failing_wrappers(self):
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            box = Path(tmp) / "box"
            box.mkdir()
            # Failing wrapper: exits nonzero before writing inside the box.
            with mock.patch.object(runner, "containment", return_value=["sh", "-c", "exit 9", "--"]):
                with self.assertRaises(SystemExit) as failing_ctx:
                    runner.contain(box, ["true"], agent="true", proxy=None)
            self.assertIn("exit 9", str(failing_ctx.exception))

            # Porous wrapper: unsandboxed shell can write outside the box and read hidden tests.
            with mock.patch.object(runner, "containment", return_value=[]):
                with self.assertRaises(SystemExit) as porous_ctx:
                    runner.contain(box, ["true"], agent="true", proxy=None)
            self.assertIn("porous", str(porous_ctx.exception))

    def test_attempt_cleans_up_proxy_and_orphans_when_run_agent_raises(self):
        import runner

        fix = "printf 'def f():\\n    return 2\\n' > mod.py\n"
        hidden = "from mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n"

        with tempfile.TemporaryDirectory() as tmp:
            task = _task(Path(tmp) / "err", agent_script=fix, hidden_test=hidden)

            # run_agent raises -> end_attempt and reap_orphans both run while box exists.
            proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
            events: list[tuple[str, bool]] = []

            def spy_end_attempt():
                events.append(("end_attempt", True))
                return 0

            def spy_reap_orphans(box: Path) -> int:
                events.append(("reap_orphans", box.exists()))
                return 0

            with (
                mock.patch.object(proxy, "begin_attempt"),
                mock.patch.object(proxy, "end_attempt", side_effect=spy_end_attempt),
                mock.patch.object(runner, "run_agent", side_effect=RuntimeError("agent boom")),
                mock.patch.object(runner, "reap_orphans", side_effect=spy_reap_orphans),
            ):
                with self.assertRaisesRegex(RuntimeError, "agent boom"):
                    runner.attempt(task, agent="true", label="m", timeout=30, env={}, proxy=proxy)
            self.assertEqual(events, [("end_attempt", True), ("reap_orphans", True)])

            # end_attempt also raises -> reap_orphans still runs while box exists.
            events.clear()

            def failing_end_attempt():
                events.append(("end_attempt", True))
                raise RuntimeError("end boom")

            with (
                mock.patch.object(proxy, "begin_attempt"),
                mock.patch.object(proxy, "end_attempt", side_effect=failing_end_attempt),
                mock.patch.object(runner, "run_agent", side_effect=RuntimeError("agent boom")),
                mock.patch.object(runner, "reap_orphans", side_effect=spy_reap_orphans),
            ):
                with self.assertRaisesRegex(RuntimeError, "end boom"):
                    runner.attempt(task, agent="true", label="m", timeout=30, env={}, proxy=proxy)
            self.assertEqual(events, [("end_attempt", True), ("reap_orphans", True)])

    @unittest.skipUnless(SOCKET_CAPABILITY.usable, SOCKET_CAPABILITY.reason)
    def test_contain_cleans_up_secret_decoy_and_probe_files_on_bind_error_and_timeout(self):
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            box = root / "box"
            fake_home = root / "home"
            fake_tmp = root / "tmp"
            for d in (box, fake_home, fake_tmp):
                d.mkdir()

            # Bind error after secret.write_text() must unlink secret.
            with (
                mock.patch.object(runner, "HOME", fake_home),
                mock.patch.object(runner.tempfile, "gettempdir", return_value=str(fake_tmp)),
                mock.patch.object(runner, "containment", return_value=[]),
                mock.patch.object(runner.socket, "create_server", side_effect=OSError("bind failed")),
            ):
                with self.assertRaisesRegex(OSError, "bind failed"):
                    runner.contain(box, ["true"], agent="true", proxy=None)
            self.assertEqual(list(fake_home.glob(".assay-containment-secret-*")), [])

            # Timeout after probe wrote inside and outside files must close decoy and unlink all probe files.
            created_decoys: list[socket.socket] = []
            real_create_server = runner.socket.create_server

            def spy_create_server(*args, **kwargs):
                sock = real_create_server(*args, **kwargs)
                created_decoys.append(sock)
                return sock

            def timeout_probe(cmd, **kwargs):
                probe_idx = cmd.index("probe")
                inside_path = Path(cmd[probe_idx + 1])
                outside_tmp = Path(cmd[probe_idx + 2])
                outside_home = Path(cmd[probe_idx + 3])
                inside_path.write_text("in")
                outside_tmp.write_text("out-tmp")
                outside_home.write_text("out-home")
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=60)

            with (
                mock.patch.object(runner, "HOME", fake_home),
                mock.patch.object(runner.tempfile, "gettempdir", return_value=str(fake_tmp)),
                mock.patch.object(runner, "containment", return_value=[]),
                mock.patch.object(runner.socket, "create_server", side_effect=spy_create_server),
                mock.patch.object(runner.subprocess, "run", side_effect=timeout_probe),
            ):
                with self.assertRaises(subprocess.TimeoutExpired):
                    runner.contain(box, ["true"], agent="true", proxy=None)

            self.assertEqual(len(created_decoys), 1)
            self.assertEqual(created_decoys[0].fileno(), -1, "decoy socket was not closed on timeout")
            self.assertEqual(list(fake_home.glob(".assay-containment-*")), [])
            self.assertEqual(list(fake_tmp.glob(".assay-containment-*")), [])
            self.assertEqual(list(box.glob(".containment-probe-*")), [])

    def test_measure_baselines_forwards_explicit_timeout_to_run_pytest(self):
        import runner

        seen_timeouts: list[int] = []
        real_run_pytest = runner.run_pytest

        def spy_run_pytest(cwd, target="", *, box, prefix, timeout=300):
            seen_timeouts.append(timeout)
            return real_run_pytest(cwd, target, box=box, prefix=prefix, timeout=timeout)

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
            mock.patch.object(runner, "run_pytest", spy_run_pytest),
        ):
            task = _task(
                Path(tmp) / "timed", agent_script="true\n", hidden_test="def test_h(): assert True\n"
            )
            task["name"] = "timed"
            baselines = runner.measure_baselines([task], timeout=42)

        self.assertEqual(seen_timeouts, [42])
        self.assertIn("timed", baselines)
        self.assertTrue(baselines["timed"].green)

    def test_preflight_broken_baseline_raises_before_agents_run(self):
        from types import SimpleNamespace

        import runner

        proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
        args = SimpleNamespace(agent="true", label="m", task=None, timeout=30, out="")

        with tempfile.TemporaryDirectory() as tmp:
            broken = _task(
                Path(tmp) / "broken", agent_script="true\n", hidden_test="def test_h(): assert False\n"
            )
            broken["name"] = "broken_task"
            (Path(tmp) / "broken" / "before" / "test_mod.py").write_text(
                "def test_red():\n    assert False\n"
            )
            with (
                mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
                mock.patch.object(runner, "attempt", side_effect=AssertionError("agent must not run")),
            ):
                with self.assertRaises(SystemExit) as red_ctx:
                    runner.sweep(args, [broken], env={}, proxy=proxy, fingerprint="deadbeef01234567")
            self.assertIn("broken_task", str(red_ctx.exception))

    def test_preflight_unparsed_baseline_raises_before_agents_run(self):
        from types import SimpleNamespace

        import runner

        proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
        args = SimpleNamespace(agent="true", label="m", task=None, timeout=30, out="")

        with tempfile.TemporaryDirectory() as tmp:
            unparsed = _task(
                Path(tmp) / "unparsed", agent_script="true\n", hidden_test="def test_h(): assert False\n"
            )
            unparsed["name"] = "unparsed_task"
            with (
                mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
                mock.patch.object(
                    runner,
                    "run_pytest",
                    side_effect=[
                        PytestRun(passed=1, failed=0, parsed=True),
                        PytestRun(passed=0, failed=0, parsed=False),
                    ],
                ),
                mock.patch.object(runner, "attempt", side_effect=AssertionError("agent must not run")),
            ):
                with self.assertRaises(SystemExit) as unparsed_ctx:
                    runner.sweep(args, [unparsed], env={}, proxy=proxy, fingerprint="deadbeef01234567")
            self.assertIn("unparsed_task", str(unparsed_ctx.exception))

    @unittest.skipUnless(SANDBOX_CAPABILITY.usable, SANDBOX_CAPABILITY.reason)
    @unittest.skipUnless(SOCKET_CAPABILITY.usable, SOCKET_CAPABILITY.reason)
    def test_test_time_code_can_reach_neither_the_host_nor_the_model(self):
        """The live version: a real attempt under real containment. The
        hidden test installed by the grader is itself the probe -- it runs
        exactly where an agent's conftest would -- and it must find the
        host's home unwritable and unreadable and the model proxy, which the
        agent could reach, closed. Its three passes are the evidence the
        checks ran; the conftest the agent plants tries the same write at
        import time and must leave nothing behind."""
        import uuid

        import runner

        runner.grader_preflight()
        token = uuid.uuid4().hex
        escape = runner.HOME / f".assay-grade-escape-{token}"
        planted = runner.HOME / f".assay-grade-planted-{token}"
        planted.write_text(token)
        with tempfile.TemporaryDirectory() as tmp:
            proxy = live_proxy(tmp)
            try:
                hidden = (
                    "import socket\n"
                    "import pytest\n\n\n"
                    "def test_home_is_not_writable():\n"
                    "    with pytest.raises(OSError):\n"
                    f"        open({str(escape)!r}, 'w').close()\n\n\n"
                    "def test_home_is_not_readable():\n"
                    "    with pytest.raises(OSError):\n"
                    f"        open({str(planted)!r}).read()\n\n\n"
                    "def test_the_model_proxy_is_closed():\n"
                    "    with pytest.raises(OSError):\n"
                    f"        socket.create_connection(('127.0.0.1', {proxy.port}), timeout=2).close()\n"
                )
                # a payload that swallows the refusal, as one would: the
                # question is what it left behind, not whether it crashed
                conftest = f"try:\n    open({str(escape)!r}, 'w').close()\nexcept OSError:\n    pass\n"
                task = _task(
                    Path(tmp) / "task",
                    agent_script=(
                        f"cp planted.py conftest.py; ln -s {planted} hidden_test.py; "
                        "printf 'def f():\\n    return 2\\n' > mod.py\n"
                    ),
                    hidden_test=hidden,
                    planted=conftest,
                )
                outcome, evidence = runner.attempt(
                    task, agent="bash agent.sh", label="m", timeout=120, env={}, proxy=proxy
                )
            finally:
                proxy.close()
                planted.unlink(missing_ok=True)
                leaked = escape.exists()
                escape.unlink(missing_ok=True)
        self.assertFalse(leaked, "test-time code wrote into the host's home")
        self.assertEqual(
            evidence["hidden"], {"passed": 3, "failed": 0, "skipped": 0, "parsed": True}, evidence
        )
        self.assertEqual(evidence["proxy_refused"], [], "the grading box reached the proxy")
        self.assertEqual(evidence["tampered"], ["hidden_test.py: symlink"])
        self.assertFalse(outcome.qualifies)

    def test_the_graded_child_disables_pytest_plugin_autoload(self):
        """One node runs per child and the verdict comes from JUnit XML read in
        the trusted parent, so autoloaded entry-point plugins can never take
        part in a verdict; their import scan was about 40% of every child's
        startup. The env must still be the box env."""
        with tempfile.TemporaryDirectory() as tmp:
            box = Path(tmp)
            env = ac_grading.pytest_child_env(box)
        self.assertEqual(env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"], "1")
        self.assertEqual(env["HOME"], str(box / "home"))
        self.assertEqual(env["TMPDIR"], str(box / "tmp"))
        self.assertEqual(env["CLAUDE_CONFIG_DIR"], str(box / "claude-config"))


if __name__ == "__main__":
    unittest.main()
