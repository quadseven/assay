"""Integration tests for suites/agentic_coding/runner.py parallel sweep and resume."""

from __future__ import annotations

import json
import sys
import tempfile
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

from _agentic_coding_helpers import _task  # noqa: E402
from grade import Outcome, PytestRun  # noqa: E402


def _dummy_outcome_and_evidence(task_name: str, *, model: str = "m", refused: list[str] | None = None):
    outcome = Outcome(
        task=task_name,
        model=model,
        solved=True,
        regressed=False,
        in_scope=True,
        contained=not refused,
        detail="ok",
    )
    evidence = {
        "elapsed_s": 0.1,
        "agent_completed": True,
        "agent_exit": 0,
        "existing": {"passed": 1, "failed": 0, "skipped": 0, "parsed": True},
        "baseline": {"passed": 1, "failed": 0, "skipped": 0, "parsed": True},
        "hidden": {"passed": 1, "failed": 0, "skipped": 0, "parsed": True},
        "agent_tail": "",
        "proxy_refused": list(refused or []),
        "upstream_errors": [],
        "tampered": [],
        "generations_abandoned": 0,
        "orphans_killed": 0,
        "handlers_lingering": [],
    }
    return outcome, evidence


class TestParallelWorkerSweepAndResume(unittest.TestCase):
    def test_main_rejects_invalid_workers_and_resume_without_out(self):
        import io

        import runner

        base_argv = [
            "runner.py",
            "--agent",
            "true",
            "--label",
            "m",
            "--endpoint",
            "127.0.0.1:11434",
            "--env",
            "H={endpoint_host}",
            "--env",
            "P={endpoint_port}",
        ]
        err = io.StringIO()
        with (
            mock.patch.object(sys, "argv", [*base_argv, "--workers", "0"]),
            mock.patch.object(sys, "stderr", err),
        ):
            self.assertEqual(runner.main(), 2)
        self.assertIn("--workers", err.getvalue())

        err = io.StringIO()
        with (
            mock.patch.object(sys, "argv", [*base_argv, "--resume"]),
            mock.patch.object(sys, "stderr", err),
        ):
            self.assertEqual(runner.main(), 2)
        self.assertIn("--resume requires --out", err.getvalue())

    def _assert_parallel_workers_order(self, order: list[str]) -> None:
        import threading
        from types import SimpleNamespace

        import runner

        cond_lock = threading.Lock()
        cond = threading.Condition(cond_lock)
        in_flight: dict[str, runner.ModelProxy] = {}
        concurrent_pair: list[tuple[str, runner.ModelProxy]] = []
        overlap_observed = False
        seen_proxies: dict[str, runner.ModelProxy] = {}
        created_proxies: list[runner.ModelProxy] = []

        def make_proxy(worker_id: int) -> runner.ModelProxy:
            p = runner.ModelProxy("127.0.0.1", 1, model="wire-m")
            p.socket_path = f"/nonexistent/worker-{worker_id}.sock"
            created_proxies.append(p)
            return p

        def _overlap_ready() -> bool:
            self.assertFalse(cond_lock.acquire(blocking=False))
            return overlap_observed

        def fake_attempt(
            task, *, agent, label, timeout, env, proxy, baseline=None, prove_grading=True, prove_agent=True
        ):
            nonlocal overlap_observed
            name = task["name"]
            with cond:
                self.assertFalse(cond_lock.acquire(blocking=False))
                seen_proxies[name] = proxy
                in_flight[name] = proxy
                if len(in_flight) >= 2 and not overlap_observed:
                    self.assertFalse(cond_lock.acquire(blocking=False))
                    overlap_observed = True
                    concurrent_pair[:] = list(in_flight.items())
                    cond.notify_all()
                elif not overlap_observed:
                    cond.wait_for(_overlap_ready, timeout=5)
            try:
                refused_before = len(proxy.refused)
                if name == "alpha":
                    proxy.refused.append("GET /api/delete")
                return _dummy_outcome_and_evidence(
                    name, model=label, refused=list(proxy.refused[refused_before:])
                )
            finally:
                with cond:
                    self.assertFalse(cond_lock.acquire(blocking=False))
                    in_flight.pop(name, None)

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "grader_preflight", return_value={}),
            mock.patch.object(runner, "agent_preflight"),
            mock.patch.object(runner, "corpus_fingerprint", return_value="deadbeef01234567"),
            mock.patch.object(runner, "attempt", fake_attempt),
        ):
            out = Path(tmp) / "parallel.json"
            args = SimpleNamespace(
                agent="true",
                label="m",
                endpoint_model="wire-m",
                task=None,
                timeout=30,
                workers=2,
                resume=False,
                out=str(out),
            )
            tasks = [{"name": name} for name in order]
            rc = runner.sweep(
                args, tasks, env={}, proxy=None, fingerprint="deadbeef01234567", proxy_factory=make_proxy
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(created_proxies), 2)
            self.assertTrue(overlap_observed, "expected two workers to execute tasks concurrently")
            self.assertEqual(len(concurrent_pair), 2)
            (_, p1), (_, p2) = concurrent_pair
            self.assertIsNot(p1, p2)
            self.assertNotEqual(p1.socket_path, p2.socket_path)
            self.assertEqual(set(seen_proxies.keys()), set(order))
            data = json.loads(out.read_text())
            self.assertEqual(data["tasks_run"], order)
            self.assertEqual([r["task"] for r in data["results"]], order)
            for result in data["results"]:
                expected_refused = ["GET /api/delete"] if result["task"] == "alpha" else []
                self.assertEqual(result["proxy_refused"], expected_refused)

    def test_parallel_workers_isolate_proxies_and_preserve_canonical_order(self):
        for order in (["alpha", "beta", "gamma"], ["gamma", "alpha", "beta"]):
            with self.subTest(order=order):
                self._assert_parallel_workers_order(order)

    def test_agent_preflight_proves_once_and_attempts_still_call_containment_when_prove_agent_false(self):
        from types import SimpleNamespace

        import runner

        contain_calls: list[tuple[Path, bool]] = []

        def spy_contain(box, argv, *, agent, proxy, trees=(), prove=True):
            contain_calls.append((Path(box), prove))
            return argv

        containment_boxes: list[Path] = []

        def fake_containment(box, *, reads, proxy, trees=()):
            containment_boxes.append(Path(box))
            return []

        fix = "printf 'def f():\\n    return 2\\n' > mod.py\n"
        hidden = "from mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n"
        proxy = runner.ModelProxy("127.0.0.1", 1, model="m")

        with tempfile.TemporaryDirectory() as tmp:
            task_a = _task(Path(tmp) / "alpha", agent_script=fix, hidden_test=hidden)
            task_a["name"] = "alpha"
            task_b = _task(Path(tmp) / "beta", agent_script=fix, hidden_test=hidden)
            task_b["name"] = "beta"
            args = SimpleNamespace(
                agent="bash agent.sh", label="m", task=None, timeout=30, workers=1, resume=False, out=""
            )
            with (
                mock.patch.object(runner, "contain", spy_contain),
                mock.patch.object(runner, "corpus_fingerprint", return_value="deadbeef01234567"),
            ):
                rc = runner.sweep(args, [task_a, task_b], env={}, proxy=proxy, fingerprint="deadbeef01234567")
            self.assertEqual(rc, 0)
            # Calls: grader_preflight (prove=True), agent_preflight (prove=True),
            # then per task: run_agent (prove=False) + existing grading_prefix (prove=False)
            # + hidden grading_prefix (prove=False).
            proved = [prove for _, prove in contain_calls]
            self.assertEqual(proved.count(True), 2)
            self.assertEqual(proved.count(False), 6)

            # Direct run_agent with prove_agent=False still calls containment() on the fresh box
            # without running the PROBE subprocess.
            box = Path(tmp) / "direct-box"
            box.mkdir()
            with (
                mock.patch.object(runner, "containment", fake_containment),
                mock.patch.object(runner.subprocess, "run", side_effect=AssertionError("PROBE must not run")),
            ):
                rc_agent, _ = runner.run_agent(
                    "true", box, "x", timeout=30, env={}, box=box, proxy=proxy, prove_agent=False
                )
            self.assertEqual(rc_agent, 0)
            self.assertEqual(containment_boxes, [box.resolve()])

            # Direct attempt() defaults to prove_agent=True and prove_grading=True
            # (existing box proves; sibling hidden box reuses the proof with prove=False).
            contain_calls.clear()
            with mock.patch.object(runner, "contain", spy_contain):
                outcome, _ = runner.attempt(
                    task_a, agent="bash agent.sh", label="m", timeout=30, env={}, proxy=proxy
                )
            self.assertTrue(outcome.qualifies)
            self.assertEqual([prove for _, prove in contain_calls], [True, True, False])

    def test_parallel_isolated_grading_hides_hidden_test_from_existing_dir(self):
        import threading

        import runner

        fix = "printf 'def f():\\n    return 2\\n' > mod.py\n"
        hidden = "from mod import f\n\n\ndef test_fixed():\n    assert f() == 2\n"
        proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
        entered = {"existing": threading.Event(), "hidden": threading.Event()}
        both_concurrent = {"existing": False, "hidden": False}
        observed: dict[str, tuple[str, bool]] = {}
        obs_lock = threading.Lock()
        real_run_pytest = runner.run_pytest

        def spy_run_pytest(cwd, target="", *, box, prefix, timeout=300):
            cwd_path = Path(cwd)
            name = cwd_path.name
            if name in entered:
                other = "hidden" if name == "existing" else "existing"
                entered[name].set()
                concurrent = entered[other].wait(timeout=5)
                with obs_lock:
                    both_concurrent[name] = concurrent
                    observed[name] = (target, (cwd_path / "hidden_test.py").exists())
            return real_run_pytest(cwd, target, box=box, prefix=prefix, timeout=timeout)

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
            mock.patch.object(runner, "run_pytest", spy_run_pytest),
        ):
            task = _task(Path(tmp) / "iso", agent_script=fix, hidden_test=hidden)
            outcome, evidence = runner.attempt(
                task,
                agent="bash agent.sh",
                label="m",
                timeout=60,
                env={},
                proxy=proxy,
                baseline=PytestRun(passed=1, failed=0, parsed=True),
                prove_grading=False,
                prove_agent=False,
            )

        self.assertTrue(outcome.qualifies, outcome.detail)
        self.assertTrue(both_concurrent["existing"])
        self.assertTrue(both_concurrent["hidden"])
        self.assertEqual(observed["existing"], ("", False))
        self.assertEqual(observed["hidden"], ("hidden_test.py", True))
        self.assertEqual(evidence["existing"]["passed"], 1)
        self.assertEqual(evidence["hidden"]["passed"], 1)

    def test_parallel_grading_uses_distinct_boxes_and_avoids_tmp_home_collisions(self):
        import threading

        import runner

        fix = "printf 'def f():\\n    return 2\\n' > mod.py\n"
        existing_test = (
            "import os, time\n"
            "from pathlib import Path\n"
            "from mod import f\n\n"
            "def test_no_collision():\n"
            "    assert callable(f)\n"
            "    tmp_file = Path(os.environ['TMPDIR']) / 'shared.txt'\n"
            "    home_file = Path(os.environ['HOME']) / 'shared.txt'\n"
            "    for _ in range(5):\n"
            "        tmp_file.write_text('existing')\n"
            "        home_file.write_text('existing')\n"
            "        time.sleep(0.02)\n"
            "        assert tmp_file.read_text() == 'existing'\n"
            "        assert home_file.read_text() == 'existing'\n"
            "    assert os.environ['SANDBOX_BOX'] == str(Path(os.environ['TMPDIR']).resolve().parent)\n"
        )
        hidden_test = (
            "import os, time\n"
            "from pathlib import Path\n"
            "from mod import f\n\n"
            "def test_fixed_no_collision():\n"
            "    assert f() == 2\n"
            "    tmp_file = Path(os.environ['TMPDIR']) / 'shared.txt'\n"
            "    home_file = Path(os.environ['HOME']) / 'shared.txt'\n"
            "    for _ in range(5):\n"
            "        tmp_file.write_text('hidden')\n"
            "        home_file.write_text('hidden')\n"
            "        time.sleep(0.02)\n"
            "        assert tmp_file.read_text() == 'hidden'\n"
            "        assert home_file.read_text() == 'hidden'\n"
            "    assert os.environ['SANDBOX_BOX'] == str(Path(os.environ['TMPDIR']).resolve().parent)\n"
        )
        proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
        entered = {"existing": threading.Event(), "hidden": threading.Event()}
        both_concurrent = {"existing": False, "hidden": False}
        observed: dict[str, tuple[Path, Path, list[str]]] = {}
        obs_lock = threading.Lock()
        real_run_pytest = runner.run_pytest

        def spy_contain(box, argv, **kw):
            return ["env", f"SANDBOX_BOX={Path(box).resolve()}", *argv]

        def spy_run_pytest(cwd, target="", *, box, prefix, timeout=300):
            cwd_path = Path(cwd)
            name = cwd_path.name
            if name in entered:
                other = "hidden" if name == "existing" else "existing"
                entered[name].set()
                concurrent = entered[other].wait(timeout=5)
                with obs_lock:
                    both_concurrent[name] = concurrent
                    observed[name] = (cwd_path.resolve(), Path(box).resolve(), list(prefix))
            return real_run_pytest(cwd, target, box=box, prefix=prefix, timeout=timeout)

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "contain", spy_contain),
            mock.patch.object(runner, "run_pytest", spy_run_pytest),
        ):
            task = _task(Path(tmp) / "iso_boxes", agent_script=fix, hidden_test=hidden_test)
            (task["dir"] / "before" / "test_mod.py").write_text(existing_test)
            outcome, evidence = runner.attempt(
                task,
                agent="bash agent.sh",
                label="m",
                timeout=60,
                env={},
                proxy=proxy,
                baseline=PytestRun(passed=1, failed=0, parsed=True),
                prove_grading=False,
                prove_agent=False,
            )

        self.assertTrue(outcome.qualifies, outcome.detail)
        self.assertTrue(both_concurrent["existing"])
        self.assertTrue(both_concurrent["hidden"])
        self.assertEqual(evidence["existing"]["passed"], 1)
        self.assertEqual(evidence["hidden"]["passed"], 1)
        ex_cwd, ex_box, ex_prefix = observed["existing"]
        hi_cwd, hi_box, hi_prefix = observed["hidden"]
        self.assertNotEqual(ex_box, hi_box)
        self.assertEqual(ex_cwd.parent, ex_box)
        self.assertEqual(hi_cwd.parent, hi_box)
        self.assertNotEqual(ex_prefix, hi_prefix)
        ex_env = runner.child_env(ex_box, {}, port=None)
        hi_env = runner.child_env(hi_box, {}, port=None)
        self.assertNotEqual(ex_env["HOME"], hi_env["HOME"])
        self.assertNotEqual(ex_env["TMPDIR"], hi_env["TMPDIR"])

    def test_incremental_checkpoint_and_resume_skips_completed_tasks(self):
        from types import SimpleNamespace

        import runner

        proxy = runner.ModelProxy("127.0.0.1", 1, model="wire-m")
        attempted_run1: list[str] = []
        attempted_run2: list[str] = []

        def fake_attempt_interrupted(
            task, *, agent, label, timeout, env, proxy, baseline=None, prove_grading=True, prove_agent=True
        ):
            if task["name"] == "beta":
                raise KeyboardInterrupt("simulated ctrl-c")
            attempted_run1.append(task["name"])
            return _dummy_outcome_and_evidence(task["name"], model=label)

        def fake_attempt_resumed(
            task, *, agent, label, timeout, env, proxy, baseline=None, prove_grading=True, prove_agent=True
        ):
            attempted_run2.append(task["name"])
            return _dummy_outcome_and_evidence(task["name"], model=label)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sweep.json"
            tasks = [{"name": "alpha"}, {"name": "beta"}, {"name": "gamma"}]
            args = SimpleNamespace(
                agent="true",
                label="m",
                endpoint_model="wire-m",
                task=None,
                timeout=30,
                workers=1,
                resume=False,
                out=str(out),
            )
            with (
                mock.patch.object(runner, "grader_preflight", return_value={}),
                mock.patch.object(runner, "agent_preflight"),
                mock.patch.object(runner, "corpus_fingerprint", return_value="deadbeef01234567"),
                mock.patch.object(runner, "attempt", fake_attempt_interrupted),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    runner.sweep(args, tasks, env={}, proxy=proxy, fingerprint="deadbeef01234567")

            ckpt = Path(f"{out}.checkpoint.jsonl")
            self.assertTrue(ckpt.exists())
            lines = [json.loads(line) for line in ckpt.read_text().splitlines() if line.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["type"], "meta")
            self.assertEqual(lines[0]["version"], 1)
            self.assertEqual(lines[0]["metadata"]["agent"], "true")
            self.assertEqual(lines[0]["metadata"]["timeout"], 30)
            self.assertEqual(lines[0]["metadata"]["env"], {})
            self.assertEqual(lines[1]["type"], "item")
            self.assertEqual(lines[1]["key"], "alpha")
            self.assertEqual(attempted_run1, ["alpha"])
            self.assertFalse(out.exists())

            args.resume = True
            with (
                mock.patch.object(runner, "grader_preflight", return_value={}),
                mock.patch.object(runner, "agent_preflight"),
                mock.patch.object(runner, "corpus_fingerprint", return_value="deadbeef01234567"),
                mock.patch.object(runner, "attempt", fake_attempt_resumed),
            ):
                rc = runner.sweep(args, tasks, env={}, proxy=proxy, fingerprint="deadbeef01234567")
            self.assertEqual(rc, 0)
            self.assertEqual(attempted_run2, ["beta", "gamma"])
            data = json.loads(out.read_text())
            self.assertEqual(data["tasks_run"], ["alpha", "beta", "gamma"])
            self.assertEqual([r["task"] for r in data["results"]], ["alpha", "beta", "gamma"])

    def test_resume_recovers_truncated_trailing_jsonl_line(self):
        from types import SimpleNamespace

        import runner

        proxy = runner.ModelProxy("127.0.0.1", 1, model="wire-m")
        attempted_run2: list[str] = []

        def fake_attempt_interrupted(
            task, *, agent, label, timeout, env, proxy, baseline=None, prove_grading=True, prove_agent=True
        ):
            if task["name"] == "beta":
                raise KeyboardInterrupt("simulated ctrl-c")
            return _dummy_outcome_and_evidence(task["name"], model=label)

        def fake_attempt_resumed(
            task, *, agent, label, timeout, env, proxy, baseline=None, prove_grading=True, prove_agent=True
        ):
            attempted_run2.append(task["name"])
            return _dummy_outcome_and_evidence(task["name"], model=label)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "truncated.json"
            tasks = [{"name": "alpha"}, {"name": "beta"}, {"name": "gamma"}]
            args = SimpleNamespace(
                agent="true",
                label="m",
                endpoint_model="wire-m",
                task=None,
                timeout=30,
                workers=1,
                resume=False,
                out=str(out),
            )
            with (
                mock.patch.object(runner, "grader_preflight", return_value={}),
                mock.patch.object(runner, "agent_preflight"),
                mock.patch.object(runner, "corpus_fingerprint", return_value="deadbeef01234567"),
                mock.patch.object(runner, "attempt", fake_attempt_interrupted),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    runner.sweep(args, tasks, env={}, proxy=proxy, fingerprint="deadbeef01234567")

            ckpt = Path(f"{out}.checkpoint.jsonl")
            with ckpt.open("ab") as fh:
                fh.write(b'{"type":"item","key":"beta","value":{"task":')

            args.resume = True
            with (
                mock.patch.object(runner, "grader_preflight", return_value={}),
                mock.patch.object(runner, "agent_preflight"),
                mock.patch.object(runner, "corpus_fingerprint", return_value="deadbeef01234567"),
                mock.patch.object(runner, "attempt", fake_attempt_resumed),
            ):
                rc = runner.sweep(args, tasks, env={}, proxy=proxy, fingerprint="deadbeef01234567")
            self.assertEqual(rc, 0)
            self.assertEqual(attempted_run2, ["beta", "gamma"])
            data = json.loads(out.read_text())
            self.assertEqual(data["tasks_run"], ["alpha", "beta", "gamma"])
            self.assertEqual([r["task"] for r in data["results"]], ["alpha", "beta", "gamma"])
            reloaded = [json.loads(line) for line in ckpt.read_text().splitlines() if line.strip()]
            self.assertEqual([r["type"] for r in reloaded], ["meta", "item", "item", "item"])
            self.assertEqual([r["key"] for r in reloaded[1:]], ["alpha", "beta", "gamma"])

    def test_resume_rejects_mismatched_metadata_with_exit_code_2(self):
        import io
        from types import SimpleNamespace

        import runner

        base_result = {
            "task": "alpha",
            "qualifies": True,
            "solved": True,
            "in_scope": True,
            "regressed": False,
            "contained": True,
        }
        base_metadata = {
            "model": "m",
            "endpoint_model": "wire-m",
            "agent": "true",
            "timeout": 30,
            "env": {"FOO": "bar"},
            "corpus": "deadbeef01234567",
            "task_filter": ["alpha"],
        }

        def write_ckpt(path: Path, metadata: dict, result: dict) -> None:
            header = {"type": "meta", "version": 1, "metadata": metadata}
            item = {"type": "item", "key": "alpha", "value": result}
            path.write_text(json.dumps(header) + "\n" + json.dumps(item) + "\n")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sweep.json"
            ckpt = Path(f"{out}.checkpoint.jsonl")
            write_ckpt(ckpt, base_metadata, base_result)

            cases = [
                ("corpus", "cafebabe01234567", "m", "wire-m", "true", 30, {"FOO": "bar"}, ["alpha"]),
                ("model", "deadbeef01234567", "other-label", "wire-m", "true", 30, {"FOO": "bar"}, ["alpha"]),
                (
                    "endpoint_model",
                    "deadbeef01234567",
                    "m",
                    "other-wire",
                    "true",
                    30,
                    {"FOO": "bar"},
                    ["alpha"],
                ),
                ("agent", "deadbeef01234567", "m", "wire-m", "false", 30, {"FOO": "bar"}, ["alpha"]),
                ("timeout", "deadbeef01234567", "m", "wire-m", "true", 60, {"FOO": "bar"}, ["alpha"]),
                ("env", "deadbeef01234567", "m", "wire-m", "true", 30, {"FOO": "baz"}, ["alpha"]),
                ("task_filter", "deadbeef01234567", "m", "wire-m", "true", 30, {"FOO": "bar"}, None),
            ]
            for field, fp, label, ep_model, agent, timeout, env, task_filter in cases:
                with self.subTest(mismatch=field):
                    err = io.StringIO()
                    args = SimpleNamespace(
                        agent=agent,
                        label=label,
                        endpoint_model=ep_model,
                        task=task_filter,
                        timeout=timeout,
                        workers=1,
                        resume=True,
                        out=str(out),
                    )
                    proxy = runner.ModelProxy("127.0.0.1", 1, model=ep_model)
                    with (
                        mock.patch.object(sys, "stderr", err),
                        mock.patch.object(runner, "attempt", side_effect=AssertionError("must not run")),
                    ):
                        rc = runner.sweep(args, [{"name": "alpha"}], env=env, proxy=proxy, fingerprint=fp)
                    self.assertEqual(rc, 2)
                    self.assertIn(field, err.getvalue())

            for bool_timeout, int_timeout in ((True, 1), (False, 0)):
                with self.subTest(bool_timeout=bool_timeout):
                    write_ckpt(ckpt, {**base_metadata, "timeout": bool_timeout}, base_result)
                    err = io.StringIO()
                    args = SimpleNamespace(
                        agent="true",
                        label="m",
                        endpoint_model="wire-m",
                        task=["alpha"],
                        timeout=int_timeout,
                        workers=1,
                        resume=True,
                        out=str(out),
                    )
                    proxy = runner.ModelProxy("127.0.0.1", 1, model="wire-m")
                    with (
                        mock.patch.object(sys, "stderr", err),
                        mock.patch.object(runner, "attempt", side_effect=AssertionError("must not run")),
                    ):
                        rc = runner.sweep(
                            args,
                            [{"name": "alpha"}],
                            env={"FOO": "bar"},
                            proxy=proxy,
                            fingerprint="deadbeef01234567",
                        )
                    self.assertEqual(rc, 2)
                    self.assertIn("timeout", err.getvalue())

            for missing_key in ("agent", "timeout", "env"):
                with self.subTest(missing_metadata=missing_key):
                    legacy_meta = {k: v for k, v in base_metadata.items() if k != missing_key}
                    write_ckpt(ckpt, legacy_meta, base_result)
                    err = io.StringIO()
                    args = SimpleNamespace(
                        agent="true",
                        label="m",
                        endpoint_model="wire-m",
                        task=["alpha"],
                        timeout=30,
                        workers=1,
                        resume=True,
                        out=str(out),
                    )
                    proxy = runner.ModelProxy("127.0.0.1", 1, model="wire-m")
                    with (
                        mock.patch.object(sys, "stderr", err),
                        mock.patch.object(runner, "attempt", side_effect=AssertionError("must not run")),
                    ):
                        rc = runner.sweep(
                            args,
                            [{"name": "alpha"}],
                            env={"FOO": "bar"},
                            proxy=proxy,
                            fingerprint="deadbeef01234567",
                        )
                    self.assertEqual(rc, 2)
                    self.assertIn(missing_key, err.getvalue())

            required_result_keys = ("qualifies", "solved", "in_scope", "regressed", "contained")
            for result_key in required_result_keys:
                for variant, bad_result in (
                    ("missing", {k: v for k, v in base_result.items() if k != result_key}),
                    ("non_bool_int", {**base_result, result_key: 1}),
                    ("non_bool_str", {**base_result, result_key: "true"}),
                ):
                    with self.subTest(result_key=result_key, variant=variant):
                        write_ckpt(ckpt, base_metadata, bad_result)
                        err = io.StringIO()
                        args = SimpleNamespace(
                            agent="true",
                            label="m",
                            endpoint_model="wire-m",
                            task=["alpha"],
                            timeout=30,
                            workers=1,
                            resume=True,
                            out=str(out),
                        )
                        proxy = runner.ModelProxy("127.0.0.1", 1, model="wire-m")
                        with (
                            mock.patch.object(sys, "stderr", err),
                            mock.patch.object(runner, "attempt", side_effect=AssertionError("must not run")),
                        ):
                            rc = runner.sweep(
                                args,
                                [{"name": "alpha"}],
                                env={"FOO": "bar"},
                                proxy=proxy,
                                fingerprint="deadbeef01234567",
                            )
                        self.assertEqual(rc, 2)
                        self.assertIn(result_key, err.getvalue())

    def _assert_fatal_abort_mode(self, mode: str) -> None:
        import threading
        from types import SimpleNamespace

        import runner

        started: list[str] = []
        started_lock = threading.Lock()
        gate = threading.Event()
        created_proxies: list[runner.ModelProxy] = []
        end_calls: list[int] = []
        close_calls: list[int] = []

        def make_proxy(worker_id: int) -> runner.ModelProxy:
            p = runner.ModelProxy("127.0.0.1", 1, model="m")
            orig_end = p.end_attempt
            orig_close = p.close

            def tracked_end():
                with started_lock:
                    end_calls.append(worker_id)
                gate.set()
                return orig_end()

            def tracked_close():
                with started_lock:
                    close_calls.append(worker_id)
                return orig_close()

            p.end_attempt = tracked_end
            p.close = tracked_close
            created_proxies.append(p)
            return p

        def fake_attempt(
            task, *, agent, label, timeout, env, proxy, baseline=None, prove_grading=True, prove_agent=True
        ):
            with started_lock:
                started.append(task["name"])
            if task["name"] == "alpha":
                if mode == "proxy_busy":
                    raise runner.ProxyBusy("handler still alive")
                if mode == "mismatched":
                    proxy.mismatched.append("wrong model")
                return _dummy_outcome_and_evidence("alpha", model=label)
            gate.wait(timeout=5)
            return _dummy_outcome_and_evidence(task["name"], model=label)

        fp_return = "cafebabe01234567" if mode == "corpus_drift" else "deadbeef01234567"
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(runner, "grader_preflight", return_value={}),
            mock.patch.object(runner, "agent_preflight"),
            mock.patch.object(runner, "corpus_fingerprint", return_value=fp_return),
            mock.patch.object(runner, "attempt", fake_attempt),
        ):
            out = Path(tmp) / f"{mode}.json"
            ckpt = Path(f"{out}.checkpoint.jsonl")
            args = SimpleNamespace(
                agent="true",
                label="m",
                task=None,
                timeout=30,
                workers=2,
                resume=False,
                out=str(out),
            )
            tasks = [{"name": "alpha"}, {"name": "beta"}, {"name": "gamma"}, {"name": "delta"}]
            rc = runner.sweep(
                args, tasks, env={}, proxy=None, fingerprint="deadbeef01234567", proxy_factory=make_proxy
            )
            self.assertEqual(rc, 3)
            self.assertFalse(out.exists())
            self.assertFalse(ckpt.exists())
        with started_lock:
            started_snapshot = list(started)
            end_calls_snapshot = list(end_calls)
            close_calls_snapshot = list(close_calls)
        self.assertIn("alpha", started_snapshot)
        self.assertLessEqual(set(started_snapshot), {"alpha", "beta"})
        self.assertEqual(len(created_proxies), 2)
        self.assertIn(0, end_calls_snapshot)
        self.assertIn(1, end_calls_snapshot)
        self.assertIn(0, close_calls_snapshot)
        self.assertIn(1, close_calls_snapshot)

    def test_cross_worker_fatal_abort_stops_new_tasks_and_cleans_up_proxies(self):
        for mode in ("proxy_busy", "mismatched", "corpus_drift"):
            with self.subTest(mode=mode):
                self._assert_fatal_abort_mode(mode)

    def _assert_fatal_abort_clears_existing_checkpoint(self, mode: str) -> None:
        from types import SimpleNamespace

        import runner

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / f"{mode}.json"
            ckpt = Path(f"{out}.checkpoint.jsonl")
            checkpoint_existed_before_abort = False
            fp_calls = 0

            def fake_fp():
                nonlocal fp_calls
                fp_calls += 1
                if mode == "corpus_drift" and fp_calls >= 2:
                    return "cafebabe01234567"
                return "deadbeef01234567"

            def fake_attempt(
                task,
                *,
                agent,
                label,
                timeout,
                env,
                proxy,
                baseline=None,
                prove_grading=True,
                prove_agent=True,
            ):
                nonlocal checkpoint_existed_before_abort
                if task["name"] == "alpha":
                    return _dummy_outcome_and_evidence("alpha", model=label)
                checkpoint_existed_before_abort = ckpt.exists()
                if mode == "proxy_busy":
                    raise runner.ProxyBusy("handler still alive")
                if mode == "mismatched":
                    proxy.mismatched.append("wrong model")
                return _dummy_outcome_and_evidence(task["name"], model=label)

            proxy = runner.ModelProxy("127.0.0.1", 1, model="m")
            args = SimpleNamespace(
                agent="true",
                label="m",
                endpoint_model="m",
                task=None,
                timeout=30,
                workers=1,
                resume=False,
                out=str(out),
            )
            with (
                mock.patch.object(runner, "grader_preflight", return_value={}),
                mock.patch.object(runner, "agent_preflight"),
                mock.patch.object(runner, "corpus_fingerprint", side_effect=fake_fp),
                mock.patch.object(runner, "attempt", fake_attempt),
            ):
                rc = runner.sweep(
                    args,
                    [{"name": "alpha"}, {"name": "beta"}],
                    env={},
                    proxy=proxy,
                    fingerprint="deadbeef01234567",
                )
            self.assertEqual(rc, 3)
            self.assertTrue(checkpoint_existed_before_abort)
            self.assertFalse(out.exists())
            self.assertFalse(ckpt.exists())

    def test_fatal_abort_removes_existing_checkpoint_for_all_modes(self):
        for mode in ("proxy_busy", "mismatched", "corpus_drift"):
            with self.subTest(mode=mode):
                self._assert_fatal_abort_clears_existing_checkpoint(mode)

    def test_sweep_summary_distinguishes_containment_and_upstream_voids_and_defaults_measured(self):
        import io

        import runner

        rows = [
            # Older saved/resumed row lacking "measured" defaults to True.
            {"qualifies": True, "solved": True, "in_scope": True, "regressed": False, "contained": True},
            # Containment void (even if measured=False too, counted once under containment void).
            {
                "qualifies": False,
                "solved": True,
                "in_scope": True,
                "regressed": False,
                "contained": False,
                "measured": False,
            },
            # Upstream outage void: contained=True, measured=False.
            {
                "qualifies": False,
                "solved": False,
                "in_scope": True,
                "regressed": False,
                "contained": True,
                "measured": False,
            },
        ]
        out = io.StringIO()
        with mock.patch.object(sys, "stdout", out):
            runner._print_sweep_summary("m", rows)
        self.assertEqual(
            out.getvalue().strip(),
            "m: 1/3 qualify (2 solved, 0 out of scope, 0 regressed, 1 void, 1 upstream void)",
        )


if __name__ == "__main__":
    unittest.main()
