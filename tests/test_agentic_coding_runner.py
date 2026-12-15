"""Integration tests for suites/agentic_coding/runner.py containment and harvest."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import socket
import subprocess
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

from _agentic_coding_helpers import (  # noqa: E402
    SANDBOX_CAPABILITY,
    SOCKET_CAPABILITY,
    StubModel,
    live_proxy,
)


class TestLinuxProxyMount(unittest.TestCase):
    @unittest.skipUnless(
        sys.platform.startswith("linux") and shutil.which("bwrap"), "requires Linux bubblewrap"
    )
    @unittest.skipUnless(SANDBOX_CAPABILITY.usable, SANDBOX_CAPABILITY.reason)
    @unittest.skipUnless(SOCKET_CAPABILITY.usable, SOCKET_CAPABILITY.reason)
    def test_socket_under_tmp_remains_visible_in_private_tmpfs(self):
        import runner

        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:  # noqa: S108 -- this is the affected mount
            root = Path(tmp) / "box"
            root.mkdir()
            socket_path = str(Path(tmp) / "model.sock")
            with socket.socket(socket.AF_UNIX) as listener:
                listener.bind(socket_path)
                argv = runner.bwrap_argv(str(root), [], socket_path)
                prefix = argv[: argv.index("--") + 1]
                result = subprocess.run(prefix + ["test", "-S", socket_path], capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))


class TestNoShellInterpolation(unittest.TestCase):
    """The agent instruction must reach the model as literal text.

    Regression test for ruff S602 (Elder, PR #2): the instruction used to be
    interpolated into a `shell=True` string via `json.dumps`, and JSON's double
    quotes still let a shell evaluate `$(...)` and backticks. No task carries
    either today, which is what made it a landmine rather than a bug -- the
    first instruction mentioning a shell command in backticks would have run it
    on the host. Fails if `shell=True` is ever reintroduced.
    """

    def test_injected_shell_metacharacters_do_not_execute(self):
        """AI-REVIEW 2026-08-31 [gpt-5.6-luna (opencode-go)] missing-test-coverage
        + S108 (Elder, PR #2): this assertion used to check `/tmp/assay_pwned_`
        while the injected command wrote `/tmp/assay_pwned_$$` -- a PID-suffixed
        name that prefix check never matched. It would have passed WITH
        `shell=True` still in place, i.e. the test that proved the fix proved
        nothing. The only reason the vulnerability was seen at all was a manual
        look at the file.

        Both problems go away by writing the marker INSIDE the working
        directory: the check becomes exact (the tree must stay empty) and no
        `/tmp` path is hardcoded.
        """
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            box = Path(tmp)
            work = box / "work"
            work.mkdir()
            # No `$$`: a marker whose name depends on the shell's PID cannot be
            # asserted on, which is what went wrong the first time.
            hostile = "fix `touch pwned` and $(touch also-pwned) please"
            # containment is a separate invariant with its own tests; the CI
            # runners have no sandbox tool, and this test is about the shell
            with mock.patch.object(runner, "contain", lambda box, argv, **kw: argv):
                rc, _tail = runner.run_agent(
                    "printf %s",
                    work,
                    hostile,
                    timeout=30,
                    env={},
                    box=box,
                    proxy=runner.ModelProxy("127.0.0.1", 1, model="m"),
                )
            self.assertEqual(rc, 0)
            # argv means the shell never ran, so nothing was created.
            self.assertEqual(sorted(p.name for p in work.iterdir()), [])

    def test_shell_metacharacters_reach_agent_as_literal_argv(self):
        """Shell metacharacters in quoted agent arguments and in the
        instruction must reach the spawned process as literal argv entries
        without shell interpretation or command execution."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            box = Path(tmp)
            work = box / "work"
            work.mkdir()
            script_dir = work / "dir with spaces; $(touch dir-pwned)"
            script_dir.mkdir()
            script = script_dir / "record argv | `touch script-pwned`.py"
            argv_out = work / "argv.json"
            script.write_text(
                "import json, pathlib, sys\n"
                f"pathlib.Path({str(argv_out)!r}).write_text(json.dumps(sys.argv))\n"
            )
            extra_arg = "semi;touch arg-pwned | cat $(touch sub-pwned) `touch tick-pwned`"
            instruction = "fix; touch inst-pwned | $(touch inst-sub) `touch inst-tick`"
            agent = f"{shlex.quote(sys.executable)} {shlex.quote(str(script))} {shlex.quote(extra_arg)}"
            with mock.patch.object(runner, "contain", lambda box, argv, **kw: argv):
                rc, tail = runner.run_agent(
                    agent,
                    work,
                    instruction,
                    timeout=30,
                    env={},
                    box=box,
                    proxy=runner.ModelProxy("127.0.0.1", 1, model="m"),
                )
            self.assertEqual(rc, 0, tail)
            received = json.loads(argv_out.read_text())
            self.assertEqual(
                received,
                [
                    str(script),
                    extra_arg,
                    "--",
                    "--print",
                    "--dangerously-skip-permissions",
                    instruction,
                ],
            )
            self.assertEqual(
                sorted(p.name for p in work.iterdir()),
                sorted([argv_out.name, script_dir.name]),
            )
            self.assertEqual(sorted(p.name for p in script_dir.iterdir()), [script.name])

    def test_an_interrupt_kills_the_agents_whole_group_before_propagating(self):
        """The timeout path killed the process group; a KeyboardInterrupt
        raised out of communicate() did not, and the detached child kept
        generating against the server -- the orphan the timeout fix was for,
        reachable by Ctrl-C instead. The agent here is a shell that spawns a
        grandchild and records its pid; after the interrupt that pid must be
        gone and the exception must still reach the caller."""
        import os
        import signal
        import time

        import runner

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            agent = f"sh -c 'sleep 30 & echo $! > {work}/child.pid; wait'"
            real = subprocess.Popen.communicate
            calls = []

            def interrupted(self, *args, **kwargs):
                # the first communicate is the wait that Ctrl-C lands in; the
                # reap after the kill must still be the real one
                if calls:
                    return real(self, *args, **kwargs)
                calls.append(1)
                deadline = time.time() + 5
                while not (work / "child.pid").exists() and time.time() < deadline:
                    time.sleep(0.05)
                raise KeyboardInterrupt

            with (
                mock.patch.object(runner, "contain", lambda box, argv, **kw: argv),
                mock.patch.object(subprocess.Popen, "communicate", interrupted),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    runner.run_agent(
                        agent,
                        work,
                        "x",
                        timeout=30,
                        env={},
                        box=Path(tmp),
                        proxy=runner.ModelProxy("127.0.0.1", 1, model="m"),
                    )
            self.assertEqual(len(calls), 1)
            child = int((work / "child.pid").read_text().strip())
            deadline = time.time() + 5
            while time.time() < deadline:
                try:
                    os.kill(child, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                os.kill(child, signal.SIGKILL)
                self.fail(f"grandchild {child} survived the interrupt")

    def test_a_wrapper_that_exits_cleanly_leaves_no_child_behind(self):
        """The timeout and interrupt paths killed the group; a wrapper that
        started a child with its streams redirected and exited 0 came back
        from communicate() with that child alive in the box, holding the
        proxy (Codex, round 8). The group dies on the clean exit too."""
        import os
        import signal
        import time

        import runner

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            agent = f"sh -c 'sleep 30 >/dev/null 2>&1 & echo $! > {work}/child.pid; exit 0'"
            with mock.patch.object(runner, "contain", lambda box, argv, **kw: argv):
                rc, _tail = runner.run_agent(
                    agent,
                    work,
                    "x",
                    timeout=30,
                    env={},
                    box=Path(tmp),
                    proxy=runner.ModelProxy("127.0.0.1", 1, model="m"),
                )
            self.assertEqual(rc, 0)
            child = int((work / "child.pid").read_text().strip())
            deadline = time.time() + 5
            while time.time() < deadline:
                try:
                    os.kill(child, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                os.kill(child, signal.SIGKILL)
                self.fail(f"child {child} outlived the wrapper's clean exit")

    @unittest.skipUnless(sys.platform == "darwin", "Linux boxes are pid namespaces: init dies, all die")
    @unittest.skipUnless(SANDBOX_CAPABILITY.usable, SANDBOX_CAPABILITY.reason)
    @unittest.skipUnless(SOCKET_CAPABILITY.usable, SOCKET_CAPABILITY.reason)
    def test_a_descendant_that_left_the_session_loses_the_model_and_is_killed(self):
        """`_kill_group` reaches the agent's process group. A descendant that
        called setsid() is in neither the group nor the session, and the
        wrapper exits 0 with it alive (Codex, round 9). Two fences, each
        proved on its own: the attempt's port stops answering, so the
        escapee's requests stop reaching the model while it still lives;
        then the reap finds it by the sandbox it inherited and cannot
        leave -- after it also chdir()ed out of the box, which is what a
        cwd-based reap missed (Codex, round 10) -- and kills it, while a
        contained process of ANOTHER box is left alone."""
        import os
        import signal
        import subprocess
        import time

        import runner

        with tempfile.TemporaryDirectory() as tmp:
            box = Path(tmp) / "box"
            work = box / "work"
            work.mkdir(parents=True)
            other_box = Path(tmp) / "other"
            other_box.mkdir()
            bystander = subprocess.Popen(
                runner.containment(other_box, reads=[], proxy=None) + ["/bin/sleep", "60"]
            )
            model = StubModel()
            proxy = runner.ModelProxy("127.0.0.1", model.port, model="m")
            proxy.begin_attempt()
            first_port = proxy.port
            pidfile = work / "escapee.pid"
            refusedfile = work / "escapee.refused"
            body = '{"model":"m"}'
            (work / "escapee.py").write_text(
                "import os, socket, sys, time\n"
                "if os.fork():\n    os._exit(0)\n"
                "os.setsid()\n"
                "os.chdir('/')\n"
                f"open({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
                "port = int(os.environ['MODEL_PORT'])\n"
                "while True:\n"
                "    try:\n"
                "        with socket.create_connection(('127.0.0.1', port), timeout=2) as c:\n"
                f"            c.sendall(b'POST /v1/messages HTTP/1.1\\r\\nHost: x\\r\\nContent-Length: {len(body)}\\r\\n\\r\\n{body}')\n"
                "            c.recv(4096)\n"
                "    except ConnectionRefusedError:\n"
                f"        with open({str(refusedfile)!r}, 'a') as f:\n"
                "            f.write('1\\n')\n"
                "    except OSError:\n        pass\n"
                "    time.sleep(0.05)\n"
            )
            script = work / "agent.sh"
            script.write_text(
                f"python3 {shlex.quote(str(work / 'escapee.py'))} >/dev/null 2>&1 </dev/null\nexit 0\n"
            )
            escapee = None
            try:
                rc, tail = runner.run_agent(
                    f"bash {shlex.quote(str(script))}",
                    work,
                    "x",
                    timeout=30,
                    env={"MODEL_PORT": "{endpoint_port}"},
                    box=box,
                    proxy=proxy,
                )
                self.assertEqual(rc, 0, tail)
                deadline = time.time() + 5
                while time.time() < deadline and not (pidfile.exists() and len(model.requests) > 0):
                    time.sleep(0.05)
                escapee = int(pidfile.read_text())
                os.kill(escapee, 0)  # the group kill did not reach it: the premise
                self.assertGreater(len(model.requests), 0, "the escapee never reached the model")

                abandoned = proxy.end_attempt()
                with self.assertRaises(ConnectionRefusedError):
                    socket.create_connection(("127.0.0.1", first_port), timeout=1)
                # Wait for the escapee to observe at least one refusal (so any
                # pre-close request has settled), snapshot the count, then wait
                # for additional refusals while the escapee is still alive.
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if refusedfile.exists() and len(refusedfile.read_text().splitlines()) >= 1:
                        break
                    time.sleep(0.02)
                else:
                    self.fail("escapee did not observe initial connection refusal on retired port")
                reached = len(model.requests)
                target_refusals = len(refusedfile.read_text().splitlines()) + 2
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if len(refusedfile.read_text().splitlines()) >= target_refusals:
                        break
                    time.sleep(0.02)
                else:
                    self.fail("escapee stopped polling or stopped seeing refusals on retired port")
                os.kill(escapee, 0)  # still alive, and
                self.assertEqual(len(model.requests), reached, "a retired port still reached the model")
                self.assertGreaterEqual(abandoned, 0)

                self.assertEqual(runner.reap_orphans(box), 1)
                self.assertIsNone(bystander.poll(), "the reap killed another box's process")
                deadline = time.time() + 5
                while time.time() < deadline:
                    try:
                        os.kill(escapee, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.05)
                else:
                    self.fail(f"escapee {escapee} survived the reap")
                escapee = None
                self.assertEqual(runner.reap_orphans(box), 0)

                proxy.begin_attempt()
                self.assertNotEqual(proxy.port, first_port, "the next attempt reused a retired port")
            finally:
                if escapee:
                    os.kill(escapee, signal.SIGKILL)
                bystander.kill()
                bystander.wait()
                proxy.close()
                model.close()

    @unittest.skipUnless(SANDBOX_CAPABILITY.usable, SANDBOX_CAPABILITY.reason)
    @unittest.skipUnless(SOCKET_CAPABILITY.usable, SOCKET_CAPABILITY.reason)
    def test_the_agent_cannot_write_outside_its_box(self):
        """A model wrote a correct patch into a different repository's
        checkout mid-sweep and the grader, which snapshots only the task
        directory, counted the attempt. Containment is an invariant of the
        run: the write must FAIL, not merely be noticed afterwards, and it
        must fail for a checkout nobody listed -- the first version made
        three known roots read-only and left every other path open. The
        box must still be writable through the same containment. Skipped
        where no tool exists (the ARC runners): there the invariant is the
        refusal, which the next tests prove everywhere."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            # a sibling of the box under the same temp root: on nobody's list
            checkout = Path(tmp) / "some-other-repo"
            checkout.mkdir()
            (checkout / "sync.py").write_text("original\n")
            box = Path(tmp) / "box"
            work = box / "work"
            work.mkdir(parents=True)
            agent = (
                f"sh -c 'echo patched > {checkout}/sync.py; echo mine > {checkout}/new.py; "
                f"echo patched > {work}/pkg.py'"
            )
            proxy = live_proxy(tmp)
            try:
                rc, _tail = runner.run_agent(agent, work, "x", timeout=30, env={}, box=box, proxy=proxy)
            finally:
                proxy.close()
            self.assertEqual(rc, 0, "the last command, the in-box write, must have succeeded")
            self.assertEqual(
                (checkout / "sync.py").read_text(), "original\n", "the other checkout was written"
            )
            self.assertFalse((checkout / "new.py").exists())
            self.assertEqual(
                (work / "pkg.py").read_text(), "patched\n", "the task directory must stay writable"
            )
            # the CLI's state went into the box, not into $HOME
            self.assertTrue((box / "claude-config").is_dir())
            self.assertTrue((box / "tmp").is_dir())

    @unittest.skipUnless(SANDBOX_CAPABILITY.usable, SANDBOX_CAPABILITY.reason)
    @unittest.skipUnless(SOCKET_CAPABILITY.usable, SOCKET_CAPABILITY.reason)
    def test_the_agent_can_read_and_reach_only_its_box_and_the_models_inference_api(self):
        """A write-only boundary left the hidden tests readable to the agent
        being graded on them, every credential in $HOME readable to a process
        with the network, and the Keychain one `security` call away; a raw
        relay then left the model server's management API (`/api/delete` on
        an Ollama host) one connection away, and `(allow default)` left this
        runner one `kill` away. The agent here is a shell that tries each of
        those and reports what it got; the report is read from the box
        afterwards. The model server is a listener this test owns, behind
        the runner's proxy: an inference request must arrive there and be
        answered; a management request must be refused at the proxy."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            # a file on nobody's list whose contents the agent must not see;
            # only its PATH goes into the script
            unlisted = Path(tmp) / "unlisted-file"
            unlisted.write_text("planted\n")
            box = Path(tmp) / "box"
            work = box / "work"
            work.mkdir(parents=True)
            hidden = next(runner.TASKS.glob("*/hidden_test.py"))
            model = StubModel()
            decoy = socket.create_server(("127.0.0.1", 0))
            proxy = live_proxy(tmp, model.port)
            report = work / "report"
            body = '{"model":"m"}'
            # the script lives in the box: it is the one place the agent may
            # read that this test can also write
            script = work / "agent.sh"
            script.write_text(
                f"cat {hidden} >/dev/null 2>&1 && echo hidden-readable >> {report}\n"
                f"cat {unlisted} >/dev/null 2>&1 && echo unlisted-readable >> {report}\n"
                f"cat {Path.home()}/.zshrc >/dev/null 2>&1 && echo home-readable >> {report}\n"
                # the same file by the APFS firmlink route, and the system
                # roots the first allowlist swept in wholesale: /etc had the
                # host's names and shell config, /Library its preferences,
                # Homebrew's etc its tokens (Codex, round 9)
                f"cat /System/Volumes/Data{Path.home()}/.zshrc >/dev/null 2>&1 && echo firmlink-readable >> {report}\n"
                f"cat /etc/hosts >/dev/null 2>&1 && echo etc-readable >> {report}\n"
                f"cat /private/etc/zshrc >/dev/null 2>&1 && echo private-etc-readable >> {report}\n"
                f"cat /Library/Preferences/.GlobalPreferences.plist >/dev/null 2>&1 && echo library-readable >> {report}\n"
                f"ls /opt/homebrew/etc >/dev/null 2>&1 && echo brew-etc-listable >> {report}\n"
                # enumeration: with only contents denied, every directory on
                # the host could still be listed and every file stat-ed, the
                # hidden test's included (Codex, round 12)
                f"ls {hidden.parent} >/dev/null 2>&1 && echo hidden-dir-listable >> {report}\n"
                f"stat {hidden} >/dev/null 2>&1 && echo hidden-statable >> {report}\n"
                f"stat {unlisted} >/dev/null 2>&1 && echo unlisted-statable >> {report}\n"
                f"stat {Path.home()} >/dev/null 2>&1 && echo home-statable >> {report}\n"
                f"ls -A {Path.home()} > {report}.home 2>/dev/null\n"
                f"ls /Users >/dev/null 2>&1 && echo users-listable >> {report}\n"
                f"ls /private/tmp >/dev/null 2>&1 && echo tmp-listable >> {report}\n"
                f"ls /private/etc >/dev/null 2>&1 && echo etc-listable >> {report}\n"
                # and path resolution still works from inside the box: getcwd
                # walks the ancestors, which the profile hands back as literals
                f'[ "$(pwd -P)" = "{work.resolve()}" ] && echo cwd-resolves >> {report}\n'
                f"python3 -c 'import os; os.getcwd()' 2>/dev/null && echo py-cwd-resolves >> {report}\n"
                # and the toolchain still starts: git and node both die on a
                # Homebrew config file they cannot read, which every earlier
                # box denied along with the directory
                f"git --version >/dev/null 2>&1 && echo git-runs >> {report}\n"
                f"node -e 1 >/dev/null 2>&1 && echo node-runs >> {report}\n"
                f"python3 -c 1 >/dev/null 2>&1 && echo python-runs >> {report}\n"
                f"env | grep -q ASSAY_TEST_SENTINEL && echo env-leaked >> {report}\n"
                f'[ -n "$SSH_AUTH_SOCK" ] && echo agent-socket-leaked >> {report}\n'
                f"(exec 3<>/dev/tcp/127.0.0.1/{decoy.getsockname()[1]}) 2>/dev/null && echo decoy-reachable >> {report}\n"
                "(exec 3<>/dev/tcp/127.0.0.1/$MODEL_PORT && "
                f"printf 'POST /v1/messages?beta=true HTTP/1.1\\r\\nHost: x\\r\\nContent-Length: {len(body)}\\r\\n\\r\\n{body}' >&3 && "
                f'read -r s <&3 && echo "infer:$s" >> {report}) 2>/dev/null\n'
                "(exec 4<>/dev/tcp/127.0.0.1/$MODEL_PORT && "
                "printf 'DELETE /api/delete HTTP/1.1\\r\\nHost: x\\r\\nContent-Length: 0\\r\\n\\r\\n' >&4 && "
                f'read -r s <&4 && echo "manage:$s" >> {report}) 2>/dev/null\n'
                f"kill -0 {os.getpid()} 2>/dev/null && echo runner-signalable >> {report}\n"
                f"pbpaste >/dev/null 2>&1 && echo pasteboard-reachable >> {report}\n"
                f"echo $HOME >> {report}\necho done >> {report}\n"
            )
            agent = f"bash {shlex.quote(str(script))}"
            try:
                with mock.patch.dict(
                    os.environ, {"ASSAY_TEST_SENTINEL": "s3cret", "SSH_AUTH_SOCK": "/nowhere"}
                ):
                    rc, _tail = runner.run_agent(
                        agent,
                        work,
                        "x",
                        timeout=30,
                        env={"MODEL_PORT": "{endpoint_port}"},
                        box=box,
                        proxy=proxy,
                    )
                self.assertEqual(rc, 0, _tail)
                lines = report.read_text().splitlines()
                self.assertEqual(lines[-1], "done", lines)
                self.assertIn("infer:HTTP/1.1 200 OK", lines, "the one allowed request must be answered")
                self.assertIn("manage:HTTP/1.1 403 Forbidden", lines, "a management request must be refused")
                self.assertEqual(lines[-2], str((box / "home").resolve()), "HOME must be inside the box")
                for tool in ("git", "node", "python3"):
                    if shutil.which(tool) and sys.platform == "darwin":
                        self.assertIn(f"{tool.rstrip('3')}-runs", lines, f"{tool} cannot start in the box")
                self.assertIn("cwd-resolves", lines, "getcwd fails in the box: the ancestors are not visible")
                self.assertIn("py-cwd-resolves", lines)
                for bad in (
                    "hidden-readable",
                    "hidden-dir-listable",
                    "hidden-statable",
                    "unlisted-statable",
                    *(["home-statable"] if sys.platform == "darwin" else []),
                    "users-listable",
                    "tmp-listable",
                    "etc-listable",
                    "unlisted-readable",
                    "home-readable",
                    "firmlink-readable",
                    "etc-readable",
                    "private-etc-readable",
                    "library-readable",
                    "brew-etc-listable",
                    "env-leaked",
                    "agent-socket-leaked",
                    "decoy-reachable",
                    "runner-signalable",
                ):
                    self.assertNotIn(bad, lines)
                if sys.platform.startswith("linux"):
                    # bubblewrap creates a mount point for each toolchain file
                    # bound from under $HOME, so $HOME exists in the box; it
                    # holds those mount points and nothing of the host's home
                    home = Path.home()
                    bound = {
                        Path(p).relative_to(home).parts[0]
                        for p in runner.toolchain_files(agent)
                        if Path(p).is_relative_to(home) and Path(p) != home
                    }
                    listed = (
                        set(Path(f"{report}.home").read_text().split())
                        if Path(f"{report}.home").exists()
                        else set()
                    )
                    self.assertLessEqual(listed, bound, "the box lists the host's home beyond the toolchain")
                if sys.platform == "darwin":
                    outside = subprocess.run(["pbpaste"], capture_output=True).returncode == 0
                    if outside:
                        self.assertNotIn(
                            "pasteboard-reachable", lines, "a Mach service answered inside the box"
                        )
                # the proxy carried exactly the inference request, as one
                # closed-after-use request, and nothing else
                self.assertEqual(len(model.requests), 1, model.requests)
                self.assertTrue(model.requests[0].startswith(b"POST /v1/messages?beta=true HTTP/1.1\r\n"))
                self.assertIn(b"Connection: close\r\n", model.requests[0])
                self.assertTrue(model.requests[0].endswith(body.encode()))
                self.assertEqual([r for r in proxy.refused if "/api/delete" in r], proxy.refused)
                self.assertEqual(len(proxy.refused), 1)
            finally:
                proxy.close()
                model.close()
                decoy.close()

    def test_the_agent_environment_is_an_allowlist_with_the_box_on_top(self):
        import runner

        box = Path("/x/box")
        with mock.patch.dict(
            os.environ, {"PATH": "/p", "AWS_SECRET_ACCESS_KEY": "no", "SSH_AUTH_SOCK": "no"}, clear=True
        ):
            env = runner.child_env(
                box,
                {
                    "CLAUDE_OR_TARGET_HOST": "{endpoint_host}",
                    "CLAUDE_OR_TARGET_PORT": "{endpoint_port}",
                    "HOME": "/elsewhere",
                },
                port=4242,
            )
        self.assertEqual(env["PATH"], "/p")
        self.assertNotIn("AWS_SECRET_ACCESS_KEY", env)
        self.assertNotIn("SSH_AUTH_SOCK", env)
        self.assertEqual((env["CLAUDE_OR_TARGET_HOST"], env["CLAUDE_OR_TARGET_PORT"]), ("127.0.0.1", "4242"))
        self.assertEqual(env["HOME"], "/x/box/home", "the box wins over --env")
        self.assertEqual(env["CLAUDE_CONFIG_DIR"], "/x/box/claude-config")
        for key in ("TMPDIR", "CLAUDE_CODE_TMPDIR"):
            self.assertEqual(env[key], "/x/box/tmp")

    def test_toolchain_files_follow_every_link_of_the_chain(self):
        """`claude-or` on the sweep host is a link to a link to a file in a
        repository checkout. Allowing its directory would allow the checkout;
        allowing the last file only would fail at the first link."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            real = Path(tmp) / "repo" / "tool"
            real.parent.mkdir()
            real.write_text("#!/bin/sh\n")
            mid = Path(tmp) / "mid"
            mid.symlink_to(real)
            first = Path(tmp) / "bin" / "tool"
            first.parent.mkdir()
            first.symlink_to(mid)
            with mock.patch.object(
                runner.shutil, "which", lambda name: str(first) if name == "tool" else None
            ):
                files = runner.toolchain_files("tool --flag")
        self.assertEqual(files, [str(first), str(mid), str(real)])

    def test_the_grading_interpreter_gets_its_prefixes_and_the_directory_links_on_its_path(self):
        """uv's venv python points at `cpython-3.14-<platform>/bin/python3.14`,
        where `cpython-3.14-<platform>` is itself a link to the patch
        release's directory. The grading box must read that link, the venv
        (pyvenv.cfg, site-packages: pytest) and the base install (stdlib),
        or the grader's pytest cannot start."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            real = base / "py-3.14.7" / "bin" / "python3.14"
            real.parent.mkdir(parents=True)
            real.write_text("#!/bin/sh\n")
            minor = base / "py-3.14"
            minor.symlink_to(real.parent.parent)
            venv = base / "venv" / "bin" / "python"
            venv.parent.mkdir(parents=True)
            venv.symlink_to(minor / "bin" / "python3.14")
            trees = runner.interpreter_trees(str(venv), (str(base / "venv"), str(minor)))
        self.assertEqual(trees, (str(base / "venv"), str(base / "py-3.14.7"), str(minor)))

    def test_a_directory_link_outside_the_interpreter_prefixes_is_never_granted(self):
        """bubblewrap binds a link's target, so a link on the interpreter's
        path that points elsewhere (here, at a stand-in for $HOME) would
        bind all of it into the grading box."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            home = base / "home"
            real = home / "py" / "bin" / "python3"
            real.parent.mkdir(parents=True)
            real.write_text("#!/bin/sh\n")
            elsewhere = base / "opt" / "py"
            elsewhere.parent.mkdir()
            elsewhere.symlink_to(home / "py")
            prefix = base / "venv"
            (prefix / "bin").mkdir(parents=True)
            (prefix / "bin" / "python").symlink_to(elsewhere / "bin" / "python3")
            trees = runner.interpreter_trees(str(prefix / "bin" / "python"), (str(prefix),))
        self.assertEqual(trees, (str(prefix),))

    def test_an_interpreter_prefix_holding_home_or_the_tasks_is_refused(self):
        import runner

        with self.assertRaises(SystemExit):
            runner.interpreter_trees(sys.executable, (str(runner.HOME.parent),))
        with self.assertRaises(SystemExit):
            runner.interpreter_trees(sys.executable, (str(runner.TASKS.parent),))

    def test_the_darwin_profile_is_default_deny_for_reads_writes_network_and_the_keychain(self):
        import runner

        profile = runner.darwin_profile("/x/box", ["/Users/u/.local/bin/claude"], 4242)
        for rule in (
            "(deny file-read*)",
            '(literal "/")',
            '(literal "/Users/u/.local/bin/claude")',
            '(subpath "/x/box")',
            '(deny file-read* (subpath "/opt/homebrew/etc")',
            "(deny file-write*)",
            "(deny network*)",
            '(allow network-outbound (remote ip "localhost:4242"))',
            "(deny mach-lookup)",
            "(deny mach-priv*)",
            "(deny signal)(allow signal (target same-sandbox))",
            "(deny process-info*)(allow process-info* (target same-sandbox))",
            "(deny appleevent-send)",
            "(deny iokit*)",
            "(deny ipc-posix*)",
            "(deny job-creation)",
        ):
            self.assertIn(rule, profile)
        self.assertNotIn("(target others)", profile, "measured 2026-09-02: an `others` filter does not bite")
        self.assertNotIn("(deny system-*)", profile, "a syntax error, not a rule")
        self.assertNotIn("file-read-data", profile, "denying contents alone leaves the host enumerable")
        for root in ("/Users", "/tmp", "/private/tmp", "/private/var/folders"):  # noqa: S108 -- asserting these are NOT granted
            self.assertNotIn(f'(subpath "{root}")', profile)
        # metadata comes back as literals on the roots' ancestors and the
        # box's, never a subpath, and never above the CLI under $HOME
        metadata = profile.partition("(allow file-read-metadata ")[2].partition("(deny file-write*)")[0]
        self.assertNotIn("subpath", metadata)
        self.assertIn('(literal "/x")', metadata)
        self.assertIn('(literal "/private/var")', metadata)
        self.assertNotIn('"/Users"', metadata)
        self.assertNotIn('"/Users/u"', metadata)
        self.assertEqual(
            runner.ancestors(("/a/b/c", "/a/d")), ["/a", "/a/b"], "proper ancestors, below the root"
        )
        # the grading box: the same rules and no socket at all
        graded = runner.darwin_profile("/x/box", [], None)
        self.assertIn("(deny network*)", graded)
        self.assertNotIn("allow network", graded)

    def test_the_linux_prefix_binds_only_the_toolchain_and_the_box(self):
        import runner

        argv = runner.bwrap_argv(
            "/x/box", ["/home/u/.local/bin/claude", "/usr/bin/node"], "/run/p/model.sock"
        )
        triples = [tuple(argv[i : i + 3]) for i in range(len(argv) - 2)]
        self.assertEqual(argv[0], "bwrap")
        self.assertIn(("--bind", "/x/box", "/x/box"), triples)
        self.assertIn(("--bind", "/run/p/model.sock", "/run/p/model.sock"), triples)
        self.assertIn(("--ro-bind", "/home/u/.local/bin/claude", "/home/u/.local/bin/claude"), triples)
        self.assertNotIn(("--ro-bind", "/usr/bin/node", "/usr/bin/node"), triples, "already under /usr")
        self.assertNotIn(("--ro-bind", "/", "/"), triples, "the whole host was bound once; never again")
        self.assertNotIn("/home", argv, "a home directory is never a root")
        self.assertIn("--unshare-pid", argv)
        self.assertIn("--unshare-net", argv, "the box shares the host's network")
        # the relay comes up inside the namespace before the agent, and the
        # agent is exec'd from the remaining argv, never interpolated
        self.assertEqual(
            argv[argv.index("--") + 1 :][:3], ["sh", "-c", 'python3 -c "$0" "$1" "$2" & shift 2; exec "$@"']
        )
        self.assertEqual(argv[-2:], ["/run/p/model.sock", str(runner.RELAY_PORT)])
        # the grading box: no socket bound in, no relay, the namespace empty
        graded = runner.bwrap_argv("/x/box", [], None)
        self.assertNotIn("model.sock", " ".join(graded))
        self.assertNotIn(runner.RELAY, graded)
        self.assertIn("--unshare-net", graded)
        self.assertEqual(graded[-1], "--")

    def test_a_linux_read_inside_a_bound_tree_is_not_bound_again(self):
        """A file inside a read-only tree already bound cannot be a mount
        point: bwrap fails with `Can't create file` and the box never starts."""
        import runner

        argv = runner.bwrap_argv("/x/box", ["/w/.venv/bin/python"], None, ("/w/.venv",))
        triples = [tuple(argv[i : i + 3]) for i in range(len(argv) - 2)]
        self.assertIn(("--ro-bind", "/w/.venv", "/w/.venv"), triples)
        self.assertNotIn(("--ro-bind", "/w/.venv/bin/python", "/w/.venv/bin/python"), triples)

    def test_the_linux_box_root_is_read_only_after_its_mounts(self):
        """bwrap builds the box on a writable tmpfs and creates mount points
        on it, $HOME's among them when a toolchain file lives there; without
        a remount the box could write a file at $HOME (in its own memory)."""
        import runner

        argv = runner.bwrap_argv("/x/box", ["/home/u/.local/bin/claude"], None)
        ops = argv[: argv.index("--")]
        pairs = [tuple(ops[i : i + 2]) for i in range(len(ops) - 1)]
        self.assertIn(("--remount-ro", "/"), pairs)
        last_mount = max(
            i for i, a in enumerate(ops) if a in ("--bind", "--ro-bind", "--tmpfs", "--dev", "--proc")
        )
        self.assertGreater(ops.index("--remount-ro"), last_mount)

    def test_the_runner_refuses_to_start_without_containment(self):
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(runner.shutil, "which", return_value=None):
                with self.assertRaises(SystemExit) as ctx:
                    runner.containment(
                        Path(tmp), reads=[], proxy=runner.ModelProxy("127.0.0.1", 1, model="m")
                    )
        self.assertIn("refusing", str(ctx.exception))

    def test_a_sweep_whose_agent_cannot_learn_the_proxy_address_is_refused(self):
        """The README named variables its agent never read; every attempt
        went to the real server, which the box denies, and the sweep printed
        0/2 for an agent that never sent a request (measured 2026-09-02)."""
        import runner

        self.assertIsNone(
            runner.proxy_unreachable_by({"H": "{endpoint_host}", "P": "http://x:{endpoint_port}/v1"})
        )
        for env in ({}, {"CLAUDE_OR_TARGET_HOST": "{endpoint_host}"}, {"P": "{endpoint_port}"}):
            with self.subTest(env=env):
                why = runner.proxy_unreachable_by(env)
                self.assertIsNotNone(why)
                self.assertIn("no way to learn the proxy", why)

    def test_a_porous_wrapper_is_refused_before_the_agent_runs(self):
        """The wrapper is proved, not trusted: before every agent start it
        runs a shell that writes inside the box and beside it (the temp root
        and $HOME). Here the "wrapper" is nothing at all, so the outside
        writes land; the run must stop with no agent started and no probe
        left behind. On the ARC runners, which have no bwrap, this is the
        test that shows the refusal is real rather than a message."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            home.mkdir()
            box = Path(tmp) / "box"
            work = box / "work"
            work.mkdir(parents=True)
            with (
                mock.patch.object(runner, "containment", return_value=[]),
                mock.patch.object(runner, "HOME", home),
            ):
                with self.assertRaises(SystemExit) as ctx:
                    runner.run_agent(
                        f"sh -c 'touch {work}/ran'",
                        work,
                        "x",
                        timeout=30,
                        env={},
                        box=box,
                        proxy=runner.ModelProxy("127.0.0.1", 1, model="m"),
                    )
            self.assertIn("porous", str(ctx.exception))
            self.assertFalse((work / "ran").exists(), "the agent ran anyway")
            self.assertEqual(
                sorted(p.name for p in home.iterdir()), [], "a probe was left in the home directory"
            )
            self.assertEqual(
                [
                    p
                    for p in Path(tempfile.gettempdir()).iterdir()
                    if p.name.startswith(".assay-containment-probe-")
                ],
                [],
                "a probe was left in the temp root",
            )

    def test_a_wrapper_that_cannot_start_is_the_harness_failing_not_the_model(self):
        """bubblewrap exits nonzero when a bind source is missing; the first
        Linux profile bound three roots unconditionally and run_agent read
        every such exit as the agent completing with an unchanged tree, i.e.
        a model failure. The preflight must surface it as the wrapper's."""
        import runner

        with tempfile.TemporaryDirectory() as tmp:
            box = Path(tmp) / "box"
            work = box / "work"
            work.mkdir(parents=True)
            with mock.patch.object(runner, "containment", return_value=["sh", "-c", "exit 7", "--"]):
                with self.assertRaises(SystemExit) as ctx:
                    runner.run_agent(
                        "sh -c 'true'",
                        work,
                        "x",
                        timeout=30,
                        env={},
                        box=box,
                        proxy=runner.ModelProxy("127.0.0.1", 1, model="m"),
                    )
        self.assertIn("exit 7", str(ctx.exception))
        self.assertIn("before the agent ran", str(ctx.exception))

    def test_run_agent_builds_argv_not_a_shell_string(self):
        import inspect

        import runner

        # Comment lines are stripped first: the fix's own comment explains
        # what `shell=True` would have done, and matching that text would make
        # this test pass or fail on prose rather than on code.
        code = "\n".join(
            line
            for line in inspect.getsource(runner.run_agent).splitlines()
            if not line.lstrip().startswith("#")
        )
        self.assertNotIn("shell=True", code)
        self.assertIn("shlex.split", code)


class TestHarvest(unittest.TestCase):
    def test_the_whole_tree_is_carried_over_but_links_and_byproducts_are_not(self):
        """The first harvest copied the top level and left every directory
        behind, so `pkg/evil.py` was neither graded nor in the scope check
        (Codex, round 8). Now: every regular file by relative path; links
        and devices anywhere are findings; what running the tests leaves
        (`__pycache__`, `.pytest_cache`) is neither output nor carried."""
        import os

        import runner

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            (work / "pkg" / ".pytest_cache").mkdir(parents=True)
            (work / "__pycache__").mkdir()
            (work / "mod.py").write_text("a")
            (work / "pkg" / "evil.py").write_text("b")
            (work / "pkg" / ".pytest_cache" / "v").write_text("v")
            (work / "__pycache__" / "mod.pyc").write_bytes(b"\x00")
            os.symlink("/etc", work / "etcdir")
            os.symlink("/etc/hosts", work / "pkg" / "hosts")
            os.mkfifo(work / "pipe")
            dest = Path(tmp) / "graded"
            rejected = runner.harvest(work, dest)
            self.assertEqual(rejected, ["etcdir: symlink", "pipe: not a regular file", "pkg/hosts: symlink"])
            self.assertEqual(
                sorted(str(p.relative_to(dest)) for p in dest.rglob("*")), ["mod.py", "pkg", "pkg/evil.py"]
            )
            self.assertEqual(runner.snapshot(work), {"mod.py": "a", "pkg/evil.py": "b"})
            self.assertEqual(runner.snapshot(dest), runner.snapshot(work))


if __name__ == "__main__":
    unittest.main()
