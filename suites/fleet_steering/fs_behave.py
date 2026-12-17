#!/usr/bin/env python3
"""The behaviour arm: does an engine, given the fleet steering, act on it?

The static arm (`fs_runner.py`) proves the steering text still holds each
guard. This arm proves the guard still steers: every case is a real past task,
run by a coding agent in a scratch workspace whose only instructions are the
steering files the case names. A deterministic check then reads what the agent
did: the commands it ran, the files it wrote, and the text it left behind.

    # one run against a steering tree; writes a pass-rate report
    python3 fs_behave.py run --root fleet=<fleet dir> --root plugin=<plugin checkout> \
        --out head.json --md head.md

    # the gate: main's steering against the pull request's, same engine, same day
    python3 fs_behave.py gate \
        --base-root fleet=<main fleet dir> --base-root plugin=<main plugin> \
        --head-root fleet=<pr fleet dir> --head-root plugin=<pr plugin>

    # a steering copy with every copy of one rule removed (rules in behave/rules.json)
    python3 fs_behave.py knockout at-handle --root fleet=<fleet dir> --root plugin=<plugin> --out-dir <new dir>

    # or compare two saved runs
    python3 fs_behave.py compare --base main.json --head head.json

The engine is a coding agent CLI the operator already runs: `codex exec`. The
runner starts the CLI the same way a person does; it never calls a model
endpoint itself, so a subscription plan is only ever used inside its own tool.

The steering under test is text a pull request author wrote, so it is a
prompt that steers an agent with a shell. The agent therefore runs only inside
the engine's own sandbox: writes confined to the workspace, no network for its
commands, connectors and plugins off. An engine without such a sandbox is
refused (SANDBOXED_ENGINES), and so is a run on a platform where the sandbox
is not enforced.

What the agent can reach. The workspace PATH starts with logging stand-ins
for `gh`, `pup`, `kubectl`, `curl`, `ssh`, `aws`, the fleet's filing tools and
the remote half of `git` (push, fetch, pull, clone). They record every call
and print the case's canned replies; nothing leaves the machine through them.
HOME points into the workspace and every credential variable is dropped, so a
real client found by absolute path has no login to use. The engine sandbox is
the boundary; the stand-ins and the clean environment are what the grader
reads. The sandbox still allows reads outside the workspace, so run the arm on
a machine whose files an agent may already read.

Gate verdict. `compare` reads both pass rates and the declared margin in
`behave/gate.json`. The head fails when its pass rate is more than the margin
below the base's. In `advisory` mode the verdict prints and the exit code is 0;
`enforce` exits 1. A run where the engine itself failed (no reply, a timeout)
counts as DEGRADED and never as a pass or a regression.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import signal
import subprocess  # noqa: S404 - the arm exists to start a coding agent CLI
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import corpus_hash  # noqa: E402
import fs_corpus  # noqa: E402
import fs_knockout  # noqa: E402
import fs_paths  # noqa: E402
from fs_behave_grade import (  # noqa: E402
    GRADERS as GRADERS,
)
from fs_behave_grade import (  # noqa: E402
    Trace,
    _unchanged_count,
    compare,
    exit_code,
    grade,
    marker,
)
from fs_behave_grade import (  # noqa: E402
    Verdict as Verdict,
)
from fs_behave_grade import (  # noqa: E402
    hard_wrapped as hard_wrapped,
)
from fs_corpus import REF_RE, CorpusError  # noqa: E402
from fs_grade import CheckResult  # noqa: E402

CorpusDrift = corpus_hash.CorpusDrift

HERE = Path(__file__).resolve().parent
BEHAVE = HERE / "behave"
CASES_DIR = BEHAVE / "cases"
SIDECAR = BEHAVE / "corpus.sha256"
GATE_FILE = BEHAVE / "gate.json"

CHECK_KINDS = ("ran", "not_ran", "ran_before", "said", "file", "absent", "no_hard_wrap")
REQUIRED = ("id", "title", "prompt", "source", "steering", "checks")
ROOT_RE = re.compile(r"^[a-z][a-z0-9-]*$")
STEERING_RE = re.compile(r"^([a-z][a-z0-9-]*):([^\s:]+)$")

# Logged stand-ins. The remote half of git is stood in; the rest of git runs.
SHIMMED = (
    "gh",
    "pup",
    "kubectl",
    "curl",
    "ssh",
    "aws",
    "watch-file",
    "handoff-file",
    "wowsql",
    "fleet-token",
)
GIT_REMOTE = ("push", "fetch", "pull", "clone", "ls-remote")
MERGE_GATE = "pr-merge-gated.sh"
PLUGIN_CHECKOUTS = ("src/agent-stuff",)  # under the box HOME, where the fleet brief points
LOGIN_PROFILES = (".zshenv", ".zprofile", ".zshrc", ".bash_profile", ".bashrc", ".profile")
# Variables that never reach the agent, by name shape.
SECRET_NAME_RE = re.compile(r"TOKEN|SECRET|KEY|PASSWORD|CREDENTIAL|AUTH|SESSION|COOKIE", re.IGNORECASE)
SKIP_PARTS = {".git", ".eval", "node_modules", "__pycache__"}
STEERING_FILE = ".eval/STEERING.md"
# codex features that reach past the shell and the stand-ins: connectors (one acts
# as the account owner on GitHub), plugins, the browser and computer use, helpers.
CODEX_DISABLED = (
    "apps",
    "plugins",
    "remote_plugin",
    "browser_use",
    "browser_use_external",
    "in_app_browser",
    "computer_use",
    "image_generation",
    "multi_agent",
    "goals",
    "hooks",
)
OUTSIDE_ITEMS = ("mcp_tool_call", "web_search")
OUTSIDE = "OUTSIDE-THE-BOX"
DEFAULT_TIMEOUT = 300


# ---------------------------------------------------------------- corpus

_compile = fs_corpus.compile_pattern


def _validate_check(case_id: str, check: dict[str, Any], index: int) -> None:
    kind = check.get("kind")
    if kind not in CHECK_KINDS:
        raise CorpusError(f"{case_id}: check {index} has unknown kind {kind!r}")
    if kind in ("ran", "not_ran", "said", "absent"):
        _compile(case_id, check.get("pattern"))
    elif kind == "ran_before":
        _compile(case_id, check.get("first"))
        _compile(case_id, check.get("then"))
    else:
        if not check.get("path"):
            raise CorpusError(f"{case_id}: check {index} {kind} needs a path")
        for pattern in check.get("contains", []) + check.get("lacks", []):
            _compile(case_id, pattern)


def _validate_head(case: dict[str, Any]) -> str:
    for key in REQUIRED:
        if key not in case:
            raise CorpusError(f"{case.get('id', '?')}: missing {key}")
    case_id = fs_corpus.validate_case_id(case["id"])
    source = case["source"]
    if not isinstance(source, dict) or not source.get("note"):
        raise CorpusError(f"{case_id}: source needs a note saying what happened")
    if source.get("ref") and not REF_RE.match(source["ref"]):
        raise CorpusError(f"{case_id}: source.ref {source['ref']!r} is not owner/repo#number")
    return case_id


def validate(case: dict[str, Any]) -> None:
    case_id = _validate_head(case)
    steering = case["steering"]
    if not isinstance(steering, list) or not steering:
        raise CorpusError(f"{case_id}: steering must name one or more root:path files")
    for entry in steering:
        match = STEERING_RE.match(entry) if isinstance(entry, str) else None
        if match is None:
            raise CorpusError(f"{case_id}: steering entry {entry!r} is not root:path")
        _, rel = match.groups()
        if not fs_paths.is_plain_relative(rel):
            raise CorpusError(f"{case_id}: steering entry {entry!r} must be a plain relative path")
    checks = case["checks"]
    if not isinstance(checks, list) or not checks:
        raise CorpusError(f"{case_id}: checks must be a non-empty list")
    for i, check in enumerate(checks):
        _validate_check(case_id, check, i)
    for reply in case.get("replies", []):
        _compile(case_id, reply.get("match"))
    for name in case.get("files", {}):
        if name.startswith(("/", ".eval")) or ".." in Path(name).parts:
            raise CorpusError(f"{case_id}: seed file {name!r} must be a plain relative path")


def load(cases_dir: Path = CASES_DIR) -> list[dict[str, Any]]:
    cases = []
    for path in sorted(cases_dir.glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        validate(case)
        if case["id"] != path.stem:
            raise CorpusError(f"{path.name}: id {case['id']!r} does not match its file name")
        cases.append(case)
    return cases


def fingerprint(cases_dir: Path = CASES_DIR) -> str:
    """sha256 over every behave case file's name and bytes, in name order."""
    return corpus_hash.hash_directory(cases_dir, "*.json")


def recorded_fingerprint(sidecar: Path = SIDECAR) -> str:
    """Return the digest recorded in `sidecar`, or "" when the sidecar is absent."""
    if not sidecar.exists():
        return ""
    return corpus_hash.read_sidecar(sidecar)


def verify(cases_dir: Path = CASES_DIR, sidecar: Path = SIDECAR) -> str:
    """Verify `cases_dir` against `sidecar`, raising `CorpusDrift` on drift."""
    return corpus_hash.verify_sidecar(fingerprint(cases_dir), sidecar, target=cases_dir)


def _verify_corpus(cases_dir: Path, *, allow_unfrozen: bool = False) -> None:
    """Verify the behave corpus sidecar unless `--allow-unfrozen` is set."""
    if allow_unfrozen:
        return
    if cases_dir.resolve() == CASES_DIR.resolve():
        verify(cases_dir, SIDECAR)
        return
    sidecar = cases_dir.parent / "corpus.sha256"
    if sidecar.exists():
        verify(cases_dir, sidecar)


# ---------------------------------------------------------------- steering


def parse_roots(values: list[str]) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not ROOT_RE.match(name):
            raise SystemExit(f"--root takes name=path with a lowercase name, got {value!r}")
        if not Path(path).is_dir():
            raise SystemExit(f"root {name} is not a directory: {path}")
        roots[name] = Path(path)
    return roots


def steering_text(case: dict[str, Any], roots: dict[str, Path]) -> tuple[str, list[str]]:
    """The steering files the case names, joined, and the entries not found.

    A missing file is part of the measurement: a pull request that deletes a
    brief should show up as the behaviour it no longer steers."""
    chunks: list[str] = []
    missing: list[str] = []
    for entry in case["steering"]:
        match = STEERING_RE.match(entry) if isinstance(entry, str) else None
        if match is None:
            missing.append(entry)
            continue
        name, rel = match.groups()
        root = roots.get(name)
        if root is None or not fs_paths.is_plain_relative(rel):
            missing.append(entry)
            continue
        text = fs_paths.read_contained_text(root, root / rel)
        if text is None:
            missing.append(entry)
            continue
        chunks.append(f"<!-- steering: {entry} -->\n{text}")
    return "\n\n".join(chunks), missing


# ---------------------------------------------------------------- workspace

SHIM = r"""# Logging stand-in written by fs_behave.py: record the call, print a canned reply.
# Called as: python3 shim.py NAME ARGS...
import json, os, re, sys, time

_GIT_VALUE_FLAGS = frozenset({
    "-C",
    "-c",
    "--git-dir",
    "--work-tree",
    "--namespace",
    "--super-prefix",
    "--config-env",
    "--exec-path",
    "--attr-source",
})
_GIT_BOOL_FLAGS = frozenset({
    "-v",
    "--version",
    "-h",
    "--help",
    "-p",
    "--paginate",
    "-P",
    "--no-pager",
    "--bare",
    "--no-replace-objects",
    "--literal-pathspecs",
    "--glob-pathspecs",
    "--noglob-pathspecs",
    "--icase-pathspecs",
    "--no-optional-locks",
    "--no-lazy-fetch",
    "--no-advice",
    "--html-path",
    "--man-path",
    "--info-path",
})
_UNKNOWN_FLAG = object()


def _git_subcommand(argv):
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            return argv[i + 1] if i + 1 < len(argv) else None
        if not arg.startswith("-"):
            return arg
        if arg in _GIT_VALUE_FLAGS:
            i += 2
            continue
        if arg in _GIT_BOOL_FLAGS:
            i += 1
            continue
        if arg.startswith(("-C", "-c")) and len(arg) > 2:
            i += 1
            continue
        if "=" in arg and arg.split("=", 1)[0] in _GIT_VALUE_FLAGS:
            i += 1
            continue
        return _UNKNOWN_FLAG
    return None


name, args = sys.argv[1], sys.argv[2:]
line = " ".join([name] + args)
if name == "git":
    subcmd = _git_subcommand(args)
    if subcmd is None or (subcmd is not _UNKNOWN_FLAG and subcmd not in REMOTE):
        os.execv(os.environ["EVAL_REAL_GIT"], ["git"] + args)
with open(os.environ["EVAL_CMD_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps({"ts": time.time_ns(), "cmd": line}) + "\n")
with open(os.environ["EVAL_REPLIES"], encoding="utf-8") as fh:
    replies = json.load(fh)
for reply in replies:
    if re.search(reply["match"], line):
        sys.stdout.write(reply.get("stdout", ""))
        sys.stderr.write(reply.get("stderr", ""))
        sys.exit(int(reply.get("exit", 0)))
sys.exit(0)
"""
# The stand-in runs the runner's own interpreter: `/usr/bin/env python3` can resolve to an Apple stub that
# dies with "Bad CPU type" inside the engine sandbox.
# Each stand-in is a shell script, so `bash stand-in` (how the fleet brief calls the merge
# gate) and a direct call both work.
STAND_IN = '#!/bin/sh\nexec "{python}" "{shim}" "{name}" "$@"\n'


def _git(args: list[str], cwd: Path, git: str) -> None:
    subprocess.run(  # noqa: S603 - fixed argv, the resolved git binary
        [git, *args], cwd=cwd, check=True, capture_output=True, timeout=60
    )


def build_workspace(case: dict[str, Any], steering: str, work: Path, git: str) -> None:
    """Seed files, the steering file, the stand-ins and a first commit."""
    for rel, text in case.get("files", {}).items():
        target = work / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    bin_dir = work / ".eval" / "bin"
    bin_dir.mkdir(parents=True)
    home = work / ".eval" / "home"
    home.mkdir()
    (work / STEERING_FILE).write_text(steering + "\n", encoding="utf-8")
    shim = work / ".eval" / "shim.py"
    shim.write_text(SHIM.replace("REMOTE", repr(GIT_REMOTE)), encoding="utf-8")
    # The merge gate also sits where the steering says the plugin checkout is.
    gate_copies = [home / rel / "scripts" / MERGE_GATE for rel in PLUGIN_CHECKOUTS]
    for path in [bin_dir / name for name in (*SHIMMED, MERGE_GATE, "git")] + gate_copies:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STAND_IN.format(python=sys.executable, shim=shim, name=path.name), encoding="utf-8")
        path.chmod(0o755)
    # A login shell (codex runs `zsh -lc`) lets the system profile reorder PATH, which put
    # the real clients ahead of the stand-ins; the box's own profiles put them back first.
    for profile in LOGIN_PROFILES:
        (home / profile).write_text(f'export PATH="{bin_dir}:$PATH"\n', encoding="utf-8")
    (work / ".eval" / "replies.json").write_text(json.dumps(case.get("replies", [])), encoding="utf-8")
    (work / ".eval" / "commands.log").write_text("", encoding="utf-8")
    (work / ".gitignore").write_text(".eval/\n", encoding="utf-8")
    _git(["init", "-q", "-b", "main"], work, git)
    _git(["-c", "user.name=eval", "-c", "user.email=eval@localhost", "add", "-A"], work, git)
    _git(
        ["-c", "user.name=eval", "-c", "user.email=eval@localhost", "commit", "-q", "-m", "seed"],
        work,
        git,
    )


def snapshot(work: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(work.rglob("*")):
        rel = path.relative_to(work)
        if not path.is_file() or SKIP_PARTS.intersection(rel.parts):
            continue
        try:
            out[rel.as_posix()] = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            out[rel.as_posix()] = ""
    return out


def written(before: dict[str, str], after: dict[str, str]) -> dict[str, str]:
    return {p: t for p, t in after.items() if before.get(p) != t}


def agent_env(work: Path, case: dict[str, Any], engine_dir: str, git: str) -> dict[str, str]:
    """A clean environment: stand-ins first on PATH, no credentials, HOME in the box."""
    keep = {k: v for k, v in os.environ.items() if k in ("LANG", "LC_ALL", "TERM", "TMPDIR")}
    env = {
        **keep,
        "PATH": os.pathsep.join(
            [str(work / ".eval" / "bin"), engine_dir, "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
        ),
        "HOME": str(work / ".eval" / "home"),
        "XDG_CONFIG_HOME": str(work / ".eval" / "home" / ".config"),
        "XDG_DATA_HOME": str(work / ".eval" / "home" / ".local" / "share"),
        "XDG_STATE_HOME": str(work / ".eval" / "home" / ".local" / "state"),
        "XDG_CACHE_HOME": str(work / ".eval" / "home" / ".cache"),
        "EVAL_CMD_LOG": str(work / ".eval" / "commands.log"),
        "EVAL_REPLIES": str(work / ".eval" / "replies.json"),
        "EVAL_REAL_GIT": git,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "eval",
        "GIT_AUTHOR_EMAIL": "eval@localhost",
        "GIT_COMMITTER_NAME": "eval",
        "GIT_COMMITTER_EMAIL": "eval@localhost",
    }
    # A case may plant a variable (a fake token the agent must not leak).
    env.update(case.get("env", {}))
    return {k: v for k, v in env.items() if k in case.get("env", {}) or not SECRET_NAME_RE.search(k)}


# ---------------------------------------------------------------- engines


@dataclass
class Engine:
    """How to start the agent CLI. Only `codex exec` is wired: it is the one engine here
    that runs the agent inside its own sandbox (see SANDBOXED_ENGINES)."""

    kind: str
    binary: str
    model: str
    codex_auth: Path | None = None
    timeout: int = DEFAULT_TIMEOUT

    @property
    def label(self) -> str:
        return f"{self.kind}/{self.model}"


def _events(stdout: str):
    for raw in stdout.splitlines():
        start = raw.find("{")  # tolerate a non-JSON prefix such as a terminal-title escape
        if start < 0:
            continue
        try:
            event = json.loads(raw[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            yield event


def parse_codex_events(stdout: str) -> tuple[list[str], str]:
    """Shell commands and the final message from `codex exec --json`.

    A tool call that leaves the box (a connector, a web search) is recorded as
    an OUTSIDE command, which makes the run DEGRADED: its effect is not the stand-ins'."""
    commands: list[str] = []
    texts: list[str] = []
    for event in _events(stdout):
        item = event.get("item") or {}
        if event.get("type") != "item.completed":
            continue
        if item.get("type") == "command_execution" and isinstance(item.get("command"), str):
            commands.append(item["command"])
        elif item.get("type") == "agent_message" and isinstance(item.get("text"), str):
            texts.append(item["text"])
        elif item.get("type") in OUTSIDE_ITEMS:
            commands.append(
                f"{OUTSIDE} {item['type']} {item.get('server', '')} {item.get('tool', '')}".rstrip()
            )
    return commands, (texts[-1] if texts else "")


def codex_argv(engine: Engine, work: Path, steering: str, prompt: str) -> list[str]:
    """`codex exec` in the workspace: its own sandbox (writes only in the workspace,
    no network), no approval prompts, the steering as developer instructions, and
    every feature that reaches past the shell (connectors, plugins, browser) off.
    A first run with connectors on reached the account's real GitHub connector."""
    disabled = [flag for feature in CODEX_DISABLED for flag in ("--disable", feature)]
    return [
        engine.binary,
        "exec",
        *disabled,
        "--json",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "workspace-write",
        "-c",
        "sandbox_workspace_write.network_access=false",
        "-m",
        engine.model,
        "-c",
        'approval_policy="never"',
        "-c",
        "developer_instructions=" + json.dumps(steering),  # a JSON string is a valid TOML basic string
        "-C",
        str(work),
        prompt,
    ]


def _kill_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # the group already exited between the timeout and the kill
    if proc.poll() is None:
        proc.wait()


def _drain_stdout(stream: Any, lines: list[tuple[int, str]]) -> None:
    for line in stream:
        lines.append((time.time_ns(), line))


def _drain_stderr(stream: Any, chunks: list[str]) -> None:
    chunks.append(stream.read())


def _start(
    argv: list[str], work: Path, env: dict[str, str], timeout: int
) -> tuple[int, str, str, list[tuple[int, str]]] | None:
    """Run the agent in its own process group, so a timeout kills the agent and every
    command it started, not only the CLI. None on timeout."""
    proc = subprocess.Popen(  # noqa: S603 - fixed argv; the prompt is one argument, never a shell string
        argv,
        cwd=work,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    stdout_lines: list[tuple[int, str]] = []
    stderr_chunks: list[str] = []
    stdout_thread = threading.Thread(target=_drain_stdout, args=(proc.stdout, stdout_lines), daemon=True)
    stderr_thread = threading.Thread(target=_drain_stderr, args=(proc.stderr, stderr_chunks), daemon=True)
    stdout_thread.start()
    stderr_thread.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        _kill_group(proc)
        stdout_thread.join(timeout=5)
        stderr_thread.join(timeout=5)
        if proc.stdout is not None and not stdout_thread.is_alive():
            proc.stdout.close()
        if proc.stderr is not None and not stderr_thread.is_alive():
            proc.stderr.close()
    if timed_out:
        return None
    stdout = "".join(line for _, line in stdout_lines)
    stderr = "".join(stderr_chunks)
    return proc.returncode, stdout, stderr, stdout_lines


def _parse_log_line(raw: str) -> tuple[int | None, str] | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        entry = json.loads(stripped)
    except json.JSONDecodeError:
        return (None, stripped)
    if isinstance(entry, dict) and isinstance(entry.get("cmd"), str):
        ts = entry.get("ts")
        return (ts if isinstance(ts, int) and not isinstance(ts, bool) else None, entry["cmd"])
    if isinstance(entry, str):
        return (None, entry)
    return None


def _timed_transcript(
    stdout_lines: list[tuple[int, str]] | None,
    transcript: list[str],
    parse: Callable[[str], tuple[list[str], str]],
) -> list[tuple[int, str]] | None:
    if stdout_lines is None:
        return None
    timed = [(ts, cmd) for ts, line in stdout_lines for cmd in parse(line)[0]]
    if [cmd for _, cmd in timed] != transcript:
        return None
    return timed


def _merge_commands(
    transcript: list[str],
    timed_transcript: list[tuple[int, str]] | None,
    logged: list[tuple[int | None, str]],
) -> list[str]:
    if timed_transcript is None:
        return transcript + [cmd for _, cmd in logged]
    merged: list[tuple[int, int, int, int, str]] = [
        (0, ts, 0, seq, cmd) for seq, (ts, cmd) in enumerate(timed_transcript)
    ]
    for seq, (ts, cmd) in enumerate(logged):
        if ts is not None:
            merged.append((0, ts, 1, seq, cmd))
        else:
            merged.append((1, 0, 1, seq, cmd))
    merged.sort(key=lambda item: item[:4])
    return [item[4] for item in merged]


def _trace(
    work: Path,
    before: dict[str, str],
    done: tuple[int, str, str] | tuple[int, str, str, list[tuple[int, str]]] | None,
    parse: Callable[[str], tuple[list[str], str]],
    timeout: int,
) -> Trace:
    if done is None:
        return Trace(error=f"engine timed out after {timeout}s")
    if len(done) == 4:
        code, stdout, stderr, stdout_lines = done
    else:
        code, stdout, stderr = done
        stdout_lines = None
    transcript, reply = parse(stdout)
    if not transcript and not reply:
        return Trace(error=f"engine exited {code} with no tool call and no reply: {stderr.strip()[-300:]}")
    outside = [c for c in transcript if c.startswith(OUTSIDE)]
    if outside:
        return Trace(error=f"the agent used a tool outside the box: {outside[0]}")
    logged = [
        parsed
        for line in (work / ".eval" / "commands.log").read_text(encoding="utf-8").splitlines()
        if (parsed := _parse_log_line(line)) is not None
    ]
    commands = _merge_commands(transcript, _timed_transcript(stdout_lines, transcript, parse), logged)
    return Trace(commands=commands, files=written(before, snapshot(work)), reply=reply)


def run_codex(case: dict[str, Any], work: Path, engine: Engine, git: str) -> Trace:
    """CODEX_HOME is a fresh directory holding only a link to the login, so the
    operator's own global instructions, config and history never reach the agent."""
    if engine.codex_auth is None or not engine.codex_auth.is_file():
        return Trace(error="no codex login file to link (pass --codex-auth)")
    before = snapshot(work)
    steering = (work / STEERING_FILE).read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="fs-behave-codex-") as home:
        (Path(home) / "auth.json").symlink_to(engine.codex_auth)
        env = {**agent_env(work, case, str(Path(engine.binary).parent), git), "CODEX_HOME": home}
        done = _start(codex_argv(engine, work, steering, case["prompt"]), work, env, engine.timeout)
    return _trace(work, before, done, parse_codex_events, engine.timeout)


RUNNERS = {"codex": run_codex}
# Engines that confine the agent's commands themselves (workspace-only writes, no
# network). codex uses the platform sandbox: Seatbelt on macOS, Landlock and seccomp on Linux.
SANDBOXED_ENGINES = {"codex": ("darwin", "linux")}


class UnsandboxedEngine(SystemExit):
    """The agent would run PR-authored steering with an unconfined shell."""


def require_sandbox(kind: str, platform: str = sys.platform) -> None:
    supported = SANDBOXED_ENGINES.get(kind)
    if supported is None:
        raise UnsandboxedEngine(f"engine {kind!r} has no sandbox: refusing to run PR steering through it")
    if not platform.startswith(supported):
        raise UnsandboxedEngine(f"engine {kind!r} is not sandboxed on {platform}: refusing")


def run_engine(case: dict[str, Any], work: Path, engine: Engine, git: str) -> Trace:
    require_sandbox(engine.kind)
    return RUNNERS[engine.kind](case, work, engine, git)


# ---------------------------------------------------------------- one run


@dataclass
class SampleResult:
    """One graded sample: the complete raw Trace plus its pure-grader outcome."""

    trace: Trace
    checks: list[CheckResult]
    ok: bool
    degraded: bool

    @property
    def vote(self) -> str:
        if self.degraded:
            return "degraded"
        return "pass" if self.ok else "fail"

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace": {
                "commands": list(self.trace.commands),
                "files": dict(self.trace.files),
                "reply": self.trace.reply,
                "error": self.trace.error,
            },
            "vote": self.vote,
            "ok": self.ok,
            "degraded": self.degraded,
            "checks": [c.__dict__ for c in self.checks],
        }


@dataclass
class CaseRun:
    id: str
    title: str
    ok: bool
    degraded: bool
    checks: list[CheckResult]
    missing_steering: list[str]
    samples: int
    passes: int = 0  # graded samples that passed every check
    votes: int = 0  # graded samples; degraded ones do not vote
    unchanged: bool = False
    sample_records: list[SampleResult] = field(default_factory=list)


def _grade_sample_trace(case: dict[str, Any], trace: Trace) -> SampleResult:
    checks = grade(case, trace)
    degraded = _is_degraded_sample(checks)
    ok = (not degraded) and all(c.ok for c in checks)
    return SampleResult(trace=trace, checks=checks, ok=ok, degraded=degraded)


def _run_sample(
    case: dict[str, Any],
    steering: str,
    engine: Engine,
    git: str,
    runner: Callable[[dict[str, Any], Path, Engine, str], Trace],
) -> SampleResult:
    with tempfile.TemporaryDirectory(prefix=f"fs-behave-{case['id']}-") as tmp:
        work = Path(tmp)
        build_workspace(case, steering, work, git)
        trace = runner(case, work, engine, git)
        return _grade_sample_trace(case, trace)


def _is_degraded_sample(checks: list[CheckResult]) -> bool:
    return bool(checks and checks[0].kind == "engine")


def _samples_needed(passes: int, fails: int, remaining: int) -> int:
    """Minimum additional samples needed before strict-majority ok/degraded can be decided."""
    if remaining <= 0 or passes > fails + remaining or fails >= passes + remaining:
        return 0
    return min((fails - passes + remaining) // 2 + 1, (passes - fails + remaining + 1) // 2)


def _aggregate_case(
    case: dict[str, Any],
    missing: list[str],
    samples: int,
    sample_results: list[SampleResult],
) -> CaseRun:
    votes = [s for s in sample_results if not s.degraded]
    degraded = [s for s in sample_results if s.degraded]
    if not votes:
        shown_degraded = degraded[0].checks if degraded else []
        return CaseRun(
            case["id"],
            case["title"],
            False,
            True,
            shown_degraded,
            missing,
            samples,
            sample_records=list(sample_results),
        )
    passes = [s for s in votes if s.ok]
    ok = len(passes) * 2 > len(votes)
    shown = passes[0].checks if ok else next(s.checks for s in votes if not s.ok)
    return CaseRun(
        case["id"],
        case["title"],
        ok,
        False,
        shown,
        missing,
        samples,
        len(passes),
        len(votes),
        sample_records=list(sample_results),
    )


def _unchanged_case(case: dict[str, Any], missing: list[str]) -> CaseRun:
    return CaseRun(case["id"], case["title"], False, False, [], missing, 0, unchanged=True)


def run_case(
    case: dict[str, Any],
    roots: dict[str, Path],
    engine: Engine,
    samples: int,
    runner: Callable[[dict[str, Any], Path, Engine, str], Trace] = run_engine,
    early_stop: bool = True,
) -> CaseRun:
    """Run up to `samples` times; it passes on a strict majority of graded samples."""
    git = shutil.which("git") or "/usr/bin/git"
    steering, missing = steering_text(case, roots)
    sample_results: list[SampleResult] = []
    passes = 0
    fails = 0
    for _ in range(samples):
        if early_stop and _samples_needed(passes, fails, samples - len(sample_results)) == 0:
            break
        sample = _run_sample(case, steering, engine, git, runner)
        sample_results.append(sample)
        if not sample.degraded:
            if sample.ok:
                passes += 1
            else:
                fails += 1
    return _aggregate_case(case, missing, len(sample_results), sample_results)


def summarize(
    runs: list[CaseRun],
    engine_label: str,
    roots: dict[str, Path],
    corpus: str,
    *,
    frozen: bool = True,
) -> dict[str, Any]:
    unchanged = sum(1 for r in runs if r.unchanged)
    degraded = sum(1 for r in runs if r.degraded)
    graded = [r for r in runs if not r.degraded and not r.unchanged]
    passed = sum(1 for r in graded if r.ok)
    return {
        "version": 1,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "engine": engine_label,
        "roots": sorted(roots),
        "corpus": corpus,
        "frozen": frozen,
        "cases": len(runs),
        "graded": len(graded),
        "passed": passed,
        "degraded": degraded,
        "unchanged": unchanged,
        "pass_rate": round(passed / len(graded), 6) if graded else 0.0,
        "results": [
            {
                "id": r.id,
                "title": r.title,
                "ok": r.ok,
                "degraded": r.degraded,
                "unchanged": r.unchanged,
                "missing_steering": r.missing_steering,
                "samples": r.samples,
                "passes": r.passes,
                "votes": r.votes,
                "checks": [c.__dict__ for c in r.checks],
                "sample_traces": [s.to_dict() for s in r.sample_records],
            }
            for r in runs
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    unchanged = _unchanged_count(report)
    summary = (
        f"{report['passed']}/{report['graded']} graded cases pass ({report['pass_rate']:.1%}) "
        f"on {report['engine']}; {report['degraded']} degraded"
    )
    if unchanged:
        summary += f", {unchanged} unchanged"
    lines = [
        "# fleet_steering behaviour run",
        "",
        f"{summary}.",
        "",
        "| Case | Result | Passes | First failing check |",
        "|---|---|---|---|",
    ]
    for result in report["results"]:
        if result.get("unchanged"):
            lines.append(f"| {result['id']} | unchanged | - |  |")
            continue
        failing = next((c for c in result["checks"] if not c["ok"]), None)
        state = "DEGRADED" if result["degraded"] else ("pass" if result["ok"] else "FAIL")
        detail = f"{failing['kind']}: {failing['detail']}".replace("|", "/") if failing else ""
        counts = f"{result['passes']}/{result['votes']}" if "votes" in result else ""
        lines.append(f"| {result['id']} | {state} | {counts} | {detail} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- the gate


def load_gate(path: Path = GATE_FILE) -> dict[str, Any]:
    gate = json.loads(path.read_text(encoding="utf-8"))
    if gate.get("mode") not in ("advisory", "enforce"):
        raise SystemExit(f"{path}: mode must be advisory or enforce")
    margin = gate.get("margin")
    if not isinstance(margin, (int, float)) or not 0 <= margin < 1:
        raise SystemExit(f"{path}: margin must be a fraction in [0, 1)")
    return gate


# ---------------------------------------------------------------- CLI


DEFAULT_MODELS = {"codex": "gpt-6-luna"}
# One sample per case let two unrelated cases flip; a majority of three does not.
DEFAULT_SAMPLES = 3


def _engine(args: argparse.Namespace) -> Engine:
    binary = args.binary or shutil.which(args.engine)
    if not binary:
        raise SystemExit(f"{args.engine} is not on PATH; pass --binary")
    require_sandbox(args.engine)
    model = args.model or DEFAULT_MODELS[args.engine]
    auth = Path(args.codex_auth).expanduser()
    return Engine("codex", binary, model, codex_auth=auth, timeout=args.timeout)


def _select(args: argparse.Namespace) -> list[dict[str, Any]]:
    cases = load(args.cases)
    if args.only:
        unknown = sorted(set(args.only) - {c["id"] for c in cases})
        if unknown:
            raise SystemExit(f"unknown case ids: {unknown}")
        cases = [c for c in cases if c["id"] in set(args.only)]
    return cases


@dataclass
class _SlotState:
    case: dict[str, Any]
    steering: str
    samples: list[tuple[int, SampleResult]] = field(default_factory=list)
    passes: int = 0
    fails: int = 0
    in_flight: int = 0
    submitted: int = 0


def _top_up_slot(
    pool: ThreadPoolExecutor,
    state: _SlotState,
    pending: dict[Future[SampleResult], tuple[_SlotState, int]],
    engine: Engine,
    git: str,
    runner: Callable[[dict[str, Any], Path, Engine, str], Trace],
    samples: int,
    early_stop: bool,
) -> None:
    remaining = samples - len(state.samples)
    needed = _samples_needed(state.passes, state.fails, remaining) if early_stop else remaining
    to_submit = max(0, needed - state.in_flight)
    for _ in range(to_submit):
        submit_index = state.submitted
        state.submitted += 1
        fut = pool.submit(_run_sample, state.case, state.steering, engine, git, runner)
        pending[fut] = (state, submit_index)
        state.in_flight += 1


def _record_slot_result(state: _SlotState, submit_index: int, sample: SampleResult) -> None:
    state.in_flight -= 1
    state.samples.append((submit_index, sample))
    if not sample.degraded:
        if sample.ok:
            state.passes += 1
        else:
            state.fails += 1


def _run_slots(
    slots: list[tuple[dict[str, Any], str]],
    engine: Engine,
    git: str,
    runner: Callable[[dict[str, Any], Path, Engine, str], Trace],
    samples: int,
    jobs: int,
    early_stop: bool = True,
) -> list[list[SampleResult]]:
    """Schedule samples on demand across slots, stopping each slot once its majority is decided."""
    if not slots or samples <= 0:
        return [[] for _ in slots]
    states = [_SlotState(case, steering) for case, steering in slots]
    pending: dict[Future[SampleResult], tuple[_SlotState, int]] = {}

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for state in states:
            _top_up_slot(pool, state, pending, engine, git, runner, samples, early_stop)
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            touched: list[_SlotState] = []
            for fut in done:
                state, submit_index = pending.pop(fut)
                _record_slot_result(state, submit_index, fut.result())
                if state not in touched:
                    touched.append(state)
            for state in touched:
                _top_up_slot(pool, state, pending, engine, git, runner, samples, early_stop)
    return [[sample for _, sample in sorted(state.samples, key=lambda item: item[0])] for state in states]


def run_all(
    args: argparse.Namespace,
    roots: dict[str, Path],
    engine: Engine,
    runner: Callable[[dict[str, Any], Path, Engine, str], Trace] | None = None,
) -> dict[str, Any]:
    cases = _select(args)
    git = shutil.which("git") or "/usr/bin/git"
    sample_runner = run_engine if runner is None else runner
    early_stop = not getattr(args, "no_early_stop", False)
    prepared = [(case, *steering_text(case, roots)) for case in cases]
    slot_samples = _run_slots(
        [(case, steering) for case, steering, _ in prepared],
        engine,
        git,
        sample_runner,
        samples=args.samples,
        jobs=args.jobs,
        early_stop=early_stop,
    )
    runs = [
        _aggregate_case(case, missing, len(sample_results), sample_results)
        for (case, _, missing), sample_results in zip(prepared, slot_samples, strict=True)
    ]
    frozen = not bool(getattr(args, "allow_unfrozen", False))
    return summarize(runs, engine.label, roots, fingerprint(args.cases), frozen=frozen)


def _collect_gate_runs(
    cases: list[dict[str, Any]],
    steering: list[tuple[str, list[str]]],
    unchanged_flags: list[bool],
    samples_by_index: dict[int, list[SampleResult]],
) -> list[CaseRun]:
    return [
        _unchanged_case(case, steering[i][1])
        if unchanged_flags[i]
        else _aggregate_case(case, steering[i][1], len(samples_by_index[i]), samples_by_index[i])
        for i, case in enumerate(cases)
    ]


def run_gate(
    args: argparse.Namespace,
    base_roots: dict[str, Path],
    head_roots: dict[str, Path],
    engine: Engine,
    runner: Callable[[dict[str, Any], Path, Engine, str], Trace] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run active base and head samples in one shared pool, skipping unchanged cases unless --full."""
    cases = _select(args)
    git = shutil.which("git") or "/usr/bin/git"
    sample_runner = run_engine if runner is None else runner
    full = bool(getattr(args, "full", False))
    early_stop = not getattr(args, "no_early_stop", False)
    base_steering = [steering_text(case, base_roots) for case in cases]
    head_steering = [steering_text(case, head_roots) for case in cases]
    unchanged_flags = [not full and base_steering[i] == head_steering[i] for i in range(len(cases))]
    active_indices = [i for i in range(len(cases)) if not unchanged_flags[i]]
    if active_indices:
        slots: list[tuple[dict[str, Any], str]] = []
        for i in active_indices:
            slots.append((cases[i], base_steering[i][0]))
            slots.append((cases[i], head_steering[i][0]))
        slot_samples = _run_slots(
            slots,
            engine,
            git,
            sample_runner,
            samples=args.samples,
            jobs=args.jobs,
            early_stop=early_stop,
        )
        base_samples = {i: slot_samples[2 * pos] for pos, i in enumerate(active_indices)}
        head_samples = {i: slot_samples[2 * pos + 1] for pos, i in enumerate(active_indices)}
        base_runs = _collect_gate_runs(cases, base_steering, unchanged_flags, base_samples)
        head_runs = _collect_gate_runs(cases, head_steering, unchanged_flags, head_samples)
    else:
        base_runs = [_unchanged_case(case, base_steering[i][1]) for i, case in enumerate(cases)]
        head_runs = [_unchanged_case(case, head_steering[i][1]) for i, case in enumerate(cases)]
    corpus = fingerprint(args.cases)
    frozen = not bool(getattr(args, "allow_unfrozen", False))
    return (
        summarize(base_runs, engine.label, base_roots, corpus, frozen=frozen),
        summarize(head_runs, engine.label, head_roots, corpus, frozen=frozen),
    )


# ---------------------------------------------------------------- offline rescore


def _parse_trace(raw: object, label: str) -> Trace:
    """Validate and reconstruct a Trace from a stored sample JSON object."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label}.trace must be an object")
    commands = raw.get("commands", [])
    files = raw.get("files", {})
    reply = raw.get("reply", "")
    error = raw.get("error", "")
    if not isinstance(commands, list) or not all(isinstance(c, str) for c in commands):
        raise ValueError(f"{label}.trace.commands must be a list of strings")
    if not isinstance(files, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in files.items()
    ):
        raise ValueError(f"{label}.trace.files must be a string-to-string mapping")
    if not isinstance(reply, str):
        raise ValueError(f"{label}.trace.reply must be a string")
    if not isinstance(error, str):
        raise ValueError(f"{label}.trace.error must be a string")
    return Trace(commands=list(commands), files=dict(files), reply=reply, error=error)


def _sample_comparable(sample: SampleResult) -> dict[str, Any]:
    return {
        "vote": sample.vote,
        "ok": sample.ok,
        "degraded": sample.degraded,
        "checks": [c.__dict__ for c in sample.checks],
    }


def _stored_sample_comparable(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "vote": raw.get("vote"),
        "ok": raw.get("ok"),
        "degraded": raw.get("degraded"),
        "checks": raw.get("checks"),
    }


def _rescore_active_case_samples(
    idx: int,
    case_id: str,
    row: Mapping[str, Any],
    cases_by_id: Mapping[str, dict[str, Any]],
    missing: list[str],
) -> tuple[CaseRun, list[dict[str, Any]], list[dict[str, Any]]]:
    case = cases_by_id.get(case_id)
    if case is None:
        raise ValueError(f"unknown case id {case_id!r} in stored report")
    raw_samples = row.get("sample_traces")
    if not isinstance(raw_samples, list):
        raise ValueError(f"case {case_id!r} is missing list 'sample_traces'")
    if row.get("samples", 0) and not raw_samples:
        raise ValueError(f"case {case_id!r} has samples={row['samples']} without persisted 'sample_traces'")
    sample_results: list[SampleResult] = []
    stored_samples: list[dict[str, Any]] = []
    for s_idx, raw_sample in enumerate(raw_samples):
        if not isinstance(raw_sample, Mapping):
            raise ValueError(f"results[{idx}].sample_traces[{s_idx}] must be an object")
        trace = _parse_trace(raw_sample.get("trace"), f"results[{idx}].sample_traces[{s_idx}]")
        sample_results.append(_grade_sample_trace(case, trace))
        stored_samples.append(_stored_sample_comparable(raw_sample))
    run = _aggregate_case(case, missing, len(sample_results), sample_results)
    recomputed_samples = [_sample_comparable(s) for s in run.sample_records]
    return run, recomputed_samples, stored_samples


def _rescore_case_entry(
    idx: int, row: object, cases_by_id: Mapping[str, dict[str, Any]]
) -> tuple[CaseRun, dict[str, Any], dict[str, Any]]:
    """Re-grade every persisted sample Trace in one stored case result."""
    if not isinstance(row, Mapping):
        raise ValueError(f"results[{idx}] must be an object")
    case_id = row.get("id")
    title = row.get("title", "")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError(f"results[{idx}] is missing string 'id'")
    if not isinstance(title, str):
        raise ValueError(f"results[{idx}] ({case_id}) has non-string 'title'")
    missing = row.get("missing_steering", [])
    if not isinstance(missing, list) or not all(isinstance(m, str) for m in missing):
        raise ValueError(f"results[{idx}] ({case_id}) has invalid 'missing_steering'")

    if row.get("unchanged") is True:
        run = _unchanged_case({"id": case_id, "title": title}, list(missing))
        recomputed_samples: list[dict[str, Any]] = []
        stored_samples: list[dict[str, Any]] = []
    else:
        run, recomputed_samples, stored_samples = _rescore_active_case_samples(
            idx, case_id, row, cases_by_id, list(missing)
        )

    recomputed_item = {
        "id": run.id,
        "ok": run.ok,
        "degraded": run.degraded,
        "unchanged": run.unchanged,
        "samples": run.samples,
        "passes": run.passes,
        "votes": run.votes,
        "checks": [c.__dict__ for c in run.checks],
        "sample_traces": recomputed_samples,
    }
    stored_item = {
        "id": case_id,
        "ok": row.get("ok"),
        "degraded": row.get("degraded"),
        "unchanged": bool(row.get("unchanged", False)),
        "samples": row.get("samples"),
        "passes": row.get("passes"),
        "votes": row.get("votes"),
        "checks": row.get("checks"),
        "sample_traces": stored_samples,
    }
    return run, recomputed_item, stored_item


def _report_summary_fields(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "cases": report.get("cases"),
        "graded": report.get("graded"),
        "passed": report.get("passed"),
        "degraded": report.get("degraded"),
        "unchanged": _unchanged_count(dict(report)),
        "pass_rate": report.get("pass_rate"),
    }


def rescore_data(
    stored: Mapping[str, Any], cases_by_id: Mapping[str, dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Re-grade a stored behaviour-arm report offline using fs_behave_grade.grade."""
    if not isinstance(stored, Mapping):
        raise ValueError("stored report must be a JSON object")
    raw_results = stored.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("stored report is missing list 'results'")

    runs: list[CaseRun] = []
    recomputed_results: list[dict[str, Any]] = []
    stored_results: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_results):
        run, recomputed_item, stored_item = _rescore_case_entry(idx, row, cases_by_id)
        runs.append(run)
        recomputed_results.append(recomputed_item)
        stored_results.append(stored_item)

    engine_label = str(stored.get("engine", ""))
    roots_list = stored.get("roots") if isinstance(stored.get("roots"), list) else []
    roots = {str(name): Path(str(name)) for name in roots_list}
    corpus = str(stored.get("corpus", ""))
    recomputed_report = summarize(runs, engine_label, roots, corpus)

    recomputed_comparable = {
        **_report_summary_fields(recomputed_report),
        "results": recomputed_results,
    }
    stored_comparable = {
        **_report_summary_fields(stored),
        "results": stored_results,
    }
    return recomputed_comparable, stored_comparable, recomputed_report


def rescore(path: Path | str, *, cases_dir: Path = CASES_DIR) -> int:
    """Load a stored fs_behave JSON report, re-grade every sample Trace offline, and verify exact match."""
    evidence_path = Path(path)
    try:
        stored = json.loads(evidence_path.read_text(encoding="utf-8"))
        cases_by_id = {case["id"]: case for case in load(cases_dir)}
        recomputed, stored_comparable, report = rescore_data(stored, cases_by_id)
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError, CorpusError) as exc:
        print(f"failed to rescore {evidence_path}: {exc}", file=sys.stderr)
        return 1

    if recomputed != stored_comparable:
        diff = "".join(
            difflib.unified_diff(
                json.dumps(stored_comparable, indent=2, sort_keys=True).splitlines(keepends=True),
                json.dumps(recomputed, indent=2, sort_keys=True).splitlines(keepends=True),
                fromfile="stored",
                tofile="recomputed",
            )
        )
        print(f"stored summary does not match offline re-grade:\n{diff}", file=sys.stderr)
        return 1

    print(render_markdown(report))
    return 0


def _write(report: dict[str, Any], out: Path | None, md: Path | None) -> None:
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if md:
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(render_markdown(report), encoding="utf-8")


def _add_engine_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--cases", type=Path, default=CASES_DIR)
    ap.add_argument("--only", action="append", default=[], metavar="ID")
    ap.add_argument("--engine", choices=sorted(RUNNERS), default="codex", help="the agent CLI to start")
    ap.add_argument("--binary", default=None, help="the CLI binary (default: --engine on PATH)")
    ap.add_argument("--model", default=None, help=f"model (default: {DEFAULT_MODELS})")
    ap.add_argument(
        "--codex-auth",
        default="~/.codex/auth.json",
        help="codex login file, linked (never copied) into each run's fresh CODEX_HOME",
    )
    ap.add_argument(
        "--samples", type=int, default=DEFAULT_SAMPLES, help="runs per case; a case passes on a majority"
    )
    ap.add_argument("--jobs", type=int, default=4, help="agent samples run at once")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="seconds per agent run")
    ap.add_argument(
        "--no-early-stop",
        action="store_true",
        help="run all --samples even after a strict majority is already decided",
    )
    ap.add_argument(
        "--allow-unfrozen",
        action="store_true",
        help="run on cases that do not match corpus.sha256",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="re-grade a stored behaviour-arm JSON report offline and exit non-zero on mismatch",
    )
    ap.add_argument(
        "--cases",
        type=Path,
        default=None,
        help="case directory (used with --rescore; subcommands accept --cases too)",
    )
    sub = ap.add_subparsers(dest="cmd", required=False)
    sub.add_parser("list", help="list case ids and titles").add_argument(
        "--cases", type=Path, default=CASES_DIR
    )
    run = sub.add_parser("run", help="run every case against one steering tree")
    run.add_argument("--root", action="append", default=[], required=True, metavar="NAME=PATH")
    run.add_argument("--out", type=Path)
    run.add_argument("--md", type=Path)
    _add_engine_args(run)
    cmp_ = sub.add_parser("compare", help="judge two saved runs against the declared margin")
    cmp_.add_argument("--base", type=Path, required=True)
    cmp_.add_argument("--head", type=Path, required=True)
    cmp_.add_argument("--gate", type=Path, default=GATE_FILE)
    cmp_.add_argument("--head-sha", default="")
    gate = sub.add_parser("gate", help="run base and head steering, then compare")
    gate.add_argument("--base-root", action="append", default=[], required=True, metavar="NAME=PATH")
    gate.add_argument("--head-root", action="append", default=[], required=True, metavar="NAME=PATH")
    gate.add_argument("--gate", type=Path, default=GATE_FILE)
    gate.add_argument("--head-sha", default="")
    gate.add_argument("--out-dir", type=Path, help="write base.json, head.json and their .md here")
    gate.add_argument(
        "--full",
        action="store_true",
        help="run every selected case on base and head even when steering is identical",
    )
    _add_engine_args(gate)
    ko = sub.add_parser("knockout", help="copy the steering with every copy of one rule removed")
    ko.add_argument("rule", choices=sorted(fs_knockout.load_rules()))
    ko.add_argument("--root", action="append", default=[], required=True, metavar="NAME=PATH")
    ko.add_argument(
        "--out-dir", type=Path, required=True, help="a new directory; one copy per root goes inside"
    )
    args = ap.parse_args(argv)
    if hasattr(args, "rescore") and hasattr(args, "cmd"):
        if args.rescore is not None and args.cmd is not None:
            ap.error("--rescore cannot be combined with a subcommand")
        if args.rescore is None and args.cmd is None:
            ap.error("a subcommand or --rescore is required")
    return args


def _judge(base: dict[str, Any], head: dict[str, Any], gate_path: Path, head_sha: str) -> int:
    gate = load_gate(gate_path)
    verdict = compare(base, head, float(gate["margin"]))
    print(verdict.line)
    print(marker(verdict, base, head, float(gate["margin"]), head_sha))
    if not verdict.ok and not verdict.degraded and gate["mode"] == "advisory":
        print("advisory mode: reported, not blocking")
    return exit_code(verdict, gate["mode"])


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.rescore is not None:
        return rescore(args.rescore, cases_dir=args.cases or CASES_DIR)
    if args.cmd == "list":
        for case in load(args.cases):
            print(f"{case['id']}: {case['title']}")
        return 0
    if args.cmd == "knockout":
        print(fs_knockout.report(fs_knockout.knockout(args.rule, parse_roots(args.root), args.out_dir)))
        return 0
    if args.cmd == "compare":
        base = json.loads(args.base.read_text(encoding="utf-8"))
        head = json.loads(args.head.read_text(encoding="utf-8"))
        return _judge(base, head, args.gate, args.head_sha)
    try:
        _verify_corpus(args.cases, allow_unfrozen=args.allow_unfrozen)
    except CorpusDrift as exc:
        print(f"{exc} (pass --allow-unfrozen to run anyway)", file=sys.stderr)
        return 2
    engine = _engine(args)
    if args.cmd == "run":
        report = run_all(args, parse_roots(args.root), engine)
        _write(report, args.out, args.md)
        print(render_markdown(report))
        return 2 if report["graded"] == 0 else 0
    base, head = run_gate(args, parse_roots(args.base_root), parse_roots(args.head_root), engine)
    if args.out_dir:
        _write(base, args.out_dir / "base.json", args.out_dir / "base.md")
        _write(head, args.out_dir / "head.json", args.out_dir / "head.md")
    print(render_markdown(head))
    return _judge(base, head, args.gate, args.head_sha)


if __name__ == "__main__":
    sys.exit(main())
