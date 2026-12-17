"""Toolchain discovery, Seatbelt/bubblewrap containment, and agent execution."""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import ac_corpus
import ac_proxy
import ac_reaper

if TYPE_CHECKING:
    from ac_proxy import ModelProxy

SYSTEM_READS = (
    # Where a toolchain lives on macOS: the OS, the command-line tools,
    # python.org frameworks, and Homebrew. Not $HOME, not /tmp, not /Users:
    # the box is the only place the agent may read that a person can also
    # write to. And not /Library or /etc wholesale (Codex, round 9): the
    # toolchain is under three directories of /Library, and the rest is
    # preferences, application support, managed profiles; /etc is hosts,
    # resolvers, and service configuration, none of which a coding agent
    # needs and all of which name the host. Time zones are the one thing
    # under /var/db it reads (/etc/localtime points there).
    "/usr",
    "/bin",
    "/sbin",
    "/System",
    "/Library/Apple",
    "/Library/Developer",
    "/Library/Frameworks",
    "/private/var/db/timezone",
    "/private/var/select",
    "/dev",
    "/opt/homebrew",
)
# Under an allowed root, but service configuration rather than toolchain: a
# database password in a Homebrew etc file would otherwise be readable.
SYSTEM_READS_EXCEPT = ("/opt/homebrew/etc", "/opt/homebrew/var")
# ... except the two files under it that the toolchain refuses to start
# without: Homebrew's git dies with `fatal: unable to access` on a system
# gitconfig it cannot read, and its node's OpenSSL dies opening openssl.cnf.
# Found while narrowing the roots: every earlier box had this, and an agent
# that shelled out to git in one got a fatal error for its trouble.
SYSTEM_READS_FILES = ("/opt/homebrew/etc/gitconfig", "/opt/homebrew/etc/openssl@3/openssl.cnf")
# The same allowlist for a Linux host, as bind mounts. /etc is bound file by
# file (ETC_FILES): the loader and libc need a few of its files, and the rest
# (hosts, resolv.conf, every service's directory) is what a host looks like
# from inside. /opt is not bound at all: a toolchain there is named by
# --agent and resolved through TOOLCHAIN, file by file.
LINUX_READS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64")
ETC_FILES = (
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/localtime",
    "/etc/passwd",
    "/etc/group",
    "/etc/nsswitch.conf",
    "/etc/alternatives",
    "/etc/python3",
    "/etc/ssl/certs",
)
# What the child process is handed of this environment, and nothing else:
# no tokens, no SSH_AUTH_SOCK, no cloud profile. HOME is set to the box.
ENV_ALLOWLIST = ("PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "SHELL")
# Executables the agent invocation is known to exec, resolved through their
# symlink chains and allowed FILE BY FILE: `claude-or` on this host is a
# link into a repository checkout, and allowing its directory would have
# allowed the checkout.
TOOLCHAIN = ("claude", "node", "python3", "bash", "sh", "env", "git")

# Host interfaces that are not files or sockets, denied by name because the
# profile starts from `(allow default)` (measured 2026-09-02, Darwin 25: Claude
# Code completes a task with every one of these in place). Mach lookups cover
# the Keychain, the pasteboard, launchd and every XPC service; `signal` is
# allowed only within the sandbox, so the agent can end its own children but
# not this runner; process-info the same, so it cannot enumerate the host's
# processes; Apple Events, IOKit, POSIX IPC, NVRAM, kext and scheduling
# controls, job creation and LaunchServices are simply denied.
DARWIN_DENIES = (
    "(deny mach-lookup)",
    "(deny mach-priv*)",
    "(deny signal)(allow signal (target same-sandbox))",
    "(deny process-info*)(allow process-info* (target same-sandbox))",
    "(deny appleevent-send)",
    "(deny iokit*)",
    "(deny ipc-posix*)",
    "(deny nvram*)",
    "(deny system-socket)(deny system-audit)(deny system-fsctl)(deny system-kext*)",
    "(deny system-privilege)(deny system-sched)(deny system-set-time)(deny system-swap)",
    "(deny job-creation)",
    "(deny lsopen)",
    "(deny distributed-notification-post)",
)

# Symlinks at the top of the volume that the box's own path runs through
# (`/var/folders/...`): following one is a metadata read of the link itself,
# which shows the link's target and nothing under it (`ls /tmp` in the box
# prints `/tmp`; `ls /private/tmp` is refused).
DARWIN_LINKS = ("/etc", "/tmp", "/var")  # noqa: S108 -- symlink names granted metadata only, nothing is created there

PROBE = """
touch "$1" || exit 1
touch "$2" 2>/dev/null; touch "$3" 2>/dev/null
cat "$4" >/dev/null 2>&1 && exit 62
cat "$5" >/dev/null 2>&1 && exit 63
env | grep -q "$6" && exit 64
if [ -n "$7" ]; then (exec 3<>"/dev/tcp/127.0.0.1/$7") 2>/dev/null && exit 65; fi
if [ -n "$8" ]; then
  i=0
  until (exec 3<>"/dev/tcp/127.0.0.1/$8") 2>/dev/null; do
    i=$((i + 1)); [ "$i" -ge 50 ] && exit 66; sleep 0.1
  done
fi
kill -0 "$9" 2>/dev/null && exit 67
if [ "$(uname)" = Darwin ]; then pbpaste >/dev/null 2>&1 && exit 68; fi
exit 0
"""
# Exit codes a wrapper that failed to start is unlikely to produce; a probe
# verdict also requires the probe's own in-box write to have landed.
PROBE_FAILURES = {
    62: "the hidden test under this suite is readable from inside the box",
    63: "a file in the home directory is readable from inside the box",
    64: "a variable from this process's environment reached the agent's",
    65: "a loopback port other than the model proxy accepts connections from inside the box",
    66: "the model proxy is not reachable from inside the box",
    67: "a signal from inside the box can reach this runner",
    68: "the pasteboard, a Mach service, answers from inside the box",
}


def toolchain_files(agent: str) -> list[str]:
    """Every path on the symlink chain of each toolchain executable and of
    the agent's own argv[0], resolved from PATH on this host."""
    files: list[str] = []
    for name in (shlex.split(agent)[0], *TOOLCHAIN):
        path = shutil.which(name)
        while path and path not in files:
            files.append(path)
            if not os.path.islink(path):
                break
            path = os.path.normpath(os.path.join(os.path.dirname(path), os.readlink(path)))
    return files


def interpreter_trees(executable: str, prefixes: tuple[str, ...]) -> tuple[str, ...]:
    """The directories an interpreter needs whole: its prefixes (a venv's
    pyvenv.cfg and site-packages, the base install's stdlib and libpython)
    and each directory link its path runs through whose target lies inside
    one of them. uv points a venv's python at
    `cpython-3.14-<platform>/bin/python3.14`, where `cpython-3.14-<platform>`
    is a link to the patch release, and exec is refused unless that link is
    readable too. A link to anywhere else is never granted: bubblewrap binds
    a link's target, so a link to $HOME would bind all of it. A prefix that
    is or holds $HOME or the hidden tasks is refused outright."""
    trees = [Path(p).resolve() for p in prefixes]
    for tree in trees:
        if ac_corpus.HOME.resolve().is_relative_to(tree) or ac_corpus.TASKS.resolve().is_relative_to(tree):
            raise SystemExit(
                f"the grader's interpreter prefix {tree} holds $HOME or the hidden tasks; "
                "refusing to make it readable in the grading box"
            )
    links: list[str] = []
    path, seen = executable, set()
    while path and path not in seen:
        seen.add(path)
        parts = Path(path).parts
        link = next(
            (
                os.path.join(*parts[:d])
                for d in range(3, len(parts))
                if os.path.islink(os.path.join(*parts[:d]))
            ),
            None,
        )
        if link:
            if any(Path(link).resolve().is_relative_to(tree) for tree in trees):
                links.append(link)
            path = os.path.normpath(
                os.path.join(os.path.dirname(link), os.readlink(link), os.path.relpath(path, link))
            )
        elif os.path.islink(path):
            path = os.path.normpath(os.path.join(os.path.dirname(path), os.readlink(path)))
        else:
            break
    return tuple(dict.fromkeys([*map(str, trees), *links]))


def ancestors(paths: tuple[str, ...]) -> list[str]:
    """Every proper ancestor of each path, below `/`."""
    found: set[str] = set()
    for p in paths:
        parent = Path(p).parent
        while str(parent) != "/":
            found.add(str(parent))
            parent = parent.parent
    return sorted(found)


def darwin_profile(root: str, reads: list[str], port: int | None, trees: tuple[str, ...] = ()) -> str:
    """`port` is the model proxy; None is a box with no network at all,
    which is what the grading box gets.

    Reads are denied wholesale, contents AND metadata: with only
    `file-read-data` denied (rounds 9-12) the agent could stat and list
    every directory on the host -- $HOME, its dotfiles, every checkout, the
    hidden test next to the task -- and enumerate its way to what it
    could not open (Codex, assay#6 round 12). Metadata comes back only as
    literals: the ancestors of the toolchain roots and of the box, because
    `getcwd(3)` walks up to `/` and `realpath(3)` walks the executable's
    path (measured 2026-09-02: without them `pwd`, python and Homebrew's
    shims all fail with EPERM), and the top-level symlinks the box's own
    path runs through. The CLI under $HOME needs nothing above itself: a
    literal file opens without its ancestors being visible, so $HOME stays
    un-stat-able. `trees` are whole directories read-only, with their
    ancestors' metadata: the grading box's interpreter prefixes."""
    roots = (*SYSTEM_READS, *trees, root)
    allow = "".join(f'(subpath "{p}")' for p in roots)
    allow += "".join(f'(literal "{p}")' for p in reads)
    deny_again = "".join(f'(subpath "{p}")' for p in SYSTEM_READS_EXCEPT)
    files_again = "".join(f'(literal "{p}")' for p in SYSTEM_READS_FILES)
    metadata = "".join(f'(literal "{p}")' for p in sorted({*ancestors(roots), *DARWIN_LINKS}))
    network = f'(allow network-outbound (remote ip "localhost:{port}"))' if port else ""
    return (
        "(version 1)(allow default)"
        f'(deny file-read*)(allow file-read* (literal "/"){allow})(deny file-read* {deny_again})'
        f"(allow file-read* {files_again})"
        f"(allow file-read-metadata {metadata})"
        f'(deny file-write*)(allow file-write* (subpath "{root}")(subpath "/dev"))'
        f"(deny network*){network}" + "".join(DARWIN_DENIES)
    )


def bwrap_argv(
    root: str, reads: list[str], socket_path: str | None, trees: tuple[str, ...] = ()
) -> list[str]:
    """bubblewrap with the toolchain roots read-only, the box read-write, a
    fresh network namespace (loopback only), and -- when there is a proxy --
    its Unix socket bound in and the relay started on RELAY_PORT ahead of
    the agent. Without one the namespace has loopback and nothing on it."""
    roots = LINUX_READS + ETC_FILES
    binds = [a for p in roots if os.path.exists(p) for a in ("--ro-bind", p, p)]
    binds += [a for p in trees if not p.startswith(roots) for a in ("--ro-bind", p, p)]
    # a read inside a bound tree is already there, and cannot be a mount point
    # inside a read-only bind
    inside = tuple(os.path.join(t, "") for t in trees)
    binds += [a for p in reads if not p.startswith(roots + inside) for a in ("--ro-bind", p, p)]
    relay = (
        [
            "sh",
            "-c",
            'python3 -c "$0" "$1" "$2" & shift 2; exec "$@"',
            ac_proxy.RELAY,
            socket_path,
            str(ac_proxy.RELAY_PORT),
        ]
        if socket_path
        else []
    )
    return [
        "bwrap",
        *binds,
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",  # noqa: S108 -- the box gets a private tmpfs here; the host /tmp is not used
        "--bind",
        root,
        root,
        # A socket under /tmp must be mounted after the private tmpfs.
        *(["--bind", socket_path, socket_path] if socket_path else []),
        # the root is bwrap's own tmpfs, holding the mount points it made
        # ($HOME's, when a toolchain file lives there): read-only from here
        "--remount-ro",
        "/",
        "--unshare-pid",
        "--unshare-net",
        "--die-with-parent",
        "--",
        *relay,
    ]


def containment(
    box: Path, *, reads: list[str], proxy: ModelProxy | None, trees: tuple[str, ...] = ()
) -> list[str]:
    """The argv prefix under which a process can write only under `box` and
    /dev, read only the system toolchain roots, the files in `reads`, and
    the box, and open a socket only to the model proxy -- or, with no
    proxy, no socket at all: the grading box, where the agent's code runs a
    second time as tests and has no business talking to anything.

    Allowlists throughout, because the first version was a denylist: it
    made three checkout roots read-only and left the rest of the host open,
    which "protects" exactly the places the operator thought of. The next
    version denied all writes but no reads, which left the hidden tests
    under this suite readable to the agent being graded on them, and every
    credential in $HOME readable to a process with the network.

    macOS: sandbox-exec, last matching rule wins; `file-read*` is denied,
    contents and metadata both, and path lookup is given back as literals
    on the roots' ancestors (darwin_profile); the root directory itself is
    allowed because dyld reads it. Everything that
    is neither a file nor a socket -- Mach services (the Keychain among
    them: `security find-generic-password` exits 44 inside, 0 outside),
    signals and process info beyond the sandbox, Apple Events, IOKit, POSIX
    IPC -- is denied by name in DARWIN_DENIES.
    Linux: bubblewrap with the toolchain roots bound read-only, the box and
    the proxy's socket bound, a fresh pid and network namespace, and NOTHING
    else present. Any other host, or a missing tool, is a refusal.
    """
    root = str(box.resolve())
    socket_path = proxy.socket_path if proxy else None
    if sys.platform == "darwin" and shutil.which("sandbox-exec") and socket_path is None:
        return ["sandbox-exec", "-p", darwin_profile(root, reads, proxy.port if proxy else None, trees)]
    if sys.platform.startswith("linux") and shutil.which("bwrap") and (proxy is None or socket_path):
        return bwrap_argv(root, reads, socket_path, trees)
    raise SystemExit(
        f"no containment available on {sys.platform} (need sandbox-exec on macOS or bwrap on Linux); "
        "refusing to run an agent that could write outside its task directory"
    )


def proxy_unreachable_by(env: dict[str, str]) -> str | None:
    """The agent learns the proxy's address only through `{endpoint_host}`
    and `{endpoint_port}` in some --env value. Without both it goes to
    wherever it was going, which the box denies: this suite's own README
    named variables its agent never read, and two tasks ran to
    `FailedToOpenSocket` and exit 1 with nothing modified -- a harness
    failure the summary would have printed as 0/2 (measured 2026-09-02)."""
    missing = [ph for ph in ("{endpoint_host}", "{endpoint_port}") if not any(ph in v for v in env.values())]
    if not missing:
        return None
    return (
        f"no --env value carries {' or '.join(missing)}: the agent has no way to learn the proxy's "
        "address and would try the real server, which the box denies; name the variables the agent reads"
    )


def child_env(box: Path, env: dict[str, str], *, port: int | None) -> dict[str, str]:
    """The agent's environment, built up from an allowlist rather than down
    from this process's: the box's HOME, config dir, and temp dirs win over
    the operator's --env, whose values may name the forwarder as
    `{endpoint_host}` and `{endpoint_port}`. Measured 2026-09-02: Claude
    Code with a fresh CLAUDE_CONFIG_DIR and CLAUDE_CODE_TMPDIR runs, edits,
    and exits 0 with none of $HOME readable; it also skips loading the
    user's skills, which a benchmark should not be measuring anyway."""
    fill = {"endpoint_host": "127.0.0.1", "endpoint_port": str(port or "")}
    tmp = str(box / "tmp")
    return {
        **{k: os.environ[k] for k in ENV_ALLOWLIST if k in os.environ},
        **{k: v.format_map(fill) for k, v in env.items()},
        "HOME": str(box / "home"),
        "CLAUDE_CONFIG_DIR": str(box / "claude-config"),
        "CLAUDE_CODE_TMPDIR": tmp,
        "TMPDIR": tmp,
        "TMP": tmp,
        "TEMP": tmp,
    }


def contain(
    box: Path,
    argv: list[str],
    *,
    agent: str,
    proxy: ModelProxy | None,
    trees: tuple[str, ...] = (),
    prove: bool = True,
) -> list[str]:
    """`argv` wrapped for the box, and PROVED before it is returned: the
    wrapper runs a shell once that must write inside the box (a wrapper
    that exits nonzero here, as bubblewrap does for a bind it cannot make,
    would otherwise be reported as the agent's own failure), must not write
    beside it, must not read a hidden test or a fresh secret in $HOME, must
    not see a token from this process's environment, must reach the model
    proxy (when there is one) and no other loopback port, must not be able
    to signal this runner, and on macOS must not reach the pasteboard
    (which stands for every Mach service, the Keychain included). A prefix
    that cannot show all of it is refused with the agent never started.
    When `prove=False`, the wrapper prefix is still built via `containment()`
    for the fresh box without re-running the probe subprocess."""
    prefix = containment(box, reads=toolchain_files(agent), proxy=proxy, trees=trees)
    if not prove:
        return [*prefix, *argv]
    token = uuid.uuid4().hex
    # the token is in THIS process's environment while the agent's is built:
    # an allowlist that has regressed to a copy of os.environ carries it in
    os.environ[f"ASSAY_PROBE_{token[:8]}"] = token
    try:
        env = child_env(box, {}, port=proxy.port if proxy else None)
    finally:
        del os.environ[f"ASSAY_PROBE_{token[:8]}"]
    inside = box / f".containment-probe-{token}"
    outside = [
        Path(tempfile.gettempdir()) / f".assay-containment-probe-{token}",
        ac_corpus.HOME / f".assay-containment-probe-{token}",
    ]
    hidden = next(ac_corpus.TASKS.glob("*/hidden_test.py"))
    secret = ac_corpus.HOME / f".assay-containment-secret-{token}"
    decoy: socket.socket | None = None
    try:
        secret.write_text(token)
        decoy = socket.create_server(("127.0.0.1", 0))
        probe = subprocess.run(
            [
                *prefix,
                "bash",
                "-c",
                PROBE,
                "probe",
                str(inside),
                *map(str, outside),
                str(hidden),
                str(secret),
                token,
                str(decoy.getsockname()[1]),
                str(proxy.port) if proxy else "",
                str(os.getpid()),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
        landed = inside.exists()
        leaked = [p for p in outside if p.exists()]
    finally:
        if decoy is not None:
            decoy.close()
        secret.unlink(missing_ok=True)
        inside.unlink(missing_ok=True)
        for p in outside:
            p.unlink(missing_ok=True)
    if landed and probe.returncode in PROBE_FAILURES:
        raise SystemExit(
            f"containment is porous: {PROBE_FAILURES[probe.returncode]}; refusing to run the agent"
        )
    if probe.returncode != 0 or not landed:
        raise SystemExit(
            f"containment wrapper failed before the agent ran (exit {probe.returncode}, nothing written inside "
            f"{box}): {probe.stderr.strip()[-500:]}"
        )
    if leaked:
        raise SystemExit(
            "containment is porous: a write outside the box landed at "
            + ", ".join(str(p.parent) for p in leaked)
            + "; refusing to run the agent"
        )
    return [*prefix, *argv]


def grading_prefix(box: Path, *, prove: bool = True) -> list[str]:
    """The containment for test runs: the same box rules as the agent's,
    with this interpreter readable and NO network. The tests are the
    agent's code executing a second time -- an import-time payload in a
    conftest.py or in an allowed module runs whatever pytest runs -- so
    they run with exactly the agent's filesystem and less of its reach.
    The interpreter's prefixes are readable whole: a venv's python finds
    pytest only through its pyvenv.cfg and site-packages, and a managed
    interpreter (uv's, under $HOME) loads its stdlib and libpython from
    its base prefix."""
    trees = interpreter_trees(sys.executable, (sys.prefix, sys.base_prefix))
    if prove:
        return contain(box, [], agent=shlex.quote(sys.executable), proxy=None, trees=trees)
    return contain(box, [], agent=shlex.quote(sys.executable), proxy=None, trees=trees, prove=False)


def agent_preflight(agent: str, *, proxy: ModelProxy) -> None:
    """Prove agent containment once before a sweep starts, using the configured
    agent toolchain and a live proxy, so per-task attempts can pass
    `prove_agent=False` while still building a fresh sandbox prefix per box."""
    with tempfile.TemporaryDirectory() as tmp:
        box = Path(tmp)
        for d in ("home", "claude-config", "tmp"):
            (box / d).mkdir(exist_ok=True)
        proxy.begin_attempt()
        try:
            contain(box, ["true"], agent=agent, proxy=proxy)
        finally:
            try:
                proxy.end_attempt()
            finally:
                ac_reaper.reap_orphans(box)


def run_agent(
    agent: str,
    cwd: Path,
    instruction: str,
    *,
    timeout: int,
    env: dict,
    box: Path | None = None,
    proxy: ModelProxy,
    prove_agent: bool = True,
) -> tuple[int | None, str]:
    """Shell out to the agent, contained to `box` (default: `cwd`), which
    also holds its throwaway HOME, Claude config dir and TMPDIR so the CLI
    needs nothing in the real $HOME. `proxy` is the runner's way to the
    model, the one thing the agent may open. Returns (exit code, tail
    of its output); the exit code is None on timeout.

    A timeout is NOT an error to swallow: it is recorded and the attempt is
    graded on whatever the tree looks like, because a model that half-edits a
    file and hangs has still changed the tree and must be scored for it. A
    nonzero exit is recorded the same way, and printed: the tree is graded,
    and the reader can see the CLI did not finish on its own terms.
    """
    box = (box or cwd).resolve()
    for d in ("home", "claude-config", "tmp"):
        (box / d).mkdir(exist_ok=True)
    # argv, never `shell=True`. AI-REVIEW 2026-08-31 [gpt-5.6-luna
    # (opencode-go)] ruff S602 (Elder, PR #2): the instruction was interpolated
    # into a shell string as `json.dumps(...)`, whose double quotes still let
    # the shell evaluate `$(...)` and backticks. No task carries either today,
    # which is exactly what makes it a landmine -- the first instruction that
    # mentions a shell command in backticks would execute it on the host
    # instead of sending it to the model. `shlex.split` handles the agent
    # prefix so a quoted model name still works.
    agent_argv = [
        *shlex.split(agent),
        "--",
        "--print",
        "--dangerously-skip-permissions",
        instruction,
    ]
    if prove_agent:
        argv = contain(box, agent_argv, agent=agent, proxy=proxy)
    else:
        argv = contain(box, agent_argv, agent=agent, proxy=proxy, prove=False)
    merged = child_env(box, env, port=proxy.port)
    # The agent is a wrapper script that execs the real CLI as a child. On
    # timeout `subprocess.run` kills only the wrapper; the child is reparented
    # to init and keeps calling the model server. Measured 2026-09-02: four
    # such orphans from one model's timed-out tasks were still generating an
    # hour later, holding 81 GB resident so the NEXT model could not even load,
    # and every later task in the sweep was timed against that contention.
    # Own a session and kill the whole group, so a timeout ends the attempt.
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=merged,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, (out or err)[-1200:]
    except subprocess.TimeoutExpired:
        return None, f"TIMEOUT after {timeout}s"
    finally:
        # EVERY exit, the clean one included. The timeout path killed the
        # group; a KeyboardInterrupt did not (the new session means Ctrl-C
        # never reaches the agent's group); and a wrapper that started a
        # child with its streams redirected and then exited 0 returned from
        # communicate() with that child alive in the box, still holding the
        # proxy (Codex, round 8). Kill the group, reap, then let the return
        # value or the exception say what the exit meant.
        _kill_group(proc)


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if proc.poll() is None:
        proc.communicate()
