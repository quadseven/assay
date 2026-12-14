"""Verify CLI examples in root README.md, suites/README.md, and suites/*/README.md work under uv run python.

Every fenced shell block in a scanned README should be copy-pasteable from the
repository root after `uv sync --locked`:
- directory changes (`cd ...`) are tracked per fenced block starting at repo root
- Python invocations must use `uv run python` (never bare `python` or `python3`),
  except for `python3 tools/leakscan.py` in root `README.md` which must match
  `.github/workflows/ci.yml`
- every referenced `.py` script must exist at the resolved path
- every referenced `.py` script must exit 0 on `--help` under `uv run python`
  with no network access, API keys, or model server
"""

from __future__ import annotations

import re
import shlex
import subprocess
import unittest
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUITES_DIR = ROOT / "suites"
SHELL_FENCE_LANGS = {"", "sh", "bash", "shell", "zsh", "console"}
PYTHON_BINS = {"python", "python3"}
UV_RUN_VALUE_FLAGS = {
    "--directory",
    "--extra",
    "--group",
    "--project",
    "--python",
    "--with",
    "--with-requirements",
    "-p",
}
ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
# Bare `python3` commands that intentionally match `.github/workflows/ci.yml`
# (verified by `tests/test_readme_standard.py::test_run_and_test_matches_ci`).
BARE_PYTHON_ALLOWED: frozenset[tuple[Path, str]] = frozenset(
    {
        (Path("README.md"), "tools/leakscan.py"),
    }
)


@dataclass(frozen=True)
class PythonInvocation:
    readme: Path
    block_index: int
    cwd: Path
    command: str
    uses_uv_run: bool
    script_arg: str | None
    script_path: Path | None


def _iter_shell_blocks(text: str) -> list[str]:
    """Extract fenced shell blocks (unmarked or shell-tagged) from Markdown."""
    blocks: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    keep = False
    current: list[str] = []

    for line in text.splitlines():
        stripped = line.lstrip()
        if not in_fence:
            match = re.match(r"^(`{3,}|~{3,})(.*)$", stripped)
            if match:
                marker, info = match.groups()
                lang = info.strip().split()[0].lower() if info.strip() else ""
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                keep = lang in SHELL_FENCE_LANGS
                current = []
        else:
            close_match = re.match(rf"^{re.escape(fence_char)}{{{fence_len},}}\s*$", stripped)
            if close_match:
                if keep:
                    blocks.append("\n".join(current))
                in_fence = False
                current = []
            elif keep:
                current.append(line)
    return blocks


def _join_continuations(block: str) -> list[str]:
    """Join backslash-continued lines and drop blank lines and comment lines."""
    commands: list[str] = []
    buf: list[str] = []

    for raw in block.splitlines():
        line = raw.strip()
        if not buf:
            if not line or line.startswith("#"):
                continue
        if line.endswith("\\") and not line.endswith("\\\\"):
            buf.append(line[:-1].rstrip())
        else:
            buf.append(line)
            joined = " ".join(part for part in buf if part)
            if joined:
                commands.append(joined)
            buf = []

    if buf:
        joined = " ".join(part for part in buf if part)
        if joined:
            commands.append(joined)
    return commands


def _consume_env_value(text: str, pos: int) -> int:
    """Advance past a single shell env-var value (quotes, <...>, $(...), or bare)."""
    n = len(text)
    while pos < n and not text[pos].isspace():
        ch = text[pos]
        if ch == "'":
            end = text.find("'", pos + 1)
            pos = n if end == -1 else end + 1
        elif ch == '"':
            pos += 1
            while pos < n:
                if text[pos] == "\\" and pos + 1 < n:
                    pos += 2
                elif text[pos] == '"':
                    pos += 1
                    break
                else:
                    pos += 1
        elif ch == "<":
            end = text.find(">", pos + 1)
            pos = n if end == -1 else end + 1
        elif ch == "$" and pos + 1 < n and text[pos + 1] == "(":
            depth = 1
            pos += 2
            while pos < n and depth > 0:
                c = text[pos]
                if c == "'":
                    end = text.find("'", pos + 1)
                    pos = n if end == -1 else end + 1
                elif c == '"':
                    pos += 1
                    while pos < n and text[pos] != '"':
                        pos += 2 if text[pos] == "\\" and pos + 1 < n else 1
                    pos = min(pos + 1, n)
                elif c == "(":
                    depth += 1
                    pos += 1
                elif c == ")":
                    depth -= 1
                    pos += 1
                else:
                    pos += 1
        else:
            pos += 1
    return pos


def _strip_env_prefixes(cmd: str) -> str:
    """Strip leading `VAR=VALUE ` environment assignments from a shell command."""
    pos = 0
    n = len(cmd)
    while pos < n:
        while pos < n and cmd[pos].isspace():
            pos += 1
        match = ENV_NAME_RE.match(cmd, pos)
        if not match:
            break
        after_val = _consume_env_value(cmd, match.end())
        if after_val < n and cmd[after_val].isspace():
            pos = after_val
        else:
            break
    return cmd[pos:].lstrip()


def _tokenize(cmd: str) -> list[str]:
    """Tokenize a shell command while respecting quotes and inline comments."""
    try:
        return shlex.split(cmd, comments=True)
    except ValueError:
        return cmd.split("#", 1)[0].split()


def _extract_script_arg(tokens: list[str], start_idx: int) -> str | None:
    """Return the `.py` script path argument after `python`/`python3`, if any."""
    i = start_idx
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-c", "-m"):
            return None
        if tok in ("-W", "-X"):
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        return tok if tok.endswith(".py") else None
    return None


def _parse_shell_block(
    block: str,
    readme: Path,
    block_index: int,
    root: Path = ROOT,
) -> list[PythonInvocation]:
    """Parse Python invocations from one fenced shell block, tracking `cd`."""
    invocations: list[PythonInvocation] = []
    cwd = root

    for cmd in _join_continuations(block):
        stripped = _strip_env_prefixes(cmd)
        tokens = _tokenize(stripped)
        if not tokens:
            continue

        if tokens[0] == "cd" and len(tokens) >= 2:
            cwd = (cwd / tokens[1]).resolve()
            continue

        if tokens[0] in PYTHON_BINS:
            script_arg = _extract_script_arg(tokens, 1)
            script_path = (cwd / script_arg).resolve() if script_arg else None
            invocations.append(
                PythonInvocation(
                    readme=readme,
                    block_index=block_index,
                    cwd=cwd,
                    command=cmd,
                    uses_uv_run=False,
                    script_arg=script_arg,
                    script_path=script_path,
                )
            )
            continue

        if len(tokens) >= 3 and tokens[0] == "uv" and tokens[1] == "run":
            i = 2
            while i < len(tokens) and tokens[i].startswith("-"):
                flag = tokens[i]
                if flag in UV_RUN_VALUE_FLAGS:
                    i += 2
                else:
                    i += 1
            if i < len(tokens) and tokens[i] in PYTHON_BINS:
                script_arg = _extract_script_arg(tokens, i + 1)
                script_path = (cwd / script_arg).resolve() if script_arg else None
                invocations.append(
                    PythonInvocation(
                        readme=readme,
                        block_index=block_index,
                        cwd=cwd,
                        command=cmd,
                        uses_uv_run=True,
                        script_arg=script_arg,
                        script_path=script_path,
                    )
                )

    return invocations


def _is_bare_python_allowed(inv: PythonInvocation) -> bool:
    """Return True only for documented bare `python3` commands pinned to CI."""
    if inv.script_arg is None or inv.cwd != ROOT:
        return False
    rel_readme = inv.readme.relative_to(ROOT)
    return (rel_readme, inv.script_arg) in BARE_PYTHON_ALLOWED and inv.command.lstrip().startswith("python3 ")


def _collect_suite_invocations() -> list[PythonInvocation]:
    """Collect all Python invocations across root README.md, suites/README.md, and suites/*/README.md."""
    invocations: list[PythonInvocation] = []
    readmes = [ROOT / "README.md", SUITES_DIR / "README.md", *sorted(SUITES_DIR.glob("*/README.md"))]
    for readme in readmes:
        text = readme.read_text(encoding="utf-8")
        for idx, block in enumerate(_iter_shell_blocks(text), 1):
            invocations.extend(_parse_shell_block(block, readme, idx))
    return invocations


class SuiteReadmeCliParserTest(unittest.TestCase):
    def test_detects_bare_python_and_python3(self):
        block = "\n".join(
            [
                "python suites/review_quality/rq_runner.py --reps 2",
                "OPENCODE_GO_API_KEY=... python3 suites/review_quality/rq_runner.py --rows x.json",
            ]
        )
        invs = _parse_shell_block(block, Path("README.md"), 1)
        self.assertEqual(len(invs), 2)
        self.assertTrue(all(not inv.uses_uv_run for inv in invs))
        self.assertEqual(invs[0].script_path, (ROOT / "suites/review_quality/rq_runner.py").resolve())

    def test_tracks_cd_and_line_continuations(self):
        block = "\n".join(
            [
                "# leading comment",
                "cd suites/persona_chat",
                "uv run python probe.py \\",
                "  --url http://example.com:8000 \\",
                "  --model test-model   # inline comment",
            ]
        )
        invs = _parse_shell_block(block, Path("README.md"), 1)
        self.assertEqual(len(invs), 1)
        self.assertTrue(invs[0].uses_uv_run)
        self.assertEqual(invs[0].cwd, (ROOT / "suites/persona_chat").resolve())
        self.assertEqual(invs[0].script_path, (ROOT / "suites/persona_chat/probe.py").resolve())

    def test_handles_env_prefixes_with_spaces_and_command_substitution(self):
        block = "\n".join(
            [
                "cd suites/nutrition",
                "PROMPTFOO_PYTHON=$(uv run python -c 'import sys; print(sys.executable)') \\",
                "POOLSIDE_API_KEY=<your Poolside API key> \\",
                "  npx --yes promptfoo@0.121.11 eval",
                "LR_GATEWAY_URL=<gateway base url> uv run python ../pr_review/prr_replay.py --live",
            ]
        )
        invs = _parse_shell_block(block, Path("README.md"), 1)
        self.assertEqual(len(invs), 1)
        self.assertTrue(invs[0].uses_uv_run)
        self.assertEqual(invs[0].script_path, (ROOT / "suites/pr_review/prr_replay.py").resolve())

    def test_ignores_non_shell_fences(self):
        md = "```text\npython fake.py\n```\n```sh\nuv run python suites/review_quality/rq_runner.py\n```\n"
        blocks = _iter_shell_blocks(md)
        self.assertEqual(len(blocks), 1)
        invs = _parse_shell_block(blocks[0], Path("README.md"), 1)
        self.assertEqual(len(invs), 1)
        self.assertTrue(invs[0].uses_uv_run)

    def test_bare_python_allowlist_only_permits_root_readme_leakscan(self):
        allowed = _parse_shell_block("python3 tools/leakscan.py --selftest", ROOT / "README.md", 1)[0]
        self.assertTrue(_is_bare_python_allowed(allowed))

        disallowed_cases = [
            ("python tools/leakscan.py --selftest", ROOT / "README.md"),
            ("python3 tools/scoreboard.py --write", ROOT / "README.md"),
            ("python3 tools/scoreboard.py --write", SUITES_DIR / "README.md"),
            ("python3 tools/leakscan.py .", SUITES_DIR / "README.md"),
        ]
        for cmd, readme in disallowed_cases:
            with self.subTest(cmd=cmd, readme=str(readme.relative_to(ROOT))):
                inv = _parse_shell_block(cmd, readme, 1)[0]
                self.assertFalse(_is_bare_python_allowed(inv))


class SuiteReadmeCliTest(unittest.TestCase):
    def test_every_suite_readme_command_uses_uv_run_and_resolves_script(self):
        invocations = _collect_suite_invocations()
        self.assertTrue(invocations, "expected at least one Python command in scanned READMEs")

        readmes_covered = {inv.readme.relative_to(ROOT) for inv in invocations}
        self.assertIn(Path("README.md"), readmes_covered)
        self.assertIn(Path("suites/README.md"), readmes_covered)

        suites_covered = {inv.readme.parent.name for inv in invocations}
        for required_suite in (
            "review_quality",
            "agentic_coding",
            "pr_review",
            "lane_review",
            "persona_chat",
        ):
            self.assertIn(required_suite, suites_covered)

        for inv in invocations:
            rel_readme = inv.readme.relative_to(ROOT)
            with self.subTest(readme=str(rel_readme), block=inv.block_index, command=inv.command):
                self.assertTrue(
                    inv.uses_uv_run or _is_bare_python_allowed(inv),
                    f"{rel_readme} block {inv.block_index} uses bare python/python3; "
                    f"use `uv run python`: {inv.command}",
                )
                if inv.script_arg is not None:
                    self.assertIsNotNone(inv.script_path)
                    self.assertTrue(
                        inv.script_path.is_file(),
                        f"{rel_readme} block {inv.block_index}: script {inv.script_arg!r} "
                        f"not found from {inv.cwd.relative_to(ROOT)} (resolved {inv.script_path})",
                    )

    def test_every_referenced_script_help_exits_zero(self):
        invocations = _collect_suite_invocations()
        seen: dict[tuple[Path, str], PythonInvocation] = {}
        for inv in invocations:
            if inv.script_arg is not None and inv.script_path is not None and inv.script_path.is_file():
                seen.setdefault((inv.cwd, inv.script_arg), inv)

        self.assertTrue(seen, "expected at least one referenced Python script in scanned READMEs")
        self.assertIn((ROOT, "tools/scoreboard.py"), seen)
        self.assertIn((ROOT, "tools/leakscan.py"), seen)

        for (cwd, script_arg), inv in sorted(seen.items()):
            rel_readme = inv.readme.relative_to(ROOT)
            with self.subTest(readme=str(rel_readme), cwd=str(cwd.relative_to(ROOT)), script=script_arg):
                proc = subprocess.run(
                    ["uv", "run", "--offline", "python", script_arg, "--help"],
                    cwd=cwd,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"`uv run python {script_arg} --help` failed in {cwd.relative_to(ROOT)} "
                    f"(exit {proc.returncode}):\nstdout: {proc.stdout}\nstderr: {proc.stderr}",
                )


if __name__ == "__main__":
    unittest.main()
