"""Shared stdlib-only helpers for documentation, AST, Markdown, and shell guards.

Consolidates repository discovery, AST extraction, token-boundary matching,
Markdown heading/anchor parsing, and compound shell parsing so every doc guard
test module shares one implementation with zero third-party dependencies.
"""

from __future__ import annotations

import ast
import re
import shlex
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Public quadseven repositories that documentation is permitted to link to.
PUBLIC_REPOS = frozenset({"assay", "infra-public"})

# Non-user / internal environment variables excluded from README config gates.
# - LOOM_GATES_CONTAINER: internal guard set by the loom_gates container image (lg_guard.py).
# - PATH: standard OS binary search path.
EXCLUDED_CONFIG_ENV_VARS = frozenset({"LOOM_GATES_CONTAINER", "PATH"})

# Internal container adapter scripts invoked by lg_replay.py inside the
# replay container rather than directly by users.
EXCLUDED_CONFIG_PATHS = ("suites/loom_gates/adapters/",)

# Explicit allowlist of shared cross-suite / optional telemetry / cloud provider
# environment variables that may be documented in root README.md as a fallback
# for per-suite AST parity checks. Suite-specific env vars and all required CLI
# flags must be documented in each suite's own README.md.
SHARED_ROOT_ENV_VARS = frozenset(
    {
        # Optional Datadog LLM Observability telemetry (root README.md Configuration).
        "DD_API_KEY",
        "DD_LLMOBS_ENABLED",
        "DD_LLMOBS_ML_APP",
        "DD_SITE",
        # Cloud provider API keys and request attribution (root README.md Configuration).
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENROUTER_REFERER",
        "POOLSIDE_API_KEY",
    }
)

_PROVIDER_KEY_FIELDS = frozenset({"api_key_env", "key_env"})

SHELL_FENCE_LANGS = frozenset({"", "sh", "bash", "shell", "zsh", "console"})
PYTHON_BINS = frozenset({"python", "python3"})
UV_RUN_VALUE_FLAGS = frozenset(
    {
        "--directory",
        "--extra",
        "--group",
        "--project",
        "--python",
        "--with",
        "--with-requirements",
        "-p",
    }
)
_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
_HELP_FLAG_RE = re.compile(r"(?<![A-Za-z0-9_-])(--[A-Za-z0-9][A-Za-z0-9_-]*|-[A-Za-z])(?![A-Za-z0-9_-])")


@dataclass(frozen=True)
class CliSpec:
    """CLI flags and subcommands statically extracted from a Python script's AST."""

    flags: frozenset[str]
    subcommands: frozenset[str]


@dataclass(frozen=True)
class ShellCommand:
    """One parsed command segment from a fenced shell block with tracked `cwd`."""

    cwd: Path
    raw_command: str
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class PythonInvocation:
    """One Python invocation parsed from a fenced shell block."""

    readme: Path
    block_index: int
    cwd: Path
    command: str
    uses_uv_run: bool
    script_arg: str | None
    script_path: Path | None
    script_args: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Repository & suite discovery
# ---------------------------------------------------------------------------


def discover_suite_dirs(root: Path = ROOT) -> list[str]:
    """Return sorted suite directory names under `suites/`."""
    suites_dir = root / "suites"
    if not suites_dir.is_dir():
        return []
    return sorted(
        p.name
        for p in suites_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".") and not p.name.startswith("__")
    )


def discover_suite_readmes(root: Path = ROOT) -> list[Path]:
    """Return `suites/README.md` (if present) and every `suites/<name>/README.md`."""
    readmes: list[Path] = []
    index_readme = root / "suites" / "README.md"
    if index_readme.is_file():
        readmes.append(index_readme)
    for name in discover_suite_dirs(root):
        readme = root / "suites" / name / "README.md"
        if readme.is_file():
            readmes.append(readme)
    return readmes


def iter_entrypoint_files(
    root: Path = ROOT,
    excluded_prefixes: tuple[str, ...] = EXCLUDED_CONFIG_PATHS,
) -> list[Path]:
    """Return sorted Python files under `suites/` and `tools/`, excluding internal adapters."""
    files: list[Path] = []
    for base in ("suites", "tools"):
        base_dir = root / base
        if not base_dir.is_dir():
            continue
        for path in sorted(base_dir.rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if any(rel.startswith(prefix) for prefix in excluded_prefixes):
                continue
            files.append(path)
    return files


def iter_suite_scripts(
    root: Path,
    suite_name: str,
    excluded_prefixes: tuple[str, ...] = EXCLUDED_CONFIG_PATHS,
) -> list[Path]:
    """Return sorted Python files for a single suite, excluding internal adapters."""
    suite_dir = root / "suites" / suite_name
    if not suite_dir.is_dir():
        return []
    scripts: list[Path] = []
    for path in sorted(suite_dir.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if any(rel.startswith(prefix) for prefix in excluded_prefixes):
            continue
        scripts.append(path)
    return scripts


def load_pyproject_pythonpath(root: Path = ROOT) -> list[str]:
    """Return `[tool.pytest.ini_options].pythonpath` entries from `pyproject.toml`."""
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    entries = data.get("tool", {}).get("pytest", {}).get("ini_options", {}).get("pythonpath", [])
    return [str(entry) for entry in entries]


# ---------------------------------------------------------------------------
# Token-boundary matching
# ---------------------------------------------------------------------------


def contains_setting_token(text: str, setting: str) -> bool:
    """Return True if `setting` appears in `text` at whole-token boundaries.

    Prevents prefix/suffix collisions such as `--root` matching `--base-root`
    or `--out` matching `--out-dir`, and `DD_SITE` matching `DD_SITE_URL`.
    """
    if not setting:
        return False
    if setting.startswith("-"):
        pattern = rf"(?<![A-Za-z0-9_-]){re.escape(setting)}(?![A-Za-z0-9_-])"
    else:
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(setting)}(?![A-Za-z0-9_])"
    return re.search(pattern, text) is not None


# ---------------------------------------------------------------------------
# AST extraction
# ---------------------------------------------------------------------------


def _is_os_environ(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def extract_literal_env_reads(tree: ast.AST) -> set[str]:
    """Extract literal environment variable names read via `os.getenv` / `os.environ`."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            is_getenv = (
                node.func.attr == "getenv"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "os"
            )
            is_environ_get = node.func.attr == "get" and _is_os_environ(node.func.value)
            if (
                (is_getenv or is_environ_get)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                found.add(node.args[0].value)
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and _is_os_environ(node.value)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            found.add(node.slice.value)
        elif (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
        ):
            for op, comp in zip(node.ops, node.comparators, strict=True):
                if isinstance(op, (ast.In, ast.NotIn)) and _is_os_environ(comp):
                    found.add(node.left.value)
    return found


def extract_provider_env_keys(tree: ast.AST) -> set[str]:
    """Extract env var names from structured provider key tables (`api_key_env` / `key_env`)."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if (
                    kw.arg in _PROVIDER_KEY_FIELDS
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    found.add(kw.value.value)
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(key, ast.Constant)
                    and key.value in _PROVIDER_KEY_FIELDS
                    and isinstance(value, ast.Constant)
                    and isinstance(value.value, str)
                ):
                    found.add(value.value)
    return found


def extract_required_cli_flags(tree: ast.AST) -> set[str]:
    """Extract CLI flags from `add_argument(..., required=True)` calls."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != "add_argument":
            continue
        if not any(
            kw.arg == "required" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in node.keywords
        ):
            continue
        flags = [
            arg.value
            for arg in node.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-")
        ]
        if flags:
            long_flags = [f for f in flags if f.startswith("--")]
            found.add(long_flags[0] if long_flags else flags[0])
    return found


def _collect_add_parser_subcommands(node: ast.Call, subcommands: set[str]) -> None:
    """Collect subcommand name and aliases from an `add_parser(...)` AST call."""
    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        subcommands.add(node.args[0].value)
    for kw in node.keywords:
        if kw.arg == "aliases" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
            for elt in kw.value.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    subcommands.add(elt.value)


def extract_cli_spec(tree: ast.AST) -> CliSpec:
    """Extract all `add_argument` flags and `add_parser` subcommands from an AST."""
    flags: set[str] = {"-h", "--help"}
    subcommands: set[str] = set()

    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                    flags.add(arg.value)
        elif node.func.attr == "add_parser":
            _collect_add_parser_subcommands(node, subcommands)

    return CliSpec(flags=frozenset(flags), subcommands=frozenset(subcommands))


def extract_help_flags(help_text: str) -> set[str]:
    """Parse CLI flag tokens (`--flag`, `-f`) from `--help` output."""
    return set(_HELP_FLAG_RE.findall(help_text))


def run_script_help(cwd: Path, script_arg: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    """Run `uv run --offline python <script_arg> --help` without side effects."""
    return subprocess.run(
        ["uv", "run", "--offline", "python", script_arg, "--help"],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


# ---------------------------------------------------------------------------
# Markdown parsing & GitHub-style heading anchors
# ---------------------------------------------------------------------------


def strip_fenced_blocks(text: str) -> str:
    """Return Markdown text with fenced code blocks removed."""
    lines: list[str] = []
    fenced = False
    fence_char = ""
    fence_len = 0

    for line in text.splitlines():
        stripped = line.lstrip()
        if not fenced:
            match = re.match(r"^(`{3,}|~{3,})", stripped)
            if match:
                fenced = True
                fence_char = match.group(1)[0]
                fence_len = len(match.group(1))
                continue
            lines.append(line)
        else:
            if re.match(rf"^{re.escape(fence_char)}{{{fence_len},}}\s*$", stripped):
                fenced = False
    return "\n".join(lines)


def extract_sections(text: str) -> dict[str, str]:
    """Map each `## ` heading to its verbatim body (including fenced code blocks).

    Fence state is tracked only so `## ` lines inside fenced code blocks are
    not treated as section headings; callers (such as Mermaid fence checks and
    CI command checks) expect fenced code blocks and their delimiter lines to
    remain intact in the returned section body.
    """
    out: dict[str, list[str]] = {}
    current: str | None = None
    fenced = False
    fence_char = ""
    fence_len = 0

    for line in text.splitlines():
        stripped = line.lstrip()
        if not fenced:
            match = re.match(r"^(`{3,}|~{3,})", stripped)
            if match:
                fenced = True
                fence_char = match.group(1)[0]
                fence_len = len(match.group(1))
        elif re.match(rf"^{re.escape(fence_char)}{{{fence_len},}}\s*$", stripped):
            fenced = False

        if not fenced and line.startswith("## "):
            current = line[3:].strip()
            out[current] = []
        elif current is not None:
            out[current].append(line)
    return {k: "\n".join(v) for k, v in out.items()}


def github_heading_slug(heading: str) -> str:
    """Convert a Markdown heading string into a GitHub-style `#anchor` slug."""
    s = heading.strip()
    # Unwrap inline Markdown links `[text](url)` and inline code spans `` `code` ``.
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = s.lower()
    # Keep word chars (letters, digits, underscore), whitespace, and hyphens.
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"\s", "-", s)
    return s


def extract_heading_slugs(text: str) -> set[str]:
    """Extract all GitHub-style heading slugs from Markdown text (skipping fences)."""
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    prose = strip_fenced_blocks(text)
    for line in prose.splitlines():
        match = _HEADING_RE.match(line)
        if not match:
            continue
        base = github_heading_slug(match.group(1))
        if not base:
            continue
        seen = counts.get(base, 0)
        counts[base] = seen + 1
        slugs.add(base if seen == 0 else f"{base}-{seen}")
    return slugs


def iter_shell_blocks(text: str) -> list[str]:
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


# ---------------------------------------------------------------------------
# Shell parsing (compound commands & `cd` tracking)
# ---------------------------------------------------------------------------


def join_shell_continuations(block: str) -> list[str]:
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


def _flush_segment(buf: list[str], segments: list[str]) -> None:
    """Append the trimmed segment buffer to `segments` if non-empty and clear `buf`."""
    seg = "".join(buf).strip()
    if seg:
        segments.append(seg)
    buf.clear()


def _consume_quoted_segment_char(
    cmd: str,
    i: int,
    buf: list[str],
    in_single: bool,
    in_double: bool,
) -> tuple[int, bool, bool]:
    """Consume one character (or escape pair) while inside single or double quotes."""
    ch = cmd[i]
    if in_single:
        buf.append(ch)
        return i + 1, ch != "'", in_double
    if ch == "\\" and i + 1 < len(cmd):
        buf.append(cmd[i : i + 2])
        return i + 2, in_single, in_double
    buf.append(ch)
    return i + 1, in_single, ch != '"'


def _split_operator_width(cmd: str, i: int) -> int:
    """Return separator width (1 for `;`, 2 for `&&`/`||`), or 0 if `cmd[i:]` is not a separator."""
    ch = cmd[i]
    if ch == ";":
        return 1
    if i + 1 < len(cmd) and ((ch == "&" and cmd[i + 1] == "&") or (ch == "|" and cmd[i + 1] == "|")):
        return 2
    return 0


def split_shell_segments(cmd: str) -> list[str]:
    """Split a shell command on unquoted `&&`, `||`, and `;`, respecting quotes and `$(...)`."""
    segments: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(cmd)
    in_single = False
    in_double = False
    subst_depth = 0

    while i < n:
        if in_single or in_double:
            i, in_single, in_double = _consume_quoted_segment_char(cmd, i, buf, in_single, in_double)
            continue

        ch = cmd[i]
        if ch == "\\" and i + 1 < n:
            buf.append(cmd[i : i + 2])
            i += 2
            continue
        if ch in ("'", '"'):
            in_single = ch == "'"
            in_double = ch == '"'
            buf.append(ch)
            i += 1
            continue
        if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
            subst_depth += 1
            buf.append("$(")
            i += 2
            continue
        if subst_depth > 0:
            subst_depth += 1 if ch == "(" else (-1 if ch == ")" else 0)
            buf.append(ch)
            i += 1
            continue
        if ch == "#" and (i == 0 or cmd[i - 1].isspace()):
            break

        sep_width = _split_operator_width(cmd, i)
        if sep_width:
            _flush_segment(buf, segments)
            i += sep_width
            continue

        buf.append(ch)
        i += 1

    _flush_segment(buf, segments)
    return segments


def _consume_double_quoted(text: str, pos: int) -> int:
    """Advance from an opening `"` to the index immediately past its matching closing `"`."""
    n = len(text)
    pos += 1
    while pos < n:
        if text[pos] == "\\" and pos + 1 < n:
            pos += 2
        elif text[pos] == '"':
            return pos + 1
        else:
            pos += 1
    return pos


def _consume_command_subst(text: str, pos: int) -> int:
    """Advance from `$(` to the index immediately past its matching `)`."""
    n = len(text)
    depth = 1
    pos += 2
    while pos < n and depth > 0:
        c = text[pos]
        if c == "'":
            end = text.find("'", pos + 1)
            pos = n if end == -1 else end + 1
        elif c == '"':
            pos = _consume_double_quoted(text, pos)
        elif c == "(":
            depth += 1
            pos += 1
        elif c == ")":
            depth -= 1
            pos += 1
        else:
            pos += 1
    return pos


def _consume_env_value(text: str, pos: int) -> int:
    """Advance past a single shell env-var value (quotes, <...>, $(...), or bare)."""
    n = len(text)
    while pos < n and not text[pos].isspace():
        ch = text[pos]
        if ch == "'":
            end = text.find("'", pos + 1)
            pos = n if end == -1 else end + 1
        elif ch == '"':
            pos = _consume_double_quoted(text, pos)
        elif ch == "<":
            end = text.find(">", pos + 1)
            pos = n if end == -1 else end + 1
        elif ch == "$" and pos + 1 < n and text[pos + 1] == "(":
            pos = _consume_command_subst(text, pos)
        else:
            pos += 1
    return pos


def strip_env_prefixes(cmd: str) -> str:
    """Strip leading `VAR=VALUE ` environment assignments from a shell command."""
    pos = 0
    n = len(cmd)
    while pos < n:
        while pos < n and cmd[pos].isspace():
            pos += 1
        match = _ENV_NAME_RE.match(cmd, pos)
        if not match:
            break
        after_val = _consume_env_value(cmd, match.end())
        if after_val < n and cmd[after_val].isspace():
            pos = after_val
        else:
            break
    return cmd[pos:].lstrip()


def tokenize_shell(cmd: str) -> list[str]:
    """Tokenize a shell command while respecting quotes and inline comments."""
    try:
        return shlex.split(cmd, comments=True)
    except ValueError:
        return cmd.split("#", 1)[0].split()


def iter_shell_commands(block: str, root: Path = ROOT) -> list[ShellCommand]:
    """Parse shell commands from a fenced block, splitting compound operators and tracking `cd`."""
    commands: list[ShellCommand] = []
    cwd = root.resolve()

    for line in join_shell_continuations(block):
        for segment in split_shell_segments(line):
            stripped = strip_env_prefixes(segment)
            tokens = tokenize_shell(stripped)
            if not tokens:
                continue
            if tokens[0] == "cd" and len(tokens) >= 2:
                cwd = (cwd / tokens[1]).resolve()
                commands.append(ShellCommand(cwd=cwd, raw_command=segment, tokens=tuple(tokens)))
                continue
            commands.append(ShellCommand(cwd=cwd, raw_command=segment, tokens=tuple(tokens)))
    return commands


def _extract_script_arg_and_rest(
    tokens: tuple[str, ...], start_idx: int
) -> tuple[str | None, tuple[str, ...]]:
    """Return `(script_arg, trailing_args)` after `python`/`python3`, if a `.py` script is invoked."""
    i = start_idx
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-c", "-m"):
            return None, ()
        if tok in ("-W", "-X"):
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        if tok.endswith(".py"):
            return tok, tokens[i + 1 :]
        return None, ()
    return None, ()


def parse_shell_block(
    block: str,
    readme: Path,
    block_index: int,
    root: Path = ROOT,
) -> list[PythonInvocation]:
    """Parse Python invocations from one fenced shell block, tracking `cd` across compound segments."""
    invocations: list[PythonInvocation] = []

    for cmd in iter_shell_commands(block, root=root):
        tokens = cmd.tokens
        if not tokens or tokens[0] == "cd":
            continue

        if tokens[0] in PYTHON_BINS:
            script_arg, script_args = _extract_script_arg_and_rest(tokens, 1)
            script_path = (cmd.cwd / script_arg).resolve() if script_arg else None
            invocations.append(
                PythonInvocation(
                    readme=readme,
                    block_index=block_index,
                    cwd=cmd.cwd,
                    command=cmd.raw_command,
                    uses_uv_run=False,
                    script_arg=script_arg,
                    script_path=script_path,
                    script_args=script_args,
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
                script_arg, script_args = _extract_script_arg_and_rest(tokens, i + 1)
                script_path = (cmd.cwd / script_arg).resolve() if script_arg else None
                invocations.append(
                    PythonInvocation(
                        readme=readme,
                        block_index=block_index,
                        cwd=cmd.cwd,
                        command=cmd.raw_command,
                        uses_uv_run=True,
                        script_arg=script_arg,
                        script_path=script_path,
                        script_args=script_args,
                    )
                )

    return invocations
