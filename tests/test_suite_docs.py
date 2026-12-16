"""Pytest-native suite documentation and static AST parity guard.

Validates `suites/README.md` and every `suites/*/README.md` dynamically from
the repository tree using only Python stdlib (`ast`, `pathlib`, `re`) and
`pytest`:
- Suite index parity and stale suite count detection in `suites/README.md`.
- Public-repo hygiene (ASCII-only, no box art, allowed public org repo links).
- Relative Markdown links (inline and reference-style) and backtick
  repo-relative path references resolve on disk.
- Static AST parity between `suites/**/*.py` (excluding internal container
  adapters) and the corresponding suite README or root `README.md` for
  required CLI flags, environment variable reads, and structured provider
  key tables.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Public quadseven repositories that suite READMEs are permitted to link to.
PUBLIC_REPOS = frozenset({"assay", "infra-public"})

# Standard OS / system environment variables excluded from suite README parity.
# - PATH: standard OS executable search path used by subprocess helpers.
ALLOWED_SYSTEM_ENV_VARS = frozenset({"PATH"})

# Internal container adapter scripts invoked by lg_replay.py inside the
# replay container rather than directly by users.
EXCLUDED_SUITE_SCRIPT_PREFIXES = ("suites/loom_gates/adapters/",)

_PROVIDER_KEY_FIELDS = frozenset({"api_key_env", "key_env"})

_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_NUM_TOKEN = r"(?:\d+|" + "|".join(_NUMBER_WORDS) + r")"

# Matches total-suite inventory statements in prose (both English words and
# numerals) while avoiding subset statements such as "Two suites currently call".
_TOTAL_SUITE_COUNT_RES = (
    re.compile(
        rf"\b(?P<count>{_NUM_TOKEN})\s+suites?\s+(?:are|is)\s+"
        r"(?:implemented|available|included|present|documented|tracked|in\s+this\s+repo)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:all|contains?|has|have|includes?|holds?|implements?|lists?|tracks?|total\s+of)\s+"
        rf"(?P<count>{_NUM_TOKEN})\s+suites?\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?P<count>{_NUM_TOKEN})\s+suites?\s+(?:exist|live|ship)\b",
        re.IGNORECASE,
    ),
)

_BOX_ART_RE = re.compile(r"\+[-=]{3,}|[-=]{3,}\+")
_ORG_REPO_RE = re.compile(r"github\.com/quadseven/([A-Za-z0-9_.-]+)")
_INLINE_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_REF_LINK_DEF_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", re.MULTILINE)
_BACKTICK_REPO_REF_RE = re.compile(r"`((?:suites|tools|tests)/[^`\s]+)`")
_PLACEHOLDER_CHARS = frozenset("*<>?{}[]$")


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


def _strip_fenced_blocks(text: str) -> str:
    """Return markdown text with fenced code blocks removed."""
    lines: list[str] = []
    fenced = False
    for line in text.splitlines():
        if line.strip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if not fenced:
            lines.append(line)
    return "\n".join(lines)


def _parse_count_token(token: str) -> int | None:
    low = token.lower()
    if low.isdigit():
        return int(low)
    return _NUMBER_WORDS.get(low)


def find_suite_index_errors(root: Path = ROOT) -> list[str]:
    """Verify `suites/README.md` lists every suite directory and has no stale count."""
    errors: list[str] = []
    suites = discover_suite_dirs(root)
    if not suites:
        return ["No suite directories found under suites/"]

    index_path = root / "suites" / "README.md"
    if not index_path.is_file():
        return ["suites/README.md is missing"]

    text = index_path.read_text(encoding="utf-8")
    for name in suites:
        if f"{name}/" not in text:
            errors.append(f"suites/README.md does not list suite directory `{name}/`")

    prose = _strip_fenced_blocks(text)
    actual_count = len(suites)
    for pattern in _TOTAL_SUITE_COUNT_RES:
        for match in pattern.finditer(prose):
            stated = _parse_count_token(match.group("count"))
            if stated is not None and stated != actual_count:
                errors.append(
                    f"suites/README.md has stale suite count {stated!r} "
                    f"(phrase: {match.group(0)!r}); found {actual_count} suite directories"
                )
    return errors


def find_hygiene_errors(root: Path = ROOT) -> list[str]:
    """Verify ASCII-only text, no box art, and allowed org repo links in suite READMEs."""
    errors: list[str] = []
    for path in discover_suite_readmes(root):
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.isascii():
                errors.append(f"{rel}:{lineno}: non-ASCII character found")
            if _BOX_ART_RE.search(line):
                errors.append(f"{rel}:{lineno}: ASCII box art found")
        for repo in _ORG_REPO_RE.findall(text):
            cleaned = repo.removesuffix(".git")
            if cleaned not in PUBLIC_REPOS:
                errors.append(f"{rel}: disallowed quadseven repository link ({cleaned})")
    return errors


def _clean_link_target(raw_target: str) -> str | None:
    """Normalize a Markdown link target; return None for external or anchor-only links."""
    target = raw_target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1].strip()
    if not target:
        return None
    target = target.split()[0]
    if target.startswith(("http://", "https://", "mailto:", "#")):
        return None
    path_part = target.split("#", 1)[0].split("?", 1)[0]
    return path_part or None


def _is_gitignored_data_ref(ref: str) -> bool:
    """Return True for gitignored `suites/<name>/data/...` download targets."""
    parts = Path(ref).parts
    return len(parts) >= 4 and parts[0] == "suites" and parts[2] == "data" and parts[3] != "README.md"


def _check_relative_links(root: Path, readme: Path, prose: str) -> list[str]:
    errors: list[str] = []
    rel = readme.relative_to(root).as_posix()
    root_resolved = root.resolve()

    raw_targets = [m.group(1) for m in _INLINE_LINK_RE.finditer(prose)]
    raw_targets.extend(m.group(1) for m in _REF_LINK_DEF_RE.finditer(prose))

    for raw_target in raw_targets:
        path_part = _clean_link_target(raw_target)
        if path_part is None:
            continue
        resolved = (readme.parent / path_part).resolve()
        if not resolved.is_relative_to(root_resolved) or not resolved.exists():
            errors.append(f"{rel}: broken relative link `{path_part}`")
    return errors


def _check_backtick_refs(root: Path, readme: Path, prose: str) -> list[str]:
    errors: list[str] = []
    rel = readme.relative_to(root).as_posix()
    for match in _BACKTICK_REPO_REF_RE.finditer(prose):
        ref = match.group(1).rstrip(".,;:)")
        ref = ref.split("::", 1)[0]
        if any(ch in _PLACEHOLDER_CHARS for ch in ref):
            continue
        if _is_gitignored_data_ref(ref):
            continue
        if not (root / ref).exists():
            errors.append(f"{rel}: broken local file reference `{ref}`")
    return errors


def find_broken_link_errors(root: Path = ROOT) -> list[str]:
    """Verify relative links and backtick repo-relative path refs resolve on disk."""
    errors: list[str] = []
    for readme in discover_suite_readmes(root):
        prose = _strip_fenced_blocks(readme.read_text(encoding="utf-8"))
        errors.extend(_check_relative_links(root, readme, prose))
        errors.extend(_check_backtick_refs(root, readme, prose))
    return errors


def _is_os_environ(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _extract_env_vars(tree: ast.AST) -> set[str]:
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


def _extract_provider_env_keys(tree: ast.AST) -> set[str]:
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


def _extract_required_cli_flags(tree: ast.AST) -> set[str]:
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


def _iter_suite_scripts(root: Path, suite_name: str) -> list[Path]:
    suite_dir = root / "suites" / suite_name
    scripts: list[Path] = []
    for path in sorted(suite_dir.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if any(rel.startswith(prefix) for prefix in EXCLUDED_SUITE_SCRIPT_PREFIXES):
            continue
        scripts.append(path)
    return scripts


def find_ast_parity_errors(root: Path = ROOT) -> list[str]:
    """Verify required CLI flags, env vars, and provider keys appear in suite or root README."""
    errors: list[str] = []
    root_readme_path = root / "README.md"
    root_readme = root_readme_path.read_text(encoding="utf-8") if root_readme_path.is_file() else ""

    for suite_name in discover_suite_dirs(root):
        suite_readme_path = root / "suites" / suite_name / "README.md"
        suite_readme = suite_readme_path.read_text(encoding="utf-8") if suite_readme_path.is_file() else ""
        combined_docs = suite_readme + "\n" + root_readme

        for script in _iter_suite_scripts(root, suite_name):
            rel = script.relative_to(root).as_posix()
            tree = ast.parse(script.read_text(encoding="utf-8"), filename=rel)
            env_vars = (_extract_env_vars(tree) | _extract_provider_env_keys(tree)) - ALLOWED_SYSTEM_ENV_VARS
            required_flags = _extract_required_cli_flags(tree)

            for flag in sorted(required_flags):
                if flag not in combined_docs:
                    errors.append(
                        f"{rel}: undocumented required CLI flag `{flag}` "
                        f"(missing from suites/{suite_name}/README.md and README.md)"
                    )
            for var in sorted(env_vars):
                if var not in combined_docs:
                    errors.append(
                        f"{rel}: undocumented environment variable `{var}` "
                        f"(missing from suites/{suite_name}/README.md and README.md)"
                    )
    return errors


# ---------------------------------------------------------------------------
# Live repository checks
# ---------------------------------------------------------------------------


def test_suite_index_lists_all_suites_and_has_no_stale_count():
    errors = find_suite_index_errors(ROOT)
    assert not errors, "Suite index drift:\n- " + "\n- ".join(errors)


def test_suite_readmes_hygiene():
    errors = find_hygiene_errors(ROOT)
    assert not errors, "Suite README hygiene violations:\n- " + "\n- ".join(errors)


def test_suite_readmes_links_and_local_refs_resolve():
    errors = find_broken_link_errors(ROOT)
    assert not errors, "Broken suite README links/references:\n- " + "\n- ".join(errors)


def test_suite_scripts_ast_parity_with_readmes():
    errors = find_ast_parity_errors(ROOT)
    assert not errors, "Suite script AST parity drift:\n- " + "\n- ".join(errors)


def test_review_quality_readme_documents_runner_flags():
    readme = (ROOT / "suites" / "review_quality" / "README.md").read_text(encoding="utf-8")
    expected_flags = ("--timeout", "--system-file", "--gh-workers", "--no-cache")
    missing = [flag for flag in expected_flags if flag not in readme]
    assert not missing, "suites/review_quality/README.md is missing rq_runner.py CLI flag(s): " + ", ".join(
        missing
    )


# ---------------------------------------------------------------------------
# Synthetic unit tests
# ---------------------------------------------------------------------------


def _build_synthetic_repo(root: Path) -> None:
    (root / "README.md").write_text("# demo\n\n## Configuration\n\n`SHARED_API_KEY`\n", encoding="utf-8")
    (root / "tools").mkdir(parents=True, exist_ok=True)
    (root / "tools" / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")

    suites_dir = root / "suites"
    (suites_dir / "alpha").mkdir(parents=True, exist_ok=True)
    (suites_dir / "beta").mkdir(parents=True, exist_ok=True)

    (suites_dir / "README.md").write_text(
        "# Suites\n\n"
        "Two suites are implemented today.\n\n"
        "| Suite | Description |\n"
        "|---|---|\n"
        "| [`alpha/`](alpha/README.md) | Alpha suite. |\n"
        "| [`beta/`](beta/README.md) | Beta suite. |\n\n"
        "See `tools/helper.py`.\n",
        encoding="utf-8",
    )
    (suites_dir / "alpha" / "README.md").write_text(
        "# alpha\n\n"
        "Run `runner.py --target foo` with `ALPHA_TOKEN` and `PROVIDER_KEY`.\n"
        "See [root guide][root] and [helper](../../tools/helper.py).\n\n"
        "[root]: ../../README.md\n",
        encoding="utf-8",
    )
    (suites_dir / "alpha" / "runner.py").write_text(
        "import argparse, os\n"
        'PATH_VAL = os.environ.get("PATH")\n'
        'TOKEN = os.getenv("ALPHA_TOKEN")\n'
        'SHARED = os.environ["SHARED_API_KEY"]\n'
        'PROVIDERS = {"p": dict(api_key_env="PROVIDER_KEY")}\n'
        "ap = argparse.ArgumentParser()\n"
        'ap.add_argument("--target", required=True)\n',
        encoding="utf-8",
    )
    (suites_dir / "beta" / "README.md").write_text("# beta\n\nNo flags.\n", encoding="utf-8")


def test_guard_passes_on_consistent_synthetic_repo(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    assert find_suite_index_errors(tmp_path) == []
    assert find_hygiene_errors(tmp_path) == []
    assert find_broken_link_errors(tmp_path) == []
    assert find_ast_parity_errors(tmp_path) == []


def test_guard_catches_missing_suite_entry_in_suites_readme(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    (tmp_path / "suites" / "gamma").mkdir()
    (tmp_path / "suites" / "gamma" / "README.md").write_text("# gamma\n", encoding="utf-8")

    errors = find_suite_index_errors(tmp_path)
    assert any("gamma/" in err for err in errors), errors


@pytest.mark.parametrize(
    "stale_line",
    [
        "Three suites are implemented today.",
        "This repository contains 5 suites.",
    ],
)
def test_guard_catches_stale_suite_count_in_suites_readme(tmp_path: Path, stale_line: str):
    _build_synthetic_repo(tmp_path)
    index = tmp_path / "suites" / "README.md"
    index.write_text(
        index.read_text(encoding="utf-8").replace("Two suites are implemented today.", stale_line),
        encoding="utf-8",
    )

    errors = find_suite_index_errors(tmp_path)
    assert any("stale suite count" in err for err in errors), errors


def test_guard_catches_hygiene_violations_in_suite_readme(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    disallowed_repo = "disallowed-example"
    bad_url = "https://" + "github.com/" + "quadseven" + f"/{disallowed_repo}"
    (tmp_path / "suites" / "beta" / "README.md").write_text(
        f"# beta\n\nNon-ASCII dash: \u2014\n+-----+\nSee {bad_url}\n",
        encoding="utf-8",
    )

    errors = find_hygiene_errors(tmp_path)
    assert any("non-ASCII" in err for err in errors), errors
    assert any("box art" in err for err in errors), errors
    assert any(disallowed_repo in err for err in errors), errors


def test_guard_catches_broken_links_and_local_refs(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    (tmp_path / "suites" / "beta" / "README.md").write_text(
        "# beta\n\n"
        "Broken [inline](missing_inline.md), [ref][missing-ref], and `tools/missing.py`.\n\n"
        "[missing-ref]: missing_ref.md\n",
        encoding="utf-8",
    )

    errors = find_broken_link_errors(tmp_path)
    assert any("missing_inline.md" in err for err in errors), errors
    assert any("missing_ref.md" in err for err in errors), errors
    assert any("tools/missing.py" in err for err in errors), errors


def test_guard_catches_undocumented_required_cli_flag(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    (tmp_path / "suites" / "beta" / "cli.py").write_text(
        'import argparse\nap = argparse.ArgumentParser()\nap.add_argument("--secret-flag", required=True)\n',
        encoding="utf-8",
    )

    errors = find_ast_parity_errors(tmp_path)
    assert any("suites/beta/cli.py" in err and "--secret-flag" in err for err in errors), errors


def test_guard_catches_undocumented_env_var_and_allows_system_path(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    (tmp_path / "suites" / "beta" / "env_reader.py").write_text(
        'import os\nA = os.getenv("PATH")\nB = os.getenv("NEW_TEST_VAR")\n',
        encoding="utf-8",
    )

    errors = find_ast_parity_errors(tmp_path)
    assert any("suites/beta/env_reader.py" in err and "NEW_TEST_VAR" in err for err in errors), errors
    assert not any("PATH" in err for err in errors), errors


def test_guard_catches_undocumented_provider_key_table_entries(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    (tmp_path / "suites" / "beta" / "providers.py").write_text(
        'TABLE = [\n    dict(api_key_env="KWARG_PROVIDER_KEY"),\n    {"key_env": "DICT_PROVIDER_KEY"},\n]\n',
        encoding="utf-8",
    )

    errors = find_ast_parity_errors(tmp_path)
    assert any("suites/beta/providers.py" in err and "KWARG_PROVIDER_KEY" in err for err in errors), errors
    assert any("suites/beta/providers.py" in err and "DICT_PROVIDER_KEY" in err for err in errors), errors
