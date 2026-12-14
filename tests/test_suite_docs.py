"""Pytest-native guard for suite documentation hygiene, links, and AST parity.

Validates across `suites/README.md` and every `suites/*/README.md`:
- `suites/README.md` lists every directory under `suites/` with no stale suite count.
- Every suite guide is ASCII-only, free of box art, and links only to allowed public repos.
- Every relative Markdown link and repo-relative file reference resolves on disk.
- Required `add_argument(..., required=True)` CLI flags, `os.environ` / `os.getenv`
  reads, and structured provider key table entries (`api_key_env` / `key_env`) in
  scripts under `suites/` are documented in the suite README or root `README.md`.

Uses only Python stdlib (`ast`, `pathlib`, `re`) and `pytest` with no script imports.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Allowed quadseven repositories for public links in suite guides.
PUBLIC_REPOS = frozenset({"assay", "infra-public"})

# Standard system environment variables that do not require user documentation.
# - PATH: standard OS executable search path.
ALLOWED_SYSTEM_ENV_VARS = frozenset({"PATH"})

# Internal container adapter scripts invoked by lg_replay.py inside the container,
# not direct user-facing CLI entrypoints.
EXCLUDED_SCRIPT_PREFIXES = ("suites/loom_gates/adapters/",)

# Gitignored local download directories referenced in setup instructions.
EXCLUDED_LOCAL_PATH_PREFIXES = ("suites/nutrition/data/",)

_WORD_TO_INT = {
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

_SUITE_COUNT_RE = re.compile(
    r"\b(?P<count>\d+|" + "|".join(_WORD_TO_INT) + r")\s+suites\s+(?:are\s+implemented|exist)\b",
    re.IGNORECASE,
)
_SUITES_TABLE_ROW_RE = re.compile(r"^\|\s*\[`([A-Za-z0-9_]+)/`\]\(\1/(?:README\.md)?\)\s*\|")
_BOX_ART_RE = re.compile(r"\+[-=]{3,}|[-=]{3,}\+")
_GH_REPO_RE = re.compile(r"github\.com/quadseven/([A-Za-z0-9_.-]+)")
_MD_INLINE_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
_MD_REF_DEF_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", re.MULTILINE)
_LOCAL_PATH_RE = re.compile(r"`((?:suites|tools|tests)/[^`\s]+)`")
_ENV_KEY_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]+$")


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
    """Discover `suites/README.md` and every `suites/*/README.md`."""
    readmes: list[Path] = []
    index_readme = root / "suites" / "README.md"
    if index_readme.is_file():
        readmes.append(index_readme)
    for suite in discover_suite_dirs(root):
        guide = root / "suites" / suite / "README.md"
        if guide.is_file():
            readmes.append(guide)
    return readmes


def iter_suite_python_files(root: Path = ROOT) -> list[Path]:
    """Return sorted `.py` files under `suites/`, excluding internal adapters."""
    suites_dir = root / "suites"
    if not suites_dir.is_dir():
        return []
    files: list[Path] = []
    for path in sorted(suites_dir.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if any(rel.startswith(prefix) for prefix in EXCLUDED_SCRIPT_PREFIXES):
            continue
        files.append(path)
    return files


def _strip_fenced_blocks(markdown: str) -> str:
    """Remove fenced code blocks from Markdown text."""
    lines: list[str] = []
    fenced = False
    for line in markdown.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if not fenced:
            lines.append(line)
    return "\n".join(lines)


def _extract_section(markdown: str, heading: str) -> str:
    """Return body under `## <heading>`, ignoring fenced code blocks."""
    lines: list[str] = []
    in_section = False
    fenced = False
    for line in markdown.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        if not fenced and line.startswith("## "):
            if in_section:
                break
            in_section = line[3:].strip() == heading
            continue
        if in_section:
            lines.append(line)
    return "\n".join(lines)


def _parse_count_token(token: str) -> int:
    lowered = token.lower()
    if lowered.isdigit():
        return int(lowered)
    return _WORD_TO_INT[lowered]


def find_suite_index_errors(root: Path = ROOT) -> list[str]:
    """Check `suites/README.md` lists every suite directory and has no stale count."""
    actual = set(discover_suite_dirs(root))
    if not actual:
        return ["No suite directories found under suites/"]

    index_path = root / "suites" / "README.md"
    if not index_path.is_file():
        return ["suites/README.md is missing"]

    text = index_path.read_text(encoding="utf-8")
    errors: list[str] = []

    section = _extract_section(text, "Suites")
    listed: set[str] = set()
    for line in section.splitlines():
        match = _SUITES_TABLE_ROW_RE.match(line.strip())
        if match:
            listed.add(match.group(1))

    missing = sorted(actual - listed)
    extra = sorted(listed - actual)
    if missing:
        errors.append(f"suites/README.md is missing suites: {', '.join(missing)}")
    if extra:
        errors.append(f"suites/README.md lists nonexistent suites: {', '.join(extra)}")

    clean = _strip_fenced_blocks(text)
    for match in _SUITE_COUNT_RE.finditer(clean):
        stated = _parse_count_token(match.group("count"))
        if stated != len(actual):
            errors.append(
                f"suites/README.md has stale suite count {match.group(0)!r} (expected {len(actual)})"
            )
    return errors


def find_hygiene_errors(root: Path = ROOT) -> list[str]:
    """Check ASCII-only, no box art, and public-repo link rules across suite guides."""
    errors: list[str] = []
    for readme in discover_suite_readmes(root):
        rel = readme.relative_to(root).as_posix()
        text = readme.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.isascii():
                errors.append(f"{rel}:{lineno}: non-ASCII text")
            if _BOX_ART_RE.search(line):
                errors.append(f"{rel}:{lineno}: box art is not allowed")
        for repo in _GH_REPO_RE.findall(text):
            cleaned = repo.removesuffix(".git")
            if cleaned not in PUBLIC_REPOS:
                errors.append(f"{rel}: disallowed quadseven repo link {cleaned!r}")
    return errors


def _normalize_link_target(raw_target: str) -> str | None:
    """Return relative filesystem target from a Markdown link, or None if external/anchor."""
    target = raw_target.strip()
    if not target:
        return None
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")]
    else:
        target = target.split()[0]
    if target.startswith(("http://", "https://", "mailto:", "#")):
        return None
    path_part = target.split("#", 1)[0].split("?", 1)[0]
    return path_part or None


def _check_readme_links(readme: Path, root: Path) -> list[str]:
    """Check relative Markdown links and backtick local paths in one README."""
    rel = readme.relative_to(root).as_posix()
    root_resolved = root.resolve()
    clean = _strip_fenced_blocks(readme.read_text(encoding="utf-8"))
    errors: list[str] = []

    raw_targets = _MD_INLINE_LINK_RE.findall(clean) + _MD_REF_DEF_RE.findall(clean)
    for raw in raw_targets:
        target = _normalize_link_target(raw)
        if target is None:
            continue
        resolved = (readme.parent / target).resolve()
        if not resolved.is_relative_to(root_resolved) or not resolved.exists():
            errors.append(f"{rel}: broken relative link {target!r}")

    for ref in sorted(set(_LOCAL_PATH_RE.findall(clean))):
        if any(ch in ref for ch in "*<>{}"):
            continue
        if any(ref.startswith(prefix) for prefix in EXCLUDED_LOCAL_PATH_PREFIXES):
            continue
        path_only = ref.split("::", 1)[0]
        if not (root / path_only).exists():
            errors.append(f"{rel}: broken local file reference {ref!r}")
    return errors


def find_link_errors(root: Path = ROOT) -> list[str]:
    """Check all relative links and local file refs in `suites/README.md` and `suites/*/README.md`."""
    errors: list[str] = []
    for readme in discover_suite_readmes(root):
        errors.extend(_check_readme_links(readme, root))
    return errors


def _is_os_environ(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _str_constant(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _env_key_from_call(node: ast.Call) -> str | None:
    if not isinstance(node.func, ast.Attribute) or not node.args:
        return None
    first = _str_constant(node.args[0])
    if first is None:
        return None
    if node.func.attr == "getenv" and isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
        return first
    if node.func.attr == "get" and _is_os_environ(node.func.value):
        return first
    return None


def _provider_keys_from_node(node: ast.AST) -> set[str]:
    """Extract env-var names from structured provider key tables (`api_key_env` / `key_env`)."""
    found: set[str] = set()
    if isinstance(node, ast.Call):
        for kw in node.keywords:
            if kw.arg and "key_env" in kw.arg.lower():
                val = _str_constant(kw.value)
                if val and _ENV_KEY_NAME_RE.match(val):
                    found.add(val)
    elif isinstance(node, ast.Dict):
        for key_node, val_node in zip(node.keys, node.values, strict=True):
            key = _str_constant(key_node)
            val = _str_constant(val_node)
            if key and "key_env" in key.lower() and val and _ENV_KEY_NAME_RE.match(val):
                found.add(val)
    return found


def extract_env_vars(tree: ast.AST) -> set[str]:
    """Extract literal `os.environ` / `os.getenv` keys and provider key table entries."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            key = _env_key_from_call(node)
            if key is not None:
                found.add(key)
            found.update(_provider_keys_from_node(node))
        elif isinstance(node, ast.Dict):
            found.update(_provider_keys_from_node(node))
        elif (
            isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and _is_os_environ(node.value)
        ):
            key = _str_constant(node.slice)
            if key is not None:
                found.add(key)
        elif isinstance(node, ast.Compare):
            left = _str_constant(node.left)
            if left is not None and any(
                isinstance(op, (ast.In, ast.NotIn)) and _is_os_environ(comp)
                for op, comp in zip(node.ops, node.comparators, strict=True)
            ):
                found.add(left)
    return found


def extract_required_cli_flags(tree: ast.AST) -> set[str]:
    """Extract CLI flags from `add_argument(..., required=True)` calls."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != "add_argument":
            continue
        is_required = any(
            kw.arg == "required" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in node.keywords
        )
        if not is_required:
            continue
        flags = [val for arg in node.args if (val := _str_constant(arg)) is not None and val.startswith("-")]
        if flags:
            long_flags = [flag for flag in flags if flag.startswith("--")]
            found.add(long_flags[0] if long_flags else flags[0])
    return found


def _suite_doc_corpus(root: Path, suite_name: str, root_readme_text: str) -> str:
    suite_readme = root / "suites" / suite_name / "README.md"
    suite_text = suite_readme.read_text(encoding="utf-8") if suite_readme.is_file() else ""
    return f"{suite_text}\n{root_readme_text}"


def find_cli_flag_parity_errors(root: Path = ROOT) -> list[str]:
    """Return errors for required CLI flags under `suites/` absent from suite and root READMEs."""
    root_readme = root / "README.md"
    root_text = root_readme.read_text(encoding="utf-8") if root_readme.is_file() else ""
    errors: list[str] = []
    for script in iter_suite_python_files(root):
        rel = script.relative_to(root).as_posix()
        suite_name = script.relative_to(root / "suites").parts[0]
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=rel)
        docs = _suite_doc_corpus(root, suite_name, root_text)
        for flag in sorted(extract_required_cli_flags(tree)):
            if flag not in docs:
                errors.append(
                    f"{rel}: undocumented required CLI flag {flag!r} "
                    f"(not found in suites/{suite_name}/README.md or README.md)"
                )
    return errors


def find_env_var_parity_errors(root: Path = ROOT) -> list[str]:
    """Return errors for public env vars under `suites/` absent from suite and root READMEs."""
    root_readme = root / "README.md"
    root_text = root_readme.read_text(encoding="utf-8") if root_readme.is_file() else ""
    errors: list[str] = []
    for script in iter_suite_python_files(root):
        rel = script.relative_to(root).as_posix()
        suite_name = script.relative_to(root / "suites").parts[0]
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=rel)
        docs = _suite_doc_corpus(root, suite_name, root_text)
        env_vars = extract_env_vars(tree) - ALLOWED_SYSTEM_ENV_VARS
        for env_var in sorted(env_vars):
            if env_var not in docs:
                errors.append(
                    f"{rel}: undocumented environment variable {env_var!r} "
                    f"(not found in suites/{suite_name}/README.md or README.md)"
                )
    return errors


# --- Repository-wide guard tests ---


def test_suite_readmes_are_dynamically_discovered():
    suites = discover_suite_dirs(ROOT)
    readmes = discover_suite_readmes(ROOT)
    assert suites, "Expected at least one suite directory under suites/"
    assert len(readmes) == len(suites) + 1


def test_suites_readme_index_and_count_are_current():
    errors = find_suite_index_errors(ROOT)
    assert not errors, "Suite index drift:\n- " + "\n- ".join(errors)


def test_suite_guides_pass_hygiene_checks():
    errors = find_hygiene_errors(ROOT)
    assert not errors, "Suite guide hygiene errors:\n- " + "\n- ".join(errors)


def test_suite_guides_have_valid_relative_links_and_file_refs():
    errors = find_link_errors(ROOT)
    assert not errors, "Broken suite guide links:\n- " + "\n- ".join(errors)


def test_suite_required_cli_flags_are_documented():
    errors = find_cli_flag_parity_errors(ROOT)
    assert not errors, "Undocumented required CLI flags:\n- " + "\n- ".join(errors)


def test_suite_env_vars_and_provider_keys_are_documented():
    errors = find_env_var_parity_errors(ROOT)
    assert not errors, "Undocumented environment variables:\n- " + "\n- ".join(errors)


# --- Synthetic unit tests for the guard itself ---


def _build_synthetic_repo(root: Path) -> None:
    (root / "README.md").write_text("# demo\n\nUses `DEMO_ROOT_VAR`.\n", encoding="utf-8")
    suite_dir = root / "suites" / "alpha"
    suite_dir.mkdir(parents=True)
    (root / "suites" / "README.md").write_text(
        "# Suites\n\n"
        "One suites are implemented today.\n\n"
        "## Suites\n\n"
        "| Suite | What it measures |\n"
        "|---|---|\n"
        "| [`alpha/`](alpha/README.md) | Measures alpha. |\n",
        encoding="utf-8",
    )
    (suite_dir / "README.md").write_text(
        "# alpha\n\n"
        "Run [the runner](runner.py) with `--target`, `ALPHA_KEY`, and `PROVIDER_API_KEY`.\n"
        "See `suites/alpha/runner.py`.\n",
        encoding="utf-8",
    )
    (suite_dir / "runner.py").write_text(
        "import argparse, os\n"
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Provider:\n"
        "    api_key_env: str\n"
        'PROVIDERS = {"p": Provider(api_key_env="PROVIDER_API_KEY")}\n'
        'KEY = os.getenv("ALPHA_KEY")\n'
        'ROOT_VAL = os.environ["DEMO_ROOT_VAR"]\n'
        'SYS_PATH = os.getenv("PATH")\n'
        "ap = argparse.ArgumentParser()\n"
        'ap.add_argument("--target", required=True)\n',
        encoding="utf-8",
    )


def test_guard_passes_on_consistent_synthetic_repo(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    assert find_suite_index_errors(tmp_path) == []
    assert find_hygiene_errors(tmp_path) == []
    assert find_link_errors(tmp_path) == []
    assert find_cli_flag_parity_errors(tmp_path) == []
    assert find_env_var_parity_errors(tmp_path) == []


def test_guard_catches_missing_suite_entry_and_stale_count(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    extra_dir = tmp_path / "suites" / "example"
    extra_dir.mkdir(parents=True)
    (extra_dir / "README.md").write_text("# example\n", encoding="utf-8")

    errors = find_suite_index_errors(tmp_path)
    assert any("missing suites: example" in err for err in errors), errors
    assert any("stale suite count" in err for err in errors), errors


def test_guard_catches_hygiene_violations_in_suite_readme(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    disallowed_repo = "disallowed-example"
    bad_repo_url = "https://" + "github.com/" + "quadseven" + f"/{disallowed_repo}"
    (tmp_path / "suites" / "alpha" / "README.md").write_text(
        f"# alpha\n\nEm dash \u2014 not allowed.\n+------+\nSee {bad_repo_url}\n",
        encoding="utf-8",
    )
    errors = find_hygiene_errors(tmp_path)
    assert any("non-ASCII" in err for err in errors), errors
    assert any("box art" in err for err in errors), errors
    assert any(disallowed_repo in err for err in errors), errors


def test_guard_catches_broken_relative_links_and_local_refs(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    (tmp_path / "suites" / "alpha" / "README.md").write_text(
        "# alpha\n\nBroken [link](missing_file.py) and `suites/alpha/does_not_exist.py`.\n",
        encoding="utf-8",
    )
    errors = find_link_errors(tmp_path)
    assert any("missing_file.py" in err for err in errors), errors
    assert any("does_not_exist.py" in err for err in errors), errors


def test_guard_catches_undocumented_required_cli_flag(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    runner = tmp_path / "suites" / "alpha" / "runner.py"
    runner.write_text(
        runner.read_text(encoding="utf-8") + 'ap.add_argument("--undocumented-flag", required=True)\n',
        encoding="utf-8",
    )
    errors = find_cli_flag_parity_errors(tmp_path)
    assert any("suites/alpha/runner.py" in err and "--undocumented-flag" in err for err in errors), errors


@pytest.mark.parametrize(
    ("snippet", "expected_var"),
    [
        ('VAL = os.getenv("NEW_TEST_VAR")\n', "NEW_TEST_VAR"),
        ('VAL = os.environ["NEW_INDEX_VAR"]\n', "NEW_INDEX_VAR"),
        ('EXTRA = Provider(api_key_env="NEW_PROVIDER_API_KEY")\n', "NEW_PROVIDER_API_KEY"),
    ],
)
def test_guard_catches_undocumented_env_vars_and_provider_keys(
    tmp_path: Path, snippet: str, expected_var: str
):
    _build_synthetic_repo(tmp_path)
    runner = tmp_path / "suites" / "alpha" / "runner.py"
    runner.write_text(runner.read_text(encoding="utf-8") + snippet, encoding="utf-8")
    errors = find_env_var_parity_errors(tmp_path)
    assert any("suites/alpha/runner.py" in err and expected_var in err for err in errors), errors
