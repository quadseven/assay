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
from _doc_guard import (
    EXCLUDED_CONFIG_PATHS as EXCLUDED_SUITE_SCRIPT_PREFIXES,
)
from _doc_guard import (
    PUBLIC_REPOS,
    ROOT,
    SHARED_ROOT_ENV_VARS,
    contains_setting_token,
    discover_suite_dirs,
    discover_suite_readmes,
    extract_heading_slugs,
)
from _doc_guard import (
    extract_literal_env_reads as _extract_env_vars,
)
from _doc_guard import (
    extract_provider_env_keys as _extract_provider_env_keys,
)
from _doc_guard import (
    extract_required_cli_flags as _extract_required_cli_flags,
)
from _doc_guard import (
    iter_suite_scripts as _iter_suite_scripts,
)
from _doc_guard import (
    strip_fenced_blocks as _strip_fenced_blocks,
)

# Standard OS / system environment variables excluded from suite README parity.
# - PATH: standard OS executable search path used by subprocess helpers.
ALLOWED_SYSTEM_ENV_VARS = frozenset({"PATH"})

# Gitignored repo-relative files referenced in documentation by design.
_GITIGNORED_REPO_REFS = frozenset({"tools/leakscan.local.txt"})

# Explicit, minimal allowlist of backticked filenames in suite READMEs that
# intentionally name external-repo files, runtime-generated outputs, negative
# examples, or files owned by concurrent open PRs (assay#190, assay#201) that
# this PR must not edit.
_NONLOCAL_BACKTICK_REFS: frozenset[tuple[str, str]] = frozenset(
    {
        # suites/agentic_coding/README.md (open in assay#190; task fixtures live under tasks/<name>/):
        ("suites/agentic_coding/README.md", "record_store.py"),
        ("suites/agentic_coding/README.md", "serializer.py"),
        ("suites/agentic_coding/README.md", "cache.py"),
        ("suites/agentic_coding/README.md", "conftest.py"),
        # suites/fleet_steering/README.md (external fleet checkout files & runtime fallback log):
        ("suites/fleet_steering/README.md", "RULES.md"),
        ("suites/fleet_steering/README.md", "FLEET.md"),
        ("suites/fleet_steering/README.md", "hooks/hooks.json"),
        ("suites/fleet_steering/README.md", "results/fleet_scorecard.jsonl"),
        # suites/lane_review/README.md (external PR diff target example):
        ("suites/lane_review/README.md", "k8s/consumer-deployment.yaml"),
        # suites/loom_gates/README.md (external loom checkout files):
        ("suites/loom_gates/README.md", "bus/criteria_gate.py"),
        ("suites/loom_gates/README.md", "run_lane.sh"),
        # suites/persona_chat/README.md (explicit negative example: "not `contracts.py` / `prompts.py`"):
        ("suites/persona_chat/README.md", "contracts.py"),
        ("suites/persona_chat/README.md", "prompts.py"),
        # suites/review_quality/README.md (open in assay#201):
        ("suites/review_quality/README.md", "cases.json"),
        # suites/review_quality/README.md (assay#15: the labels file a
        # maintainer's --apply-labels pass writes beside the frozen files;
        # absent until that pass):
        ("suites/review_quality/README.md", "labeled_review_comments.labels.json"),
        # suites/spark_serving/README.md (external consumer smoke script):
        ("suites/spark_serving/README.md", "smoke_test_consumers.py"),
    }
)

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
_BACKTICK_SUITE_FILE_RE = re.compile(r"`([A-Za-z0-9_./-]+\.(?:py|json|ya?ml|sh|md|txt|toml|sql|jsonl|csv))`")
_PLACEHOLDER_CHARS = frozenset("*<>?{}[]$")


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


def _parse_link_target(raw_target: str) -> tuple[str | None, str | None]:
    """Return `(path_part, anchor)` for local Markdown links, or `(None, None)` for external URLs."""
    target = raw_target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1].strip()
    if not target:
        return None, None
    target = target.split()[0]
    if target.startswith(("http://", "https://", "mailto:")):
        return None, None
    if "#" in target:
        path_raw, fragment = target.split("#", 1)
    else:
        path_raw, fragment = target, None
    path_part = path_raw.split("?", 1)[0] or None
    anchor = fragment or None
    return path_part, anchor


def _is_gitignored_data_ref(ref: str) -> bool:
    """Return True for gitignored `suites/<name>/data/...` download targets."""
    parts = Path(ref).parts
    return len(parts) >= 4 and parts[0] == "suites" and parts[2] == "data" and parts[3] != "README.md"


def _check_relative_links(
    root: Path,
    readme: Path,
    prose: str,
    slug_cache: dict[Path, set[str]] | None = None,
) -> list[str]:
    errors: list[str] = []
    rel = readme.relative_to(root).as_posix()
    root_resolved = root.resolve()
    if slug_cache is None:
        slug_cache = {}

    raw_targets = [m.group(1) for m in _INLINE_LINK_RE.finditer(prose)]
    raw_targets.extend(m.group(1) for m in _REF_LINK_DEF_RE.finditer(prose))

    for raw_target in raw_targets:
        path_part, anchor = _parse_link_target(raw_target)
        if path_part is None and anchor is None:
            continue

        if path_part is None:
            target_path = readme.resolve()
        else:
            target_path = (readme.parent / path_part).resolve()
            if not target_path.is_relative_to(root_resolved) or not target_path.exists():
                errors.append(f"{rel}: broken relative link `{path_part}`")
                continue

        if anchor is not None:
            if not target_path.is_file():
                errors.append(f"{rel}: broken anchor `#{anchor}` (target `{path_part or rel}` is not a file)")
                continue
            slugs = slug_cache.get(target_path)
            if slugs is None:
                slugs = extract_heading_slugs(target_path.read_text(encoding="utf-8"))
                slug_cache[target_path] = slugs
            if anchor.lower() not in slugs:
                target_label = f"{path_part}#{anchor}" if path_part else f"#{anchor}"
                errors.append(f"{rel}: broken anchor link `{target_label}`")
    return errors


def _check_suite_relative_backtick_refs(root: Path, readme: Path, rel: str, prose: str) -> list[str]:
    """Validate suite-relative backticked filenames inside an individual suite README."""
    errors: list[str] = []
    for match in _BACKTICK_SUITE_FILE_RE.finditer(prose):
        ref = match.group(1).rstrip(".,;:)")
        if ref.startswith(("suites/", "tools/", "tests/", ".")):
            continue
        if any(ch in _PLACEHOLDER_CHARS for ch in ref):
            continue
        if ref.endswith(".private.json") or (rel, ref) in _NONLOCAL_BACKTICK_REFS:
            continue
        if (readme.parent / ref).exists() or (root / ref).exists():
            continue
        errors.append(f"{rel}: broken suite-relative file reference `{ref}`")
    return errors


def _check_backtick_refs(root: Path, readme: Path, prose: str) -> list[str]:
    errors: list[str] = []
    rel = readme.relative_to(root).as_posix()
    is_individual_suite_readme = (
        readme.name == "README.md"
        and readme.parent.parent == (root / "suites")
        and readme.parent != (root / "suites")
    )

    for match in _BACKTICK_REPO_REF_RE.finditer(prose):
        ref = match.group(1).rstrip(".,;:)")
        ref = ref.split("::", 1)[0]
        if any(ch in _PLACEHOLDER_CHARS for ch in ref):
            continue
        if _is_gitignored_data_ref(ref) or ref in _GITIGNORED_REPO_REFS:
            continue
        if not (root / ref).exists():
            errors.append(f"{rel}: broken local file reference `{ref}`")

    if is_individual_suite_readme:
        errors.extend(_check_suite_relative_backtick_refs(root, readme, rel, prose))
    return errors


def find_broken_link_errors(root: Path = ROOT) -> list[str]:
    """Verify relative links, `#anchor` fragments, and backtick file refs resolve on disk."""
    errors: list[str] = []
    slug_cache: dict[Path, set[str]] = {}
    docs: list[Path] = []
    for top_doc in (root / "README.md", root / "AGENTS.md"):
        if top_doc.is_file():
            docs.append(top_doc)
    docs.extend(discover_suite_readmes(root))

    for doc in docs:
        prose = _strip_fenced_blocks(doc.read_text(encoding="utf-8"))
        errors.extend(_check_relative_links(root, doc, prose, slug_cache=slug_cache))
        errors.extend(_check_backtick_refs(root, doc, prose))
    return errors


def find_ast_parity_errors(
    root: Path = ROOT,
    shared_env_vars: frozenset[str] = SHARED_ROOT_ENV_VARS,
) -> list[str]:
    """Verify required CLI flags and suite-specific env vars appear in each suite's own README.

    Root `README.md` is permitted as a fallback only for environment variables
    listed in `shared_env_vars`. All matching uses whole-token boundaries.
    """
    errors: list[str] = []
    root_readme_path = root / "README.md"
    root_readme = root_readme_path.read_text(encoding="utf-8") if root_readme_path.is_file() else ""

    for suite_name in discover_suite_dirs(root):
        suite_readme_path = root / "suites" / suite_name / "README.md"
        suite_readme = suite_readme_path.read_text(encoding="utf-8") if suite_readme_path.is_file() else ""

        for script in _iter_suite_scripts(root, suite_name, excluded_prefixes=EXCLUDED_SUITE_SCRIPT_PREFIXES):
            rel = script.relative_to(root).as_posix()
            tree = ast.parse(script.read_text(encoding="utf-8"), filename=rel)
            env_vars = (_extract_env_vars(tree) | _extract_provider_env_keys(tree)) - ALLOWED_SYSTEM_ENV_VARS
            required_flags = _extract_required_cli_flags(tree)

            for flag in sorted(required_flags):
                if not contains_setting_token(suite_readme, flag):
                    errors.append(
                        f"{rel}: undocumented required CLI flag `{flag}` "
                        f"(missing from suites/{suite_name}/README.md)"
                    )
            for var in sorted(env_vars):
                in_suite = contains_setting_token(suite_readme, var)
                in_root = var in shared_env_vars and contains_setting_token(root_readme, var)
                if not (in_suite or in_root):
                    if var in shared_env_vars:
                        location = f"suites/{suite_name}/README.md and README.md"
                    else:
                        location = f"suites/{suite_name}/README.md"
                    errors.append(
                        f"{rel}: undocumented environment variable `{var}` (missing from {location})"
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
    expected_flags = ("--timeout", "--system-file", "--gh-workers", "--no-cache", "--concurrency")
    missing = [flag for flag in expected_flags if flag not in readme]
    assert not missing, "suites/review_quality/README.md is missing rq_runner.py CLI flag(s): " + ", ".join(
        missing
    )


def test_review_quality_readme_documents_historical_replay_digests():
    readme = (ROOT / "suites" / "review_quality" / "README.md").read_text(encoding="utf-8")
    expected_tokens = (
        "replay_digests.json",
        "ReplayDigestError",
        "rq_history.py",
        "--allow-unverified",
    )
    missing = [token for token in expected_tokens if token not in readme]
    assert not missing, (
        "suites/review_quality/README.md is missing historical replay digest doc token(s): "
        + ", ".join(missing)
    )


# ---------------------------------------------------------------------------
# Synthetic unit tests
# ---------------------------------------------------------------------------


def _build_synthetic_repo(root: Path) -> None:
    (root / "README.md").write_text("# demo\n\n## Configuration\n\n`OPENAI_API_KEY`\n", encoding="utf-8")
    (root / "AGENTS.md").write_text(
        "# Agents\n\nSee [README](README.md#configuration) and `tools/helper.py`.\n",
        encoding="utf-8",
    )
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
        "## Usage\n\n"
        "Run `runner.py --target foo` with `ALPHA_TOKEN` and `PROVIDER_KEY`.\n"
        "See [usage](#usage), [root guide][root], and [helper](../../tools/helper.py).\n\n"
        "[root]: ../../README.md#configuration\n",
        encoding="utf-8",
    )
    (suites_dir / "alpha" / "runner.py").write_text(
        "import argparse, os\n"
        'PATH_VAL = os.environ.get("PATH")\n'
        'TOKEN = os.getenv("ALPHA_TOKEN")\n'
        'SHARED = os.environ["OPENAI_API_KEY"]\n'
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


def test_guard_catches_broken_anchor_links(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    (tmp_path / "suites" / "beta" / "README.md").write_text(
        "# beta\n\nSee [self](#missing-heading) and [root](../../README.md#no-such-section).\n",
        encoding="utf-8",
    )

    errors = find_broken_link_errors(tmp_path)
    assert any("#missing-heading" in err for err in errors), errors
    assert any("README.md#no-such-section" in err for err in errors), errors


def test_guard_catches_broken_suite_relative_backtick_filename(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    (tmp_path / "suites" / "beta" / "README.md").write_text(
        "# beta\n\nSee `missing_script.py` and `results/nonexistent.json`.\n",
        encoding="utf-8",
    )

    errors = find_broken_link_errors(tmp_path)
    assert any("missing_script.py" in err for err in errors), errors
    assert any("results/nonexistent.json" in err for err in errors), errors


def test_guard_catches_broken_links_in_agents_md(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    (tmp_path / "AGENTS.md").write_text(
        "# Agents\n\n"
        "See [missing](missing_doc.md), [bad anchor](README.md#nonexistent), and `tools/no_such_tool.py`.\n",
        encoding="utf-8",
    )

    errors = find_broken_link_errors(tmp_path)
    assert any("AGENTS.md" in err and "missing_doc.md" in err for err in errors), errors
    assert any("AGENTS.md" in err and "README.md#nonexistent" in err for err in errors), errors
    assert any("AGENTS.md" in err and "tools/no_such_tool.py" in err for err in errors), errors


def test_guard_catches_undocumented_required_cli_flag(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    (tmp_path / "suites" / "beta" / "cli.py").write_text(
        'import argparse\nap = argparse.ArgumentParser()\nap.add_argument("--secret-flag", required=True)\n',
        encoding="utf-8",
    )

    errors = find_ast_parity_errors(tmp_path)
    assert any("suites/beta/cli.py" in err and "--secret-flag" in err for err in errors), errors


def test_guard_catches_suite_omitting_required_flag_even_when_root_readme_has_it(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    (tmp_path / "README.md").write_text(
        "# demo\n\n## Configuration\n\n`OPENAI_API_KEY` `--shared-looking-flag` `BETA_LOCAL_VAR`\n",
        encoding="utf-8",
    )
    (tmp_path / "suites" / "beta" / "cli.py").write_text(
        "import argparse, os\n"
        'VAL = os.getenv("BETA_LOCAL_VAR")\n'
        "ap = argparse.ArgumentParser()\n"
        'ap.add_argument("--shared-looking-flag", required=True)\n',
        encoding="utf-8",
    )

    errors = find_ast_parity_errors(tmp_path)
    assert any("suites/beta/cli.py" in err and "--shared-looking-flag" in err for err in errors), errors
    assert any("suites/beta/cli.py" in err and "BETA_LOCAL_VAR" in err for err in errors), errors


def test_guard_rejects_token_boundary_prefix_and_suffix_collisions(tmp_path: Path):
    _build_synthetic_repo(tmp_path)
    (tmp_path / "suites" / "beta" / "README.md").write_text(
        "# beta\n\nUses `--base-root` and `--out-dir`.\n",
        encoding="utf-8",
    )
    (tmp_path / "suites" / "beta" / "cli.py").write_text(
        "import argparse\n"
        "ap = argparse.ArgumentParser()\n"
        'ap.add_argument("--root", required=True)\n'
        'ap.add_argument("--out", required=True)\n',
        encoding="utf-8",
    )

    errors = find_ast_parity_errors(tmp_path)
    assert any("--root" in err for err in errors), errors
    assert any("--out" in err for err in errors), errors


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
