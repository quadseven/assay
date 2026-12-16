"""Guard: keep the suite inventory in sync across suites/, pyproject.toml, and READMEs.

Every suite directory under `suites/` must:
- contain a `README.md`
- be registered in `[tool.pytest.ini_options].pythonpath` in `pyproject.toml`
- appear in the suite table in root `README.md`
- appear in the suite inventory table in `suites/README.md`

Only Python stdlib and `pytest` are used so `pyproject.toml` needs no new deps.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from _doc_guard import (
    ROOT,
    extract_sections,
    load_pyproject_pythonpath,
)
from _doc_guard import (
    discover_suite_dirs as _discover_suite_dirs_list,
)

_ROOT_README_ROW_RE = re.compile(r"^\|\s*\[`suites/([A-Za-z0-9_]+)/`\]\(suites/\1/\)\s*\|")
_SUITES_README_ROW_RE = re.compile(r"^\|\s*\[`([A-Za-z0-9_]+)/`\]\(\1/(?:README\.md)?\)\s*\|")


def _extract_section(markdown: str, heading: str) -> str:
    """Return the verbatim body under `## <heading>`, ignoring `## ` headings inside fenced code blocks."""
    return extract_sections(markdown).get(heading, "")


def discover_suite_dirs(root: Path = ROOT) -> set[str]:
    """Return the names of all suite directories under `suites/`."""
    return set(_discover_suite_dirs_list(root))


def suites_missing_readme(root: Path = ROOT) -> set[str]:
    """Return suite directory names under `suites/` that lack a `README.md`."""
    return {
        name for name in discover_suite_dirs(root) if not (root / "suites" / name / "README.md").is_file()
    }


def pyproject_suite_entries(root: Path = ROOT) -> set[str]:
    """Return top-level `suites/<name>` entries from `[tool.pytest.ini_options].pythonpath`."""
    pythonpath = load_pyproject_pythonpath(root)
    suites: set[str] = set()
    for entry in pythonpath:
        parts = Path(entry).parts
        if len(parts) == 2 and parts[0] == "suites":
            suites.add(parts[1])
    return suites


def pyproject_missing_nested_suite_entries(root: Path = ROOT) -> list[str]:
    """Return nested `suites/<name>/...` pythonpath entries that do not exist as directories."""
    missing: list[str] = []
    for entry in load_pyproject_pythonpath(root):
        parts = Path(entry).parts
        if len(parts) > 2 and parts[0] == "suites":
            if not (root / entry).is_dir():
                missing.append(entry)
    return sorted(missing)


def root_readme_suites(root: Path = ROOT) -> set[str]:
    """Return suite names listed in the `## How it works` table of root `README.md`."""
    text = (root / "README.md").read_text(encoding="utf-8")
    section = _extract_section(text, "How it works")
    suites: set[str] = set()
    for line in section.splitlines():
        match = _ROOT_README_ROW_RE.match(line.strip())
        if match:
            suites.add(match.group(1))
    return suites


def suites_readme_suites(root: Path = ROOT) -> set[str]:
    """Return suite names listed in the `## Suites` inventory table of `suites/README.md`."""
    text = (root / "suites" / "README.md").read_text(encoding="utf-8")
    section = _extract_section(text, "Suites")
    suites: set[str] = set()
    for line in section.splitlines():
        match = _SUITES_README_ROW_RE.match(line.strip())
        if match:
            suites.add(match.group(1))
    return suites


def find_inventory_errors(root: Path = ROOT) -> list[str]:
    """Return human-readable parity errors across `suites/`, `pyproject.toml`, and READMEs."""
    errors: list[str] = []
    actual = discover_suite_dirs(root)
    if not actual:
        return ["No suite directories found under suites/"]

    missing_readmes = sorted(suites_missing_readme(root))
    for name in missing_readmes:
        errors.append(f"suites/{name}/ is missing README.md")

    sources = [
        ("pyproject.toml pythonpath", pyproject_suite_entries(root)),
        ("README.md", root_readme_suites(root)),
        ("suites/README.md", suites_readme_suites(root)),
    ]
    for label, recorded in sources:
        missing = sorted(actual - recorded)
        extra = sorted(recorded - actual)
        if missing:
            errors.append(f"Suites missing from {label}: {', '.join(missing)}")
        if extra:
            errors.append(f"Stale suites in {label} not found under suites/: {', '.join(extra)}")

    for nested in pyproject_missing_nested_suite_entries(root):
        errors.append(f"Nonexistent nested suites pythonpath directory in pyproject.toml: {nested}")
    return errors


def test_every_suite_dir_has_readme():
    missing = sorted(suites_missing_readme(ROOT))
    assert not missing, f"Suite directories missing README.md: {', '.join(missing)}"


def test_suite_inventory_parity():
    errors = find_inventory_errors(ROOT)
    assert not errors, "Suite inventory drift detected:\n- " + "\n- ".join(errors)


def _write_synthetic_repo(
    root: Path,
    *,
    suite_dirs: list[str],
    missing_readme_for: set[str] | None = None,
    pyproject_suites: list[str] | None = None,
    nested_pypaths: list[str] | None = None,
    create_nested_dirs: bool = True,
    root_readme_list: list[str] | None = None,
    suites_readme_list: list[str] | None = None,
) -> None:
    missing_readme_for = missing_readme_for or set()
    pyproject_suites = suite_dirs if pyproject_suites is None else pyproject_suites
    nested_pypaths = ["suites/alpha/scripts"] if nested_pypaths is None else nested_pypaths
    root_readme_list = suite_dirs if root_readme_list is None else root_readme_list
    suites_readme_list = suite_dirs if suites_readme_list is None else suites_readme_list

    (root / "suites").mkdir(parents=True, exist_ok=True)
    for name in suite_dirs:
        suite_dir = root / "suites" / name
        suite_dir.mkdir(parents=True, exist_ok=True)
        if name not in missing_readme_for:
            (suite_dir / "README.md").write_text(f"# {name}\n", encoding="utf-8")

    if create_nested_dirs:
        for nested in nested_pypaths:
            (root / nested).mkdir(parents=True, exist_ok=True)

    pypaths = [f"suites/{name}" for name in pyproject_suites] + nested_pypaths + ["tools"]
    pypaths_toml = ", ".join(f'"{p}"' for p in pypaths)
    (root / "pyproject.toml").write_text(
        f"[tool.pytest.ini_options]\npythonpath = [{pypaths_toml}]\n",
        encoding="utf-8",
    )

    root_rows = "\n".join(
        f"| [`suites/{name}/`](suites/{name}/) | Measures {name}. |" for name in root_readme_list
    )
    (root / "README.md").write_text(
        "# demo\n\n## How it works\n\n| Suite | What it asks |\n|---|---|\n" + root_rows + "\n",
        encoding="utf-8",
    )

    suites_rows = "\n".join(
        f"| [`{name}/`]({name}/README.md) | Measures {name}. |" for name in suites_readme_list
    )
    (root / "suites" / "README.md").write_text(
        "# Suites\n\n## Suites\n\n| Suite | What it measures |\n|---|---|\n" + suites_rows + "\n",
        encoding="utf-8",
    )


def test_parity_passes_on_consistent_synthetic_repo(tmp_path: Path):
    _write_synthetic_repo(tmp_path, suite_dirs=["alpha", "beta"])
    assert find_inventory_errors(tmp_path) == []


def test_parity_fails_when_suite_missing_readme(tmp_path: Path):
    _write_synthetic_repo(tmp_path, suite_dirs=["alpha", "beta"], missing_readme_for={"beta"})
    errors = find_inventory_errors(tmp_path)
    assert any("suites/beta/ is missing README.md" in err for err in errors), errors


@pytest.mark.parametrize(
    ("omit_kwarg", "expected_label"),
    [
        ("pyproject_suites", "pyproject.toml pythonpath"),
        ("root_readme_list", "README.md"),
        ("suites_readme_list", "suites/README.md"),
    ],
)
def test_parity_fails_when_suite_missing_from_inventory_source(
    tmp_path: Path, omit_kwarg: str, expected_label: str
):
    _write_synthetic_repo(tmp_path, suite_dirs=["alpha", "beta"], **{omit_kwarg: ["alpha"]})
    errors = find_inventory_errors(tmp_path)
    assert any(expected_label in err and "beta" in err for err in errors), errors


@pytest.mark.parametrize(
    ("extra_kwarg", "expected_label"),
    [
        ("pyproject_suites", "pyproject.toml pythonpath"),
        ("root_readme_list", "README.md"),
        ("suites_readme_list", "suites/README.md"),
    ],
)
def test_parity_fails_when_stale_suite_listed_in_inventory_source(
    tmp_path: Path, extra_kwarg: str, expected_label: str
):
    _write_synthetic_repo(tmp_path, suite_dirs=["alpha"], **{extra_kwarg: ["alpha", "ghost"]})
    errors = find_inventory_errors(tmp_path)
    assert any(expected_label in err and "ghost" in err for err in errors), errors


def test_parity_fails_when_nested_suite_pythonpath_does_not_exist(tmp_path: Path):
    _write_synthetic_repo(
        tmp_path,
        suite_dirs=["alpha"],
        nested_pypaths=["suites/alpha/nonexistent_scripts"],
        create_nested_dirs=False,
    )
    errors = find_inventory_errors(tmp_path)
    assert any("suites/alpha/nonexistent_scripts" in err for err in errors), errors
