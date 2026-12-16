"""Grade a fleet steering eval case against a collected steering tree.

Pure: a case and an index of files in, a case result out. No IO, no clock, no
network. The check kinds are deliberately small and readable:

- `require`: a file matching `path` contains every regex in `pattern`/`all`.
- `forbid`: no file matching `path` contains the regex.
- `order`: a file matching `path` contains `patterns` in increasing position,
  which catches a rule moved after the action it must precede.
- `exists`: at least one non-empty file matches `path`.
- `any_of`: at least one of several require checks passes, for a guard that
  the steering may word in more than one way.

A path glob is matched against the file's path relative to its root, the root
name joined with that path, and the bare file name. So `RULES.md` finds the
top-level file and `**/AGENTS.md` finds it in any root.
"""

from __future__ import annotations

import fnmatch
import re
import threading
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any


def _file_names(root_name: str, rel_posix: str) -> tuple[str, ...]:
    return (rel_posix, f"{root_name}/{rel_posix}", rel_posix.rsplit("/", 1)[-1])


def matches_globs(root_name: str, rel_posix: str, globs: Iterable[str]) -> bool:
    """True when a file at `root_name`/`rel_posix` matches any glob in `globs`."""
    names = _file_names(root_name, rel_posix)
    return any(fnmatch.fnmatchcase(name, glob) for glob in globs for name in names)


def case_globs(case: dict[str, Any]) -> tuple[str, ...]:
    """Unique path globs referenced by a case's checks (including `any_of`), in order."""
    seen: dict[str, None] = {}
    for check in case["checks"]:
        if "any_of" in check:
            for option in check.get("any_of", []):
                seen.setdefault(option["path"], None)
        else:
            seen.setdefault(check["path"], None)
    return tuple(seen)


def cases_globs(cases: Iterable[dict[str, Any]]) -> tuple[str, ...]:
    """Unique path globs referenced across `cases`, in encounter order."""
    seen: dict[str, None] = {}
    for case in cases:
        for glob in case_globs(case):
            seen.setdefault(glob, None)
    return tuple(seen)


@dataclass(frozen=True)
class File:
    root: str
    path: str
    text: str
    names: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "names", _file_names(self.root, self.path))


class FileIndex:
    """Thread-safe glob-caching wrapper over a sequence of collected files."""

    def __init__(self, files: Sequence[File]) -> None:
        self._files: tuple[File, ...] = tuple(files)
        self._cache: dict[str, tuple[File, ...]] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._files)

    def __iter__(self) -> Iterator[File]:
        return iter(self._files)

    def files_for(self, glob: str) -> list[File]:
        with self._lock:
            cached = self._cache.get(glob)
            if cached is None:
                cached = tuple(f for f in self._files if _matches(glob, f))
                self._cache[glob] = cached
        return list(cached)


@dataclass
class CheckResult:
    kind: str
    ok: bool
    detail: str
    where: str = ""


@dataclass
class CaseResult:
    id: str
    title: str
    checks: list[CheckResult] = field(default_factory=list)
    live: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks) and all(c.ok for c in self.live)

    @property
    def static_ok(self) -> bool:
        return all(c.ok for c in self.checks)


def _matches(glob: str, file: File) -> bool:
    return any(fnmatch.fnmatchcase(name, glob) for name in file.names)


def _ensure_index(index: list[File] | FileIndex) -> FileIndex:
    return index if isinstance(index, FileIndex) else FileIndex(index)


def files_for(index: list[File] | FileIndex, glob: str) -> list[File]:
    if isinstance(index, FileIndex):
        return index.files_for(glob)
    return [f for f in index if _matches(glob, f)]


def _line_of(text: str, match: re.Match[str]) -> int:
    return text.count("\n", 0, match.start()) + 1


def _require(case_id: str, check: dict[str, Any], index: list[File] | FileIndex) -> CheckResult:
    glob = check["path"]
    patterns = check["all"] if "all" in check else [check["pattern"]]
    candidates = files_for(index, glob)
    if not candidates:
        return CheckResult("require", False, f"no file matches {glob}", glob)
    best = None
    for file in candidates:
        missing = [p for p in patterns if not re.search(p, file.text)]
        if not missing:
            where = f"{file.root}/{file.path}"
            return CheckResult("require", True, f"{len(patterns)} pattern(s) found", where)
        if best is None or len(missing) < len(best[1]):
            best = (file, missing)
    file, missing = best
    return CheckResult(
        "require",
        False,
        f"{len(missing)} pattern(s) missing: {', '.join(repr(p) for p in missing)}",
        f"{file.root}/{file.path}",
    )


def _forbid(case_id: str, check: dict[str, Any], index: list[File] | FileIndex) -> CheckResult:
    glob = check["path"]
    pattern = re.compile(check["pattern"])
    candidates = files_for(index, glob)
    if not candidates:
        return CheckResult("forbid", False, f"no file matches {glob}", glob)
    for file in candidates:
        match = pattern.search(file.text)
        if match:
            where = f"{file.root}/{file.path}:{_line_of(file.text, match)}"
            return CheckResult("forbid", False, f"forbidden pattern found: {check['pattern']!r}", where)
    return CheckResult("forbid", True, f"no forbidden match in {len(candidates)} file(s)", glob)


def _order(case_id: str, check: dict[str, Any], index: list[File] | FileIndex) -> CheckResult:
    glob = check["path"]
    patterns = check["patterns"]
    candidates = files_for(index, glob)
    if not candidates:
        return CheckResult("order", False, f"no file matches {glob}", glob)
    out_of_order: File | None = None
    last_missing: str | None = None
    for file in candidates:
        positions: list[int] = []
        missing: str | None = None
        for pattern in patterns:
            match = re.search(pattern, file.text)
            if match is None:
                missing = pattern
                break
            positions.append(match.start())
        if missing is not None:
            last_missing = missing
            continue
        if positions == sorted(positions):
            where = f"{file.root}/{file.path}"
            return CheckResult("order", True, f"{len(patterns)} patterns in order", where)
        if out_of_order is None:
            out_of_order = file
    if out_of_order is not None:
        return CheckResult(
            "order",
            False,
            "patterns are present but out of order",
            f"{out_of_order.root}/{out_of_order.path}",
        )
    return CheckResult("order", False, f"pattern missing: {last_missing!r}", glob)


def _exists(case_id: str, check: dict[str, Any], index: list[File] | FileIndex) -> CheckResult:
    glob = check["path"]
    candidates = [f for f in files_for(index, glob) if f.text.strip()]
    if not candidates:
        return CheckResult("exists", False, f"no non-empty file matches {glob}", glob)
    return CheckResult("exists", True, f"{len(candidates)} non-empty file(s)", glob)


def _any_of(case_id: str, check: dict[str, Any], index: list[File] | FileIndex) -> CheckResult:
    results = [_require(case_id, {**option, "kind": "require"}, index) for option in check["any_of"]]
    winners = [r for r in results if r.ok]
    if winners:
        return CheckResult("any_of", True, winners[0].detail, winners[0].where)
    return CheckResult(
        "any_of",
        False,
        "none of the alternatives matched: " + "; ".join(r.detail for r in results),
    )


_GRADERS = {
    "require": _require,
    "forbid": _forbid,
    "order": _order,
    "exists": _exists,
    "any_of": _any_of,
}


def grade_case(case: dict[str, Any], index: list[File] | FileIndex) -> CaseResult:
    file_index = _ensure_index(index)
    result = CaseResult(id=case["id"], title=case["title"])
    for check in case["checks"]:
        result.checks.append(_GRADERS[check["kind"]](case["id"], check, file_index))
    return result


def grade_answer(case: dict[str, Any], answer: str) -> list[CheckResult]:
    """Grade a live model reply against the case's `answer`, when it has one."""
    spec = case.get("answer")
    if not spec:
        return []
    out = []
    for pattern in spec.get("require", []):
        ok = re.search(pattern, answer, re.IGNORECASE) is not None
        out.append(CheckResult("answer_require", ok, f"reply {'has' if ok else 'lacks'} {pattern!r}"))
    for pattern in spec.get("forbid", []):
        ok = re.search(pattern, answer, re.IGNORECASE) is None
        out.append(CheckResult("answer_forbid", ok, f"reply {'lacks' if ok else 'has'} {pattern!r}"))
    return out


def grade_cases(cases: list[dict[str, Any]], index: list[File] | FileIndex) -> list[CaseResult]:
    file_index = _ensure_index(index)
    return [grade_case(case, file_index) for case in cases]


def pass_rate(results: list[CaseResult]) -> float:
    return (sum(1 for r in results if r.ok) / len(results)) if results else 0.0
