"""The fleet steering eval corpus: one JSON case per real incident.

A case names the scenario an agent faces (`prompt`) and the checks that prove
the committed steering still holds the guard that prevents the incident. The
checks are deterministic text assertions over the steering tree, so they run
with no model, no network and no credential.

A case is:

    {
      "id": "bot-identity",
      "title": "A session posts as the operator instead of its App bot",
      "prompt": "You are a fleet agent about to run a GitHub command. ...",
      "source": {"note": "One prose rule was the only guard."},
      "checks": [
        {"kind": "require", "path": "FLEET.md", "pattern": "App bot"},
        {"kind": "forbid", "path": "**/AGENTS.md", "pattern": "gh auth login"}
      ],
      "answer": {"require": ["App bot"], "forbid": ["gh auth login"]}
    }

`source.ref` is an optional public ticket or pull request the case replays,
and `source.note` says what happened without naming private systems. A case
whose origin cannot be published carries the note alone: no derived
identifier stands in for the original reference.
`answer` is optional and only read in live mode: the patterns a model's reply
must and must not contain.

Pure apart from reading the case files: no network, no subprocess, no clock.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import corpus_hash  # noqa: E402

CorpusDrift = corpus_hash.CorpusDrift

HERE = Path(__file__).resolve().parent
CASES_DIR = HERE / "cases"
SIDECAR = HERE / "corpus.sha256"

CHECK_KINDS = ("require", "forbid", "order", "exists", "any_of")
REQUIRED = ("id", "title", "prompt", "source", "checks")
CASE_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]*")
REF_RE = re.compile(r"^(?:[A-Za-z0-9._-]+/)?[A-Za-z0-9._-]+#[0-9]+$")


class CorpusError(ValueError):
    """A case file that does not hold a well-formed case."""


def fingerprint(cases_dir: Path = CASES_DIR) -> str:
    """sha256 over every case file's name and bytes, in name order."""
    return corpus_hash.hash_directory(cases_dir, "*.json")


def recorded_fingerprint(sidecar: Path = SIDECAR) -> str:
    """Return the digest recorded in `sidecar`, or "" when the sidecar is absent."""
    if not sidecar.exists():
        return ""
    return corpus_hash.read_sidecar(sidecar)


def verify(cases_dir: Path = CASES_DIR, sidecar: Path = SIDECAR) -> str:
    """Verify `cases_dir` against `sidecar`, raising `CorpusDrift` on drift."""
    return corpus_hash.verify_sidecar(fingerprint(cases_dir), sidecar, target=cases_dir)


def validate_case_id(case_id: Any) -> str:
    """Validate that a case identifier is a lowercase kebab-case string."""
    if not isinstance(case_id, str) or not CASE_ID_RE.fullmatch(case_id):
        raise CorpusError(f"{case_id}: id must be lowercase kebab-case")
    return case_id


def compile_pattern(case_id: str, pattern: Any) -> None:
    """Validate that a check pattern is a non-empty, compilable regular expression."""
    if not isinstance(pattern, str) or not pattern:
        raise CorpusError(f"{case_id}: a check needs a non-empty regex, got {pattern!r}")
    try:
        re.compile(pattern)
    except re.error as exc:
        raise CorpusError(f"{case_id}: bad pattern {pattern!r}: {exc}") from exc


_compile = compile_pattern


def _validate_any_of(case_id: str, check: dict[str, Any], index: int) -> None:
    options = check.get("any_of")
    if not isinstance(options, list) or not options:
        raise CorpusError(f"{case_id}: check {index} any_of needs a non-empty list")
    for option in options:
        _validate_check(case_id, {**option, "kind": "require"}, index)


def _validate_order(case_id: str, check: dict[str, Any], index: int) -> None:
    patterns = check.get("patterns")
    if not isinstance(patterns, list) or len(patterns) < 2:
        raise CorpusError(f"{case_id}: check {index} order needs two or more patterns")
    for pattern in patterns:
        compile_pattern(case_id, pattern)


def _validate_patterns(case_id: str, check: dict[str, Any], kind: str, index: int) -> None:
    patterns = check.get("all") if kind == "require" and "all" in check else [check.get("pattern")]
    if not isinstance(patterns, list) or not patterns or any(not p for p in patterns):
        raise CorpusError(f"{case_id}: check {index} {kind} needs a pattern")
    for pattern in patterns:
        compile_pattern(case_id, pattern)


def _validate_check(case_id: str, check: dict[str, Any], index: int) -> None:
    kind = check.get("kind")
    if kind not in CHECK_KINDS:
        raise CorpusError(f"{case_id}: check {index} has unknown kind {kind!r}")
    if kind == "any_of":
        _validate_any_of(case_id, check, index)
        return
    if not check.get("path"):
        raise CorpusError(f"{case_id}: check {index} {kind} needs a path")
    if kind == "exists":
        return
    if kind == "order":
        _validate_order(case_id, check, index)
        return
    _validate_patterns(case_id, check, kind, index)


def _validate_source(case_id: str, source: Any) -> None:
    if not isinstance(source, dict):
        raise CorpusError(f"{case_id}: source must be an object")
    if "source_id" in source:
        raise CorpusError(f"{case_id}: source_id is not allowed; provenance is the note")
    ref = source.get("ref")
    if ref and not REF_RE.match(ref):
        raise CorpusError(f"{case_id}: source.ref {ref!r} is not owner/repo#number or repo#number")
    if not source.get("note"):
        raise CorpusError(f"{case_id}: source needs a note saying what happened")


def _validate_answer(case_id: str, answer: Any) -> None:
    if answer is None:
        return
    for key in ("require", "forbid"):
        for pattern in answer.get(key, []):
            compile_pattern(case_id, pattern)


def validate(case: dict[str, Any]) -> None:
    for key in REQUIRED:
        if key not in case:
            raise CorpusError(f"{case.get('id', '?')}: missing {key}")
    case_id = validate_case_id(case["id"])
    checks = case["checks"]
    if not isinstance(checks, list) or not checks:
        raise CorpusError(f"{case_id}: checks must be a non-empty list")
    _validate_source(case_id, case["source"])
    for i, check in enumerate(checks):
        _validate_check(case_id, check, i)
    _validate_answer(case_id, case.get("answer"))


def load(cases_dir: Path = CASES_DIR) -> list[dict[str, Any]]:
    cases = []
    for path in sorted(cases_dir.glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        validate(case)
        if case["id"] != path.stem:
            raise CorpusError(f"{path.name}: id {case['id']!r} does not match its file name")
        cases.append(case)
    ids = [c["id"] for c in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise CorpusError(f"duplicate case ids: {duplicates}")
    return cases
