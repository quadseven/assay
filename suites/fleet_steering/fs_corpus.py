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
      "source": {"source_id": "2053d07c660a", "note": "One prose rule was the only guard."},
      "checks": [
        {"kind": "require", "path": "FLEET.md", "pattern": "App bot"},
        {"kind": "forbid", "path": "**/AGENTS.md", "pattern": "gh auth login"}
      ],
      "answer": {"require": ["App bot"], "forbid": ["gh auth login"]}
    }

`source.ref` is a real ticket, pull request or incident the case replays, and
`source.note` says what happened without naming private systems. `source_id`
is an optional 12-hex provenance hash, used when a ref cannot be published.
`answer` is optional and only read in live mode: the patterns a model's reply
must and must not contain.

Pure apart from reading the case files: no network, no subprocess, no clock.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CASES_DIR = HERE / "cases"
SIDECAR = HERE / "corpus.sha256"

CHECK_KINDS = ("require", "forbid", "order", "exists", "any_of")
REQUIRED = ("id", "title", "prompt", "source", "checks")
REF_RE = re.compile(r"^(?:[A-Za-z0-9._-]+/)?[A-Za-z0-9._-]+#[0-9]+$")
SOURCE_ID_RE = re.compile(r"^[0-9a-f]{12}$")


class CorpusError(ValueError):
    """A case file that does not hold a well-formed case."""


def source_id_for(ref: str) -> str:
    """Stable provenance hash, so a private reference can be verified without
    being published: first 12 hex digits of sha256(owner/name#number)."""
    return hashlib.sha256(ref.encode("utf-8")).hexdigest()[:12]


def fingerprint(cases_dir: Path = CASES_DIR) -> str:
    """sha256 over every case file's name and bytes, in name order."""
    digest = hashlib.sha256()
    for path in sorted(cases_dir.glob("*.json")):
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def recorded_fingerprint(sidecar: Path = SIDECAR) -> str:
    return sidecar.read_text(encoding="utf-8").split()[0] if sidecar.exists() else ""


def _validate_check(case_id: str, check: dict[str, Any], index: int) -> None:
    kind = check.get("kind")
    if kind not in CHECK_KINDS:
        raise CorpusError(f"{case_id}: check {index} has unknown kind {kind!r}")
    if kind == "any_of":
        options = check.get("any_of")
        if not isinstance(options, list) or not options:
            raise CorpusError(f"{case_id}: check {index} any_of needs a non-empty list")
        for option in options:
            _validate_check(case_id, {**option, "kind": "require"}, index)
        return
    if kind == "exists":
        if not check.get("path"):
            raise CorpusError(f"{case_id}: check {index} exists needs a path")
        return
    if not check.get("path"):
        raise CorpusError(f"{case_id}: check {index} {kind} needs a path")
    if kind == "order":
        patterns = check.get("patterns")
        if not isinstance(patterns, list) or len(patterns) < 2:
            raise CorpusError(f"{case_id}: check {index} order needs two or more patterns")
        for pattern in patterns:
            _compile(case_id, pattern)
        return
    patterns = check.get("all") if kind == "require" and "all" in check else [check.get("pattern")]
    if not isinstance(patterns, list) or not patterns or any(not p for p in patterns):
        raise CorpusError(f"{case_id}: check {index} {kind} needs a pattern")
    for pattern in patterns:
        _compile(case_id, pattern)


def _compile(case_id: str, pattern: str) -> None:
    try:
        re.compile(pattern)
    except re.error as exc:
        raise CorpusError(f"{case_id}: bad pattern {pattern!r}: {exc}") from exc


def validate(case: dict[str, Any]) -> None:
    for key in REQUIRED:
        if key not in case:
            raise CorpusError(f"{case.get('id', '?')}: missing {key}")
    case_id = case["id"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", case_id):
        raise CorpusError(f"{case_id}: id must be lowercase kebab-case")
    checks = case["checks"]
    if not isinstance(checks, list) or not checks:
        raise CorpusError(f"{case_id}: checks must be a non-empty list")
    source = case["source"]
    if not isinstance(source, dict):
        raise CorpusError(f"{case_id}: source must be an object")
    ref = source.get("ref")
    source_id = source.get("source_id")
    if ref and not REF_RE.match(ref):
        raise CorpusError(f"{case_id}: source.ref {ref!r} is not owner/repo#number or repo#number")
    if source_id and not SOURCE_ID_RE.match(source_id):
        raise CorpusError(f"{case_id}: source.source_id must be 12 lowercase hex digits")
    if not ref and not source_id:
        raise CorpusError(f"{case_id}: source needs a ref or a source_id")
    if not source.get("note"):
        raise CorpusError(f"{case_id}: source needs a note saying what happened")
    for i, check in enumerate(checks):
        _validate_check(case_id, check, i)
    answer = case.get("answer")
    if answer is not None:
        for key in ("require", "forbid"):
            for pattern in answer.get(key, []):
                _compile(case_id, pattern)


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
