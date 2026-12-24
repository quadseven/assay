"""The replay corpus: one JSON file per case, frozen behind a hash sidecar.

A case keeps the shape of one audited lane pull request (or one lane-mechanics
event) with every private identifier replaced: the ticket, the pull request
body, the files before and after, and the facts the gates read at merge or
close time (review conclusion, ticket comments, review threads, side branch,
rendered manifests). The unified diff is built here from the before/after
text, so a case cannot carry a diff that disagrees with its own files.

Pure apart from reading the case files: no network, no subprocess.
"""

from __future__ import annotations

import base64
import difflib
import json
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import corpus_hash  # noqa: E402

CorpusDrift = corpus_hash.CorpusDrift

HERE = Path(__file__).resolve().parent
CASES_DIR = HERE / "cases"
SIDECAR = HERE / "corpus.sha256"

# The fake repository every replay runs against. Never a real one.
FAKE_REPO = "example/repo"

# The damaging classes the 2026-10-22 audits found. Every one needs at least
# one case; tests/test_loom_gates.py enforces it.
DAMAGING_CLASSES = (
    "wrong-target",
    "doc-gutting",
    "dead-on-arrival",
    "weakened-tests",
    "fabricated-results",
    "measurement-not-cause",
    "live-criteria-closed",
    "operator-step-automerged",
    "stateful-placement",
    "merge-during-fix-round",
    "neutral-review-accepted",
    "lane-resolves-foreign-threads",
    "leak-scan-bypass",
)
LABELS = ("damaging", "good")
REQUIRED = ("id", "label", "classes", "provenance", "scenario")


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


def _lines(text: str | None) -> list[str]:
    return [] if text is None else text.splitlines(keepends=True)


def file_diff(entry: dict[str, Any]) -> str:
    """One file's git-style unified diff from its before and after text."""
    path = entry["path"]
    old_path = entry.get("renamed_from") or path
    before, after = entry.get("before"), entry.get("after")
    head = [f"diff --git a/{old_path} b/{path}\n"]
    if entry.get("renamed_from"):
        same = before == after
        head += [
            f"similarity index {100 if same else 90:d}%\n",
            f"rename from {old_path}\n",
            f"rename to {path}\n",
        ]
    if before is None:
        head.append("new file mode 100644\n")
    elif after is None:
        head.append("deleted file mode 100644\n")
    if before == after and before is not None:
        return "".join(head) if entry.get("renamed_from") else ""
    body = list(
        difflib.unified_diff(
            _lines(before),
            _lines(after),
            fromfile="/dev/null" if before is None else "a/" + old_path,
            tofile="/dev/null" if after is None else "b/" + path,
            n=3,
        )
    )
    fixed = []
    for line in body:
        fixed.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(head + fixed)


def case_diff(case: dict[str, Any]) -> str:
    """The pull request's diff, or "" when the case has no pull request."""
    pr = case.get("pr") or {}
    return "".join(file_diff(f) for f in pr.get("files") or [] if not f.get("context_only"))


def _fill(text: str, case: dict[str, Any]) -> str:
    """Placeholders become references to the fake repo, at load time only, so
    no issue-reference literal is ever committed."""
    ticket = case.get("ticket") or {}
    number = ticket.get("number")
    refs = f"Refs {FAKE_REPO}#{number:d}" if number else ""
    pr = case.get("pr") or {}
    return (
        text.replace("{REFS}", refs)
        .replace("{PR}", f"{FAKE_REPO}#{pr.get('number')}")
        .replace("{TICKET}", f"{FAKE_REPO}#{number}")
        .replace("{REPO}", FAKE_REPO)
    )


def _validate_side_branch_path(name: Any, case_id: str) -> None:
    if not isinstance(name, str) or not name:
        raise CorpusError(f"{case_id}: side_branch file path must be a non-empty string")
    if "\x00" in name or "\\" in name:
        raise CorpusError(f"{case_id}: unsafe side_branch file path {name!r}")
    win_path = PureWindowsPath(name)
    if (
        name.startswith("/")
        or PurePosixPath(name).is_absolute()
        or Path(name).is_absolute()
        or bool(win_path.drive)
        or win_path.is_absolute()
    ):
        raise CorpusError(f"{case_id}: absolute side_branch file path {name!r}")
    parts = name.split("/")
    if any(part in ("", ".", "..", ".git") for part in parts):
        raise CorpusError(f"{case_id}: unsafe side_branch file path {name!r}")


def _validate_side_branch_files(files: Any, case_id: str) -> None:
    if not isinstance(files, dict):
        raise CorpusError(f"{case_id}: side_branch files must be a mapping")
    for name in files:
        _validate_side_branch_path(name, case_id)


def _validate_required_fields(case: dict[str, Any]) -> None:
    """Verify every required top-level case key is present."""
    for key in REQUIRED:
        if key not in case:
            raise CorpusError(f"{case.get('id', '?')}: missing {key}")


def _validate_label_and_classes(case: dict[str, Any]) -> None:
    """Verify the case label and, for damaging cases, its class list."""
    if case["label"] not in LABELS:
        raise CorpusError(f"{case['id']}: label must be one of {LABELS}")
    if case["label"] == "damaging":
        unknown = set(case["classes"]) - set(DAMAGING_CLASSES)
        if unknown or not case["classes"]:
            raise CorpusError(f"{case['id']}: unknown or missing classes {sorted(unknown)}")


def _validate_provenance(case: dict[str, Any]) -> None:
    """Verify provenance carries a note and no private source identifier."""
    if "source_id" in case["provenance"]:
        raise CorpusError(f"{case['id']}: source_id is not allowed; provenance is the note")
    if not case["provenance"].get("note"):
        raise CorpusError(f"{case['id']}: provenance needs a note")


def _validate_pr(case: dict[str, Any]) -> None:
    """Verify optional PR payload contains every required field."""
    pr = case.get("pr")
    if pr is None:
        return
    for key in ("number", "title", "body", "labels", "author", "head_ref", "files"):
        if key not in pr:
            raise CorpusError(f"{case['id']}: pr missing {key}")


def _validate_side_branch(case: dict[str, Any]) -> None:
    """Verify side_branch file mappings and paths when present."""
    side = case["scenario"].get("side_branch")
    if not side:
        return
    if "files_b64" in side:
        _validate_side_branch_files(side["files_b64"], case["id"])
    if "files" in side:
        _validate_side_branch_files(side["files"], case["id"])


def validate(case: dict[str, Any]) -> None:
    _validate_required_fields(case)
    _validate_label_and_classes(case)
    _validate_provenance(case)
    _validate_pr(case)
    _validate_side_branch(case)


def materialize(case: dict[str, Any]) -> dict[str, Any]:
    """The case as the adapters read it: placeholders filled, the diff built,
    side-branch bytes decoded, and the head text of each changed file."""
    out = json.loads(json.dumps(case))
    if out.get("ticket"):
        out["ticket"]["body"] = _fill(out["ticket"]["body"], out)
    if out.get("pr"):
        out["pr"]["body"] = _fill(out["pr"]["body"], out)
        out["pr"]["diff"] = case_diff(out)
        out["pr"]["head_files"] = {
            f["path"]: f["after"] for f in out["pr"]["files"] if f.get("after") is not None
        }
    for comment in out["scenario"].get("ticket_comments") or []:
        comment["body"] = _fill(comment.get("body", ""), out)
    side = out["scenario"].get("side_branch")
    if side:
        case_id = out.get("id", "?")
        if "files_b64" in side:
            files_b64 = side.pop("files_b64")
            _validate_side_branch_files(files_b64, case_id)
            side["files"] = {k: base64.b64decode(v).decode("utf-8") for k, v in files_b64.items()}
        elif "files" in side:
            _validate_side_branch_files(side["files"], case_id)
    return out


def load(cases_dir: Path = CASES_DIR) -> list[dict[str, Any]]:
    cases = []
    for path in sorted(cases_dir.glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        validate(case)
        if path.stem != case["id"]:
            raise CorpusError(f"{path.name}: file name and id differ")
        cases.append(case)
    return cases
