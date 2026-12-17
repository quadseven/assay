"""Shared stdlib-only corpus freeze verifier and manifest loader.

Builds on `tools/corpus_hash.py` to provide fail-closed corpus verification
against `tools/corpus_manifest.json` across all digest modes:
- `dir`: sorted directory glob (`corpus_hash.hash_directory`)
- `file`: single data file (`corpus_hash.hash_file`)
- `tree`: recursive directory tree with exclusions (`corpus_hash.hash_tree`)
- `files`: sorted multi-file digest over repo-relative data files
- `python`: sorted multi-file digest over Python-defined corpus modules

Safe for direct script execution from the repository root or from any suite
subdirectory under `python3 -E -S` (Python standard library only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import corpus_hash  # noqa: E402

REPO_ROOT = _TOOLS_DIR.parent
DEFAULT_MANIFEST = _TOOLS_DIR / "corpus_manifest.json"
MANIFEST_VERSION = 1

VALID_MODES = frozenset({"dir", "file", "tree", "files", "python"})
VALID_STATUSES = frozenset({"frozen", "pending"})
REMEDIATION_HINT = "Restore the corpus, regenerate the sidecar, or pass --allow-unfrozen."


class CorpusFreezeError(corpus_hash.CorpusDrift):
    """Fail-closed error raised when corpus freeze verification fails."""


class ManifestError(ValueError):
    """Error raised when a corpus manifest is missing, malformed, or unsafe."""


@dataclass(frozen=True)
class CorpusEntry:
    """One registered corpus entry from `tools/corpus_manifest.json`."""

    name: str
    suite: str
    mode: str
    inputs: tuple[str, ...]
    sidecar: str
    status: str = "frozen"
    pattern: str = "*.json"
    hex_length: int = corpus_hash.SHA256_HEX_LEN
    exclude_dirs: tuple[str, ...] = ()
    exclude_files: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class VerificationResult:
    """Structured result returned by corpus freeze verification."""

    name: str
    suite: str
    frozen: bool
    status: str  # "verified" | "unfrozen"
    actual_digest: str
    expected_digest: str | None
    sidecar: str
    reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize verification metadata for runner outputs and CLI JSON."""
        return {
            "name": self.name,
            "suite": self.suite,
            "frozen": self.frozen,
            "status": self.status,
            "actual_digest": self.actual_digest,
            "expected_digest": self.expected_digest,
            "sidecar": self.sidecar,
            "reason": self.reason,
        }


def validate_repo_relative_path(rel_path: object, *, field: str = "path") -> str:
    """Validate that `rel_path` is a clean repo-relative POSIX path string."""
    if not isinstance(rel_path, str) or not rel_path or rel_path != rel_path.strip():
        raise ManifestError(f"{field} must be a non-empty repo-relative path, got {rel_path!r}")
    if "\x00" in rel_path or "\\" in rel_path:
        raise ManifestError(f"{field} must use POSIX separators without NUL bytes, got {rel_path!r}")
    if rel_path.startswith("/") or rel_path.startswith("~"):
        raise ManifestError(f"{field} must be repo-relative, not absolute: {rel_path!r}")
    if len(rel_path) >= 2 and rel_path[1] == ":":
        raise ManifestError(f"{field} must be repo-relative, not a drive path: {rel_path!r}")
    segments = rel_path.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        raise ManifestError(f"{field} must not contain traversal or empty segments: {rel_path!r}")
    return rel_path


def resolve_repo_path(repo_root: Path, rel_path: str, *, field: str = "path") -> Path:
    """Resolve `rel_path` under `repo_root`, rejecting any escape outside the root."""
    clean = validate_repo_relative_path(rel_path, field=field)
    root_resolved = repo_root.resolve()
    candidate = (root_resolved / PurePosixPath(clean)).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ManifestError(f"{field} escapes repository root: {rel_path!r}")
    return candidate


def _parse_str_tuple(raw: object, *, field: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(item, str) and item for item in raw):
        raise ManifestError(f"{field} must be a list of non-empty strings")
    return tuple(raw)


def _parse_inputs(raw: object, *, mode: str, name: str, repo_root: Path) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw:
        raise ManifestError(f"entry {name!r}: inputs must be a non-empty list of paths")
    validated = tuple(validate_repo_relative_path(item, field=f"entry {name!r} input") for item in raw)
    if mode in ("dir", "file", "tree") and len(validated) != 1:
        raise ManifestError(f"entry {name!r}: mode {mode!r} requires exactly 1 input path")
    if mode == "python" and not all(item.endswith(".py") for item in validated):
        raise ManifestError(f"entry {name!r}: mode 'python' inputs must be .py files")
    for item in validated:
        resolve_repo_path(repo_root, item, field=f"entry {name!r} input")
    return validated


def _parse_entry(raw: object, *, repo_root: Path) -> CorpusEntry:
    if not isinstance(raw, dict):
        raise ManifestError("each manifest entry must be a JSON object")
    name = raw.get("name")
    suite = raw.get("suite")
    mode = raw.get("mode")
    status = raw.get("status", "frozen")
    if not isinstance(name, str) or not name.strip():
        raise ManifestError(f"manifest entry missing valid 'name': {raw!r}")
    if not isinstance(suite, str) or not suite.strip():
        raise ManifestError(f"entry {name!r}: missing valid 'suite'")
    if mode not in VALID_MODES:
        raise ManifestError(f"entry {name!r}: unsupported mode {mode!r}")
    if status not in VALID_STATUSES:
        raise ManifestError(f"entry {name!r}: unsupported status {status!r}")

    inputs = _parse_inputs(raw.get("inputs"), mode=mode, name=name, repo_root=repo_root)
    sidecar = validate_repo_relative_path(raw.get("sidecar"), field=f"entry {name!r} sidecar")
    resolve_repo_path(repo_root, sidecar, field=f"entry {name!r} sidecar")

    pattern = raw.get("pattern", "*.json")
    if not isinstance(pattern, str) or not pattern:
        raise ManifestError(f"entry {name!r}: pattern must be a non-empty string")
    hex_length = raw.get("hex_length", corpus_hash.SHA256_HEX_LEN)
    if isinstance(hex_length, bool) or not isinstance(hex_length, int) or not (1 <= hex_length <= 64):
        raise ManifestError(f"entry {name!r}: invalid hex_length {hex_length!r}")

    description = raw.get("description", "")
    if not isinstance(description, str):
        raise ManifestError(f"entry {name!r}: description must be a string")

    return CorpusEntry(
        name=name,
        suite=suite,
        mode=mode,
        inputs=inputs,
        sidecar=sidecar,
        status=status,
        pattern=pattern,
        hex_length=hex_length,
        exclude_dirs=_parse_str_tuple(raw.get("exclude_dirs"), field=f"entry {name!r} exclude_dirs"),
        exclude_files=_parse_str_tuple(raw.get("exclude_files"), field=f"entry {name!r} exclude_files"),
        description=description,
    )


def load_manifest(
    manifest_path: Path | None = None,
    *,
    repo_root: Path | None = None,
) -> dict[str, CorpusEntry]:
    """Load and validate a corpus freeze manifest JSON file."""
    root = REPO_ROOT if repo_root is None else repo_root
    path = DEFAULT_MANIFEST if manifest_path is None else manifest_path
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot load corpus manifest {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ManifestError(f"corpus manifest {path} must be a JSON object")
    if data.get("version") != MANIFEST_VERSION:
        raise ManifestError(
            f"corpus manifest {path} has unsupported version {data.get('version')!r} "
            f"(expected {MANIFEST_VERSION})"
        )
    raw_entries = data.get("corpora")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ManifestError(f"corpus manifest {path} must contain a non-empty 'corpora' list")

    entries: dict[str, CorpusEntry] = {}
    for raw_entry in raw_entries:
        entry = _parse_entry(raw_entry, repo_root=root)
        if entry.name in entries:
            raise ManifestError(f"duplicate corpus manifest entry: {entry.name!r}")
        entries[entry.name] = entry
    return entries


def hash_files(
    rel_paths: Sequence[str],
    *,
    repo_root: Path | None = None,
    truncate: int | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest over one or more repo-relative files."""
    if not rel_paths:
        raise ValueError("rel_paths must not be empty")
    if truncate is not None and (isinstance(truncate, bool) or not (1 <= truncate <= 64)):
        raise ValueError(f"truncate must be between 1 and 64, got {truncate!r}")
    root = REPO_ROOT if repo_root is None else repo_root
    digest = hashlib.sha256()
    for rel in sorted(rel_paths):
        path = resolve_repo_path(root, rel, field="corpus input")
        if not path.is_file():
            raise FileNotFoundError(f"corpus input file not found: {rel}")
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    hex_digest = digest.hexdigest()
    return hex_digest[:truncate] if truncate is not None else hex_digest


def compute_digest(entry: CorpusEntry, *, repo_root: Path | None = None) -> str:
    """Compute the deterministic digest for `entry` under `repo_root`."""
    root = REPO_ROOT if repo_root is None else repo_root
    truncate = None if entry.hex_length == corpus_hash.SHA256_HEX_LEN else entry.hex_length
    try:
        if entry.mode == "file":
            target = resolve_repo_path(root, entry.inputs[0], field=f"entry {entry.name!r} input")
            digest = corpus_hash.hash_file(target)
            return digest[:truncate] if truncate is not None else digest
        if entry.mode == "dir":
            target = resolve_repo_path(root, entry.inputs[0], field=f"entry {entry.name!r} input")
            digest = corpus_hash.hash_directory(target, entry.pattern)
            return digest[:truncate] if truncate is not None else digest
        if entry.mode == "tree":
            target = resolve_repo_path(root, entry.inputs[0], field=f"entry {entry.name!r} input")
            return corpus_hash.hash_tree(
                target,
                exclude_dirs=entry.exclude_dirs,
                exclude_files=entry.exclude_files,
                truncate=truncate,
            )
        if entry.mode in ("files", "python"):
            return hash_files(entry.inputs, repo_root=root, truncate=truncate)
    except OSError as exc:
        raise CorpusFreezeError(f"corpus {entry.name!r} input unreadable: {exc}. {REMEDIATION_HINT}") from exc
    raise ManifestError(f"entry {entry.name!r}: unsupported mode {entry.mode!r}")


def _verify_unfrozen(
    entry: CorpusEntry,
    *,
    actual: str,
    sidecar_path: Path,
) -> VerificationResult:
    try:
        expected = corpus_hash.read_sidecar(sidecar_path, hex_length=entry.hex_length)
    except corpus_hash.CorpusDrift as exc:
        return VerificationResult(
            name=entry.name,
            suite=entry.suite,
            frozen=False,
            status="unfrozen",
            actual_digest=actual,
            expected_digest=None,
            sidecar=entry.sidecar,
            reason=str(exc),
        )
    reason = (
        "allow_unfrozen requested"
        if actual == expected
        else f"digest mismatch (expected {expected}, got {actual})"
    )
    return VerificationResult(
        name=entry.name,
        suite=entry.suite,
        frozen=False,
        status="unfrozen",
        actual_digest=actual,
        expected_digest=expected,
        sidecar=entry.sidecar,
        reason=reason,
    )


def verify_entry(
    entry: CorpusEntry,
    *,
    repo_root: Path | None = None,
    allow_unfrozen: bool = False,
) -> VerificationResult:
    """Verify `entry` against its committed sidecar, failing closed by default."""
    root = REPO_ROOT if repo_root is None else repo_root
    sidecar_path = resolve_repo_path(root, entry.sidecar, field=f"entry {entry.name!r} sidecar")
    actual = compute_digest(entry, repo_root=root)

    if allow_unfrozen:
        return _verify_unfrozen(entry, actual=actual, sidecar_path=sidecar_path)

    target_label = ", ".join(entry.inputs)
    try:
        expected = corpus_hash.verify_sidecar(
            actual,
            sidecar_path,
            target=target_label,
            hex_length=entry.hex_length,
        )
    except corpus_hash.CorpusDrift as exc:
        raise CorpusFreezeError(f"{entry.name}: {exc}. {REMEDIATION_HINT}") from exc

    return VerificationResult(
        name=entry.name,
        suite=entry.suite,
        frozen=True,
        status="verified",
        actual_digest=actual,
        expected_digest=expected,
        sidecar=entry.sidecar,
    )


def verify_corpus(
    name: str,
    *,
    manifest_path: Path | None = None,
    repo_root: Path | None = None,
    allow_unfrozen: bool = False,
) -> VerificationResult:
    """Load the manifest and verify the named corpus entry."""
    entries = load_manifest(manifest_path, repo_root=repo_root)
    if name not in entries:
        known = ", ".join(sorted(entries))
        raise ManifestError(f"unknown corpus {name!r}; registered corpora: {known}")
    return verify_entry(entries[name], repo_root=repo_root, allow_unfrozen=allow_unfrozen)


def verify_all(
    *,
    manifest_path: Path | None = None,
    repo_root: Path | None = None,
    include_pending: bool = False,
    allow_unfrozen: bool = False,
) -> list[VerificationResult]:
    """Verify all frozen (or all including pending) corpus entries in the manifest."""
    entries = load_manifest(manifest_path, repo_root=repo_root)
    selected = [entry for entry in entries.values() if include_pending or entry.status == "frozen"]
    return [verify_entry(entry, repo_root=repo_root, allow_unfrozen=allow_unfrozen) for entry in selected]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify frozen evaluation corpora against tools/corpus_manifest.json."
    )
    parser.add_argument(
        "names",
        nargs="*",
        help="Corpus names to verify (defaults to all 'frozen' entries in the manifest).",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Path to corpus_manifest.json.")
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root directory.")
    parser.add_argument(
        "--include-pending",
        action="store_true",
        help="Also verify entries with status 'pending' when no explicit names are given.",
    )
    parser.add_argument(
        "--allow-unfrozen",
        action="store_true",
        help="Do not fail on missing or mismatched sidecars; mark result frozen=false.",
    )
    parser.add_argument(
        "--print-digest",
        metavar="NAME",
        help="Print the current computed digest for a single registered corpus and exit.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def _select_entries(
    entries: dict[str, CorpusEntry],
    names: list[str],
    *,
    include_pending: bool,
) -> list[CorpusEntry]:
    if not names:
        return [e for e in entries.values() if include_pending or e.status == "frozen"]
    selected: list[CorpusEntry] = []
    for name in names:
        if name not in entries:
            known = ", ".join(sorted(entries))
            raise ManifestError(f"unknown corpus {name!r}; registered corpora: {known}")
        selected.append(entries[name])
    return selected


def _format_results(results: list[VerificationResult], *, as_json: bool) -> str:
    if as_json:
        return json.dumps([r.to_dict() for r in results], indent=2)
    lines = []
    for r in results:
        tag = "OK" if r.frozen else "UNFROZEN"
        suffix = f" ({r.reason})" if r.reason else ""
        lines.append(f"{tag} {r.name} {r.actual_digest} [{r.sidecar}]{suffix}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Exits 0 on success, 1 on verification failure, 2 on manifest error."""
    args = _build_parser().parse_args(argv)
    try:
        entries = load_manifest(args.manifest, repo_root=args.repo_root)
        if args.print_digest:
            if args.print_digest not in entries:
                raise ManifestError(f"unknown corpus {args.print_digest!r}")
            print(compute_digest(entries[args.print_digest], repo_root=args.repo_root))
            return 0
        selected = _select_entries(entries, args.names, include_pending=args.include_pending)
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    results: list[VerificationResult] = []
    errors: list[str] = []
    for entry in selected:
        try:
            results.append(verify_entry(entry, repo_root=args.repo_root, allow_unfrozen=args.allow_unfrozen))
        except CorpusFreezeError as exc:
            errors.append(str(exc))

    if results:
        print(_format_results(results, as_json=args.json))
    for err in errors:
        print(f"error: {err}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
