"""Shared stdlib-only SHA-256 corpus hashing and sidecar verification helpers.

Provides deterministic digests matching the existing suite formats:
- Single-file SHA-256 (`suites/pr_review`, `suites/review_quality`)
- Sorted directory glob SHA-256 (`suites/loom_gates`, `suites/fleet_steering`)
- Recursive tree SHA-256 with exclusions and optional truncation (`suites/agentic_coding`)
- Bare-hash and `sha256sum`-format `corpus.sha256` sidecar parsing and verification
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Collection
from pathlib import Path

SHA256_HEX_LEN = 64
_HEX_CHARS_RE = re.compile(r"^[0-9a-f]+$")


class CorpusDrift(RuntimeError):
    """A corpus sidecar is missing, unreadable, malformed, or disagrees with disk."""


def _validate_hex_length(length: int, name: str) -> None:
    if isinstance(length, bool) or length < 1 or length > SHA256_HEX_LEN:
        raise ValueError(f"{name} must be between 1 and {SHA256_HEX_LEN}, got {length!r}")


def is_sha256_hex(value: object, *, length: int = SHA256_HEX_LEN) -> bool:
    """Return True when `value` is a lowercase hexadecimal digest of `length` chars."""
    _validate_hex_length(length, "length")
    return isinstance(value, str) and len(value) == length and bool(_HEX_CHARS_RE.fullmatch(value))


def hash_file(path: Path) -> str:
    """Return the 64-character SHA-256 hex digest of a single file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def hash_directory(directory: Path, pattern: str = "*.json") -> str:
    """Return the SHA-256 hex digest over sorted files matching `pattern` in `directory`.

    Hashes each matching file's name and raw bytes separated by NUL bytes,
    matching `lg_corpus.fingerprint()` and `fs_corpus.fingerprint()` byte-for-byte.
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {directory}")
    digest = hashlib.sha256()
    for path in sorted(directory.glob(pattern)):
        if not path.is_file():
            continue
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def hash_tree(
    root: Path,
    *,
    exclude_dirs: Collection[str] = (),
    exclude_files: Collection[str] = (),
    truncate: int | None = None,
) -> str:
    """Return the SHA-256 hex digest over all files recursively under `root`.

    Skips files under any directory name in `exclude_dirs` or with a basename in
    `exclude_files`, and optionally truncates the hex digest to `truncate` chars
    to match `ac_corpus.corpus_fingerprint()` byte-for-byte.
    """
    if truncate is not None:
        _validate_hex_length(truncate, "truncate")
    if not root.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {root}")
    excluded_dirs = frozenset(exclude_dirs)
    excluded_files = frozenset(exclude_files)
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in excluded_dirs for part in rel.parts) or path.name in excluded_files:
            continue
        digest.update(str(rel).encode("utf-8"))
        digest.update(path.read_bytes())
    hex_digest = digest.hexdigest()
    return hex_digest[:truncate] if truncate is not None else hex_digest


def read_sidecar(sidecar: Path, *, hex_length: int = SHA256_HEX_LEN) -> str:
    """Read and validate a bare-hash or `sha256sum`-format digest from `sidecar`.

    Ignores blank lines and surrounding whitespace. Raises `CorpusDrift` when
    the sidecar is missing, unreadable, empty, multi-line, or malformed.
    """
    _validate_hex_length(hex_length, "hex_length")
    try:
        text = sidecar.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CorpusDrift(f"cannot read corpus sidecar {sidecar}: {exc}") from exc
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise CorpusDrift(f"malformed corpus sidecar {sidecar}: empty file")
    if len(lines) != 1:
        raise CorpusDrift(f"malformed corpus sidecar {sidecar}: expected 1 digest line, got {len(lines)}")
    digest = lines[0].split(None, 1)[0]
    if not is_sha256_hex(digest, length=hex_length):
        raise CorpusDrift(
            f"malformed corpus sidecar {sidecar}: expected {hex_length}-char lowercase hex digest, "
            f"got {digest!r}"
        )
    return digest


def verify_sidecar(
    actual: str,
    sidecar: Path,
    *,
    target: Path | str | None = None,
    hex_length: int = SHA256_HEX_LEN,
) -> str:
    """Compare `actual` against the digest recorded in `sidecar`.

    Returns the verified digest, or raises `CorpusDrift` naming the sidecar path
    and expected vs. actual digest when missing, malformed, or mismatched.
    """
    expected = read_sidecar(sidecar, hex_length=hex_length)
    if actual != expected:
        subject = (
            f"{target} does not match {sidecar}" if target is not None else f"corpus does not match {sidecar}"
        )
        raise CorpusDrift(f"{subject} (expected {expected}, got {actual})")
    return expected
