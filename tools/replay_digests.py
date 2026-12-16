"""Shared immutable compare-diff fetcher and fail-closed SHA-256 replay digest verifier.

Stdlib-only helper used by `suites/pr_review` (`prr_corpus.py`, `prr_replay.py`)
and `suites/review_quality` (`rq_history.py`). Loads the committed sidecar
`suites/pr_review/replay_digests.json` by default and fails closed when expected
digests are absent, malformed, or mismatched unless explicitly bypassed with
`allow_unverified=True`.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import gh_client

DEFAULT_SIDECAR = Path(__file__).resolve().parent.parent / "suites" / "pr_review" / "replay_digests.json"
SIDECAR_VERSION = 1
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class ReplayDigestError(RuntimeError):
    """Sidecar manifest is missing/invalid or a fetched input failed digest verification."""


def is_sha256_hex(value: object) -> bool:
    """Return True when `value` is a 64-character lowercase hexadecimal SHA-256 digest."""
    return isinstance(value, str) and bool(_HEX64_RE.fullmatch(value))


def normalize_pr_text(title: str | None, body: str | None) -> dict[str, str]:
    """Canonicalize PR title and body line endings and surrounding whitespace."""
    return {
        "title": (title or "").replace("\r\n", "\n").strip(),
        "body": (body or "").replace("\r\n", "\n").strip(),
    }


def diff_digest(diff: str) -> str:
    """SHA-256 hex digest of a unified diff string."""
    return hashlib.sha256(diff.encode("utf-8")).hexdigest()


def pr_text_digest(title: str | None, body: str | None) -> str:
    """SHA-256 hex digest of canonicalized PR title and body."""
    canonical = json.dumps(
        normalize_pr_text(title, body),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _accepts_semaphore(fn: Callable[..., object]) -> bool:
    try:
        param = inspect.signature(fn).parameters.get("semaphore")
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def fetch_compare_diff(
    repo: str,
    base_sha: str,
    head_sha: str,
    *,
    cache: gh_client.DiskCache | None = None,
    no_cache: bool = False,
    gh_fn: Callable[..., str] | None = None,
    semaphore: threading.Semaphore | None = None,
) -> str:
    """Fetch unified diff via the immutable `repos/{repo}/compare/{base}...{head}` endpoint."""
    disk = cache if cache is not None else gh_client.DiskCache()
    runner = gh_fn if gh_fn is not None else gh_client.gh
    args = (
        "api",
        f"repos/{repo}/compare/{base_sha}...{head_sha}",
        "-H",
        "Accept: application/vnd.github.diff",
    )

    def _fetch() -> str:
        if semaphore is None:
            return runner(*args)
        if _accepts_semaphore(runner):
            return runner(*args, semaphore=semaphore)
        with semaphore:
            return runner(*args)

    return disk.get_or_fetch(
        ("compare_diff", repo, base_sha, head_sha),
        _fetch,
        no_cache=no_cache,
    )


def load_sidecar(path: Path = DEFAULT_SIDECAR) -> dict[str, dict[str, str]]:
    """Load and validate the committed replay_digests.json sidecar mapping."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReplayDigestError(f"cannot read replay digests sidecar {path}: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("digests"), dict):
        raise ReplayDigestError(
            f"malformed replay digests sidecar {path}: expected object with 'digests' map"
        )
    out: dict[str, dict[str, str]] = {}
    for cid, entry in raw["digests"].items():
        if not isinstance(cid, str) or not isinstance(entry, dict):
            raise ReplayDigestError(f"malformed replay digests entry for {cid!r} in {path}")
        out[cid] = dict(entry)
    return out


def write_sidecar(
    digests: Mapping[str, Mapping[str, str]],
    path: Path = DEFAULT_SIDECAR,
) -> Path:
    """Validate and write a deterministic replay_digests.json sidecar."""
    ordered: dict[str, dict[str, str]] = {}
    for cid in sorted(digests):
        entry = digests[cid]
        diff_hash = entry.get("diff_sha256")
        text_hash = entry.get("pr_text_sha256")
        if not is_sha256_hex(diff_hash) or not is_sha256_hex(text_hash):
            raise ReplayDigestError(f"{cid}: both diff_sha256 and pr_text_sha256 must be 64-char hex")
        ordered[cid] = {
            "diff_sha256": str(diff_hash),
            "pr_text_sha256": str(text_hash),
        }
    body = {"version": SIDECAR_VERSION, "digests": ordered}
    path.write_text(json.dumps(body, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    return path


def resolve_expected_digests(
    case: Mapping[str, object],
    digests: Mapping[str, Mapping[str, str]] | None = None,
) -> Mapping[str, str] | None:
    """Resolve expected digests from inline `case['replay_digests']` or the sidecar map."""
    inline = case.get("replay_digests")
    if isinstance(inline, Mapping):
        return inline
    if digests is not None:
        cid = case.get("id")
        if isinstance(cid, str):
            entry = digests.get(cid)
            if isinstance(entry, Mapping):
                return entry
    return None


def _missing_fields(expected: Mapping[str, str] | None, *, require_pr_text: bool) -> list[str]:
    if not isinstance(expected, Mapping):
        return ["diff_sha256", "pr_text_sha256"] if require_pr_text else ["diff_sha256"]
    missing: list[str] = []
    if not is_sha256_hex(expected.get("diff_sha256")):
        missing.append("diff_sha256")
    if require_pr_text and not is_sha256_hex(expected.get("pr_text_sha256")):
        missing.append("pr_text_sha256")
    return missing


def verify_case_digests(
    case: Mapping[str, object],
    diff: str,
    text: Mapping[str, str | None] | None = None,
    digests: Mapping[str, Mapping[str, str]] | None = None,
    *,
    require_pr_text: bool = True,
    allow_unverified: bool = False,
) -> str | None:
    """Verify fetched diff (and optionally PR text) against pinned SHA-256 digests fail-closed.

    Returns `None` when verification succeeds (or `allow_unverified=True`), or a
    diagnostic error string describing missing digests or input drift.
    """
    if allow_unverified:
        return None
    cid = str(case.get("id", "<unknown>"))
    expected = resolve_expected_digests(case, digests)
    missing = _missing_fields(expected, require_pr_text=require_pr_text)
    if missing:
        return f"missing replay digest: {cid} lacks valid {', '.join(missing)}"
    assert expected is not None
    mismatches: list[str] = []
    expected_diff = expected["diff_sha256"]
    actual_diff = diff_digest(diff)
    if actual_diff != expected_diff:
        mismatches.append(f"diff_sha256 expected {expected_diff[:12]}, got {actual_diff[:12]}")
    if require_pr_text:
        expected_text = expected["pr_text_sha256"]
        # Guard against text=None (or any non-Mapping) so callers never hit AttributeError.
        title = None if not isinstance(text, Mapping) else text.get("title")
        body = None if not isinstance(text, Mapping) else text.get("body")
        actual_text = pr_text_digest(title, body)
        if actual_text != expected_text:
            mismatches.append(f"pr_text_sha256 expected {expected_text[:12]}, got {actual_text[:12]}")
    if mismatches:
        return f"input drift: {'; '.join(mismatches)}"
    return None


def verify_diff_digest(
    case: Mapping[str, object],
    diff: str,
    digests: Mapping[str, Mapping[str, str]] | None = None,
    *,
    allow_unverified: bool = False,
) -> str | None:
    """Verify only `diff_sha256` for a case fail-closed."""
    return verify_case_digests(
        case,
        diff,
        None,
        digests,
        require_pr_text=False,
        allow_unverified=allow_unverified,
    )


def check_sidecar_coverage(
    cases: Sequence[Mapping[str, object]],
    digests: Mapping[str, Mapping[str, str]],
) -> list[str]:
    """Return error strings for missing/invalid case digests or unexpected extra entries."""
    errors: list[str] = []
    case_ids: set[str] = set()
    for case in cases:
        cid = str(case["id"])
        case_ids.add(cid)
        entry = digests.get(cid)
        missing = _missing_fields(entry, require_pr_text=True)
        if missing:
            errors.append(f"{cid}: missing or invalid {', '.join(missing)}")
    for extra in sorted(set(digests) - case_ids):
        errors.append(f"{extra}: extra entry not in public cases.json")
    return errors
