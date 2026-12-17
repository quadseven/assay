"""Shared GitHub CLI (`gh`) runner with bounded concurrency, retries, and atomic disk cache.

Stdlib-only helper used by the GitHub-backed evaluation suites (`pr_review`,
`loom_lanes`, `review_quality`). Cached payloads live strictly under the
gitignored `.cache/github/` directory with SHA-256 filenames so repository
names, credentials, and private hostnames never appear in cache paths.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

DEFAULT_WORKERS = 6
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "github"
DEFAULT_ATTEMPTS = 4
DEFAULT_BASE_BACKOFF = 0.5
DEFAULT_RATE_LIMIT_BACKOFF = 5.0
DEFAULT_MAX_RATE_LIMIT_SLEEP = 60.0
DEFAULT_TIMEOUT = 60.0

T = TypeVar("T")
R = TypeVar("R")


class GitHubError(RuntimeError):
    """A `gh` read that failed or returned unreadable output."""


_TRANSIENT_RE = re.compile(
    r"(?i)"
    r"HTTP 50[0-4]\b"
    r"|50[0-4]\s+(?:Internal Server Error|Not Implemented|Bad Gateway|Service Unavailable|Gateway Timeout)"
    r"|timeout|timed out"
    r"|connection reset|connection refused|broken pipe|TLS handshake|EOF"
    r"|unexpected end of JSON input"
)

_RATE_LIMIT_RE = re.compile(
    r"(?i)"
    r"HTTP 429\b"
    r"|429\s+Too Many Requests"
    r"|secondary rate limit"
    r"|API rate limit exceeded"
    r"|rate limit exceeded"
    r"|abuse detection"
)

_RETRY_AFTER_RE = re.compile(r"(?i)retry-after\s*[:=]\s*(\d+(?:\.\d+)?)")


def is_rate_limited(stderr: str) -> bool:
    """Return True when `gh` stderr indicates an HTTP 403/429 rate-limit pause."""
    return bool(_RATE_LIMIT_RE.search(stderr))


def is_transient_error(stderr: str) -> bool:
    """Return True when `gh` stderr indicates a retryable transient or rate-limit fault."""
    return is_rate_limited(stderr) or bool(_TRANSIENT_RE.search(stderr))


def _retry_delay(
    stderr: str,
    attempt: int,
    *,
    base_backoff: float,
    rate_limit_backoff: float,
    max_rate_limit_sleep: float,
) -> float:
    if is_rate_limited(stderr):
        match = _RETRY_AFTER_RE.search(stderr)
        if match:
            return min(max(float(match.group(1)), 0.0), max_rate_limit_sleep)
        return min(rate_limit_backoff * (2**attempt), max_rate_limit_sleep)
    return base_backoff * (2**attempt)


def _run_gh_once(
    args: tuple[str, ...],
    *,
    timeout: float | None,
    run_fn: Callable[..., Any],
    semaphore: threading.Semaphore | None,
) -> tuple[bool, str, str]:
    cmd = ["gh", *args]
    try:
        if semaphore is not None:
            with semaphore:
                proc = run_fn(cmd, capture_output=True, text=True, timeout=timeout)
        else:
            proc = run_fn(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "", f"timed out after {timeout}s"
    if proc.returncode == 0:
        return True, proc.stdout, ""
    return False, proc.stdout, (proc.stderr or "").strip()


def _execute_gh(
    args: tuple[str, ...],
    *,
    parse: Callable[[str], Any] | None = None,
    attempts: int = DEFAULT_ATTEMPTS,
    base_backoff: float = DEFAULT_BASE_BACKOFF,
    rate_limit_backoff: float = DEFAULT_RATE_LIMIT_BACKOFF,
    max_rate_limit_sleep: float = DEFAULT_MAX_RATE_LIMIT_SLEEP,
    timeout: float | None = DEFAULT_TIMEOUT,
    run_fn: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    semaphore: threading.Semaphore | None = None,
) -> Any:
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    runner = run_fn if run_fn is not None else subprocess.run
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    last_error = ""
    for attempt in range(attempts):
        ok, stdout, stderr = _run_gh_once(
            args,
            timeout=timeout,
            run_fn=runner,
            semaphore=semaphore,
        )
        if ok:
            if parse is None:
                return stdout
            try:
                return parse(stdout)
            except json.JSONDecodeError as exc:
                last_error = f"unexpected end of JSON input ({exc.msg})"
                if attempt + 1 < attempts:
                    sleeper(base_backoff * (2**attempt))
                    continue
                break
        last_error = stderr
        if attempt + 1 < attempts and is_transient_error(stderr):
            delay = _retry_delay(
                stderr,
                attempt,
                base_backoff=base_backoff,
                rate_limit_backoff=rate_limit_backoff,
                max_rate_limit_sleep=max_rate_limit_sleep,
            )
            sleeper(delay)
            continue
        break
    raise GitHubError(f"gh {' '.join(args[:3])} failed: {last_error[:300]}")


def gh(
    *args: str,
    attempts: int = DEFAULT_ATTEMPTS,
    base_backoff: float = DEFAULT_BASE_BACKOFF,
    rate_limit_backoff: float = DEFAULT_RATE_LIMIT_BACKOFF,
    max_rate_limit_sleep: float = DEFAULT_MAX_RATE_LIMIT_SLEEP,
    timeout: float | None = DEFAULT_TIMEOUT,
    run_fn: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    semaphore: threading.Semaphore | None = None,
) -> str:
    """Run `gh` with transient error and rate-limit retries."""
    return _execute_gh(
        args,
        parse=None,
        attempts=attempts,
        base_backoff=base_backoff,
        rate_limit_backoff=rate_limit_backoff,
        max_rate_limit_sleep=max_rate_limit_sleep,
        timeout=timeout,
        run_fn=run_fn,
        sleep_fn=sleep_fn,
        semaphore=semaphore,
    )


def gh_json(
    *args: str,
    attempts: int = DEFAULT_ATTEMPTS,
    base_backoff: float = DEFAULT_BASE_BACKOFF,
    rate_limit_backoff: float = DEFAULT_RATE_LIMIT_BACKOFF,
    max_rate_limit_sleep: float = DEFAULT_MAX_RATE_LIMIT_SLEEP,
    timeout: float | None = DEFAULT_TIMEOUT,
    run_fn: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    semaphore: threading.Semaphore | None = None,
) -> Any:
    """Run `gh` and parse stdout as JSON, retrying transient faults and truncated JSON."""
    return _execute_gh(
        args,
        parse=lambda out: json.loads(out or "null"),
        attempts=attempts,
        base_backoff=base_backoff,
        rate_limit_backoff=rate_limit_backoff,
        max_rate_limit_sleep=max_rate_limit_sleep,
        timeout=timeout,
        run_fn=run_fn,
        sleep_fn=sleep_fn,
        semaphore=semaphore,
    )


def gh_jsonl(
    *args: str,
    attempts: int = DEFAULT_ATTEMPTS,
    base_backoff: float = DEFAULT_BASE_BACKOFF,
    rate_limit_backoff: float = DEFAULT_RATE_LIMIT_BACKOFF,
    max_rate_limit_sleep: float = DEFAULT_MAX_RATE_LIMIT_SLEEP,
    timeout: float | None = DEFAULT_TIMEOUT,
    run_fn: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    semaphore: threading.Semaphore | None = None,
) -> list[Any]:
    """Run `gh` and parse newline-delimited JSON, retrying transient faults and truncated JSON."""
    return _execute_gh(
        args,
        parse=lambda out: [json.loads(line) for line in out.splitlines() if line.strip()],
        attempts=attempts,
        base_backoff=base_backoff,
        rate_limit_backoff=rate_limit_backoff,
        max_rate_limit_sleep=max_rate_limit_sleep,
        timeout=timeout,
        run_fn=run_fn,
        sleep_fn=sleep_fn,
        semaphore=semaphore,
    )


def accepts_semaphore(fn: Callable[..., Any]) -> bool:
    """Return True when `fn` declares an explicit `semaphore` keyword parameter.

    Handles `functools.partial` wrappers via `inspect.signature`. Bare `**kwargs`
    catch-all stubs return False because they may silently ignore `semaphore`
    instead of acquiring it; callers should guard those with `with semaphore:`.
    """
    try:
        param = inspect.signature(fn).parameters.get("semaphore")
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def call_with_semaphore(
    fn: Callable[..., R],
    *args: Any,
    semaphore: threading.Semaphore | None = None,
    **kwargs: Any,
) -> R:
    """Invoke `fn`, forwarding `semaphore` if accepted or guarding with `with semaphore:`."""
    if semaphore is None:
        return fn(*args, **kwargs)
    if accepts_semaphore(fn):
        return fn(*args, semaphore=semaphore, **kwargs)
    with semaphore:
        return fn(*args, **kwargs)


def map_bounded(
    items: Sequence[T],
    fn: Callable[[T], R],
    *,
    max_workers: int = DEFAULT_WORKERS,
) -> list[R]:
    """Apply `fn` across `items` with a bounded ThreadPoolExecutor, preserving input order."""
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")
    if not items:
        return []
    if max_workers == 1 or len(items) == 1:
        return [fn(item) for item in items]
    workers = min(max_workers, len(items))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, item) for item in items]
        return [future.result() for future in futures]


class DiskCache:
    """Atomic file-per-key JSON disk cache under `.cache/github/`.

    Keys are hashed with SHA-256 so repository names, paths, and identifiers
    never appear in cache filenames. Writes go to a temporary file in the same
    directory and are promoted via `os.replace` for atomic visibility so
    concurrent workers never observe partially written entries. Per-write
    `os.fsync` is opt-in and off by default because the cache is reconstructible
    and `read()` treats missing or corrupt entries as misses.
    """

    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)

    @staticmethod
    def key_digest(parts: Sequence[str | int]) -> str:
        canonical = json.dumps([str(p) for p in parts], separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def path_for(self, parts: Sequence[str | int]) -> Path:
        digest = self.key_digest(parts)
        return self.cache_dir / digest[:2] / f"{digest}.json"

    def read(self, parts: Sequence[str | int]) -> tuple[bool, Any]:
        """Return `(True, value)` on cache hit, or `(False, None)` on miss/corrupt entry."""
        path = self.path_for(parts)
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return False, None
        try:
            return True, json.loads(raw)
        except json.JSONDecodeError:
            return False, None

    def write(self, parts: Sequence[str | int], value: Any, *, fsync: bool = False) -> Path:
        """Atomically write `value` to disk using a temp file + `os.replace`.

        `os.replace` provides atomic visibility without a per-write disk sync.
        Pass `fsync=True` to flush and `os.fsync` the temp file before promotion
        when durability across power loss is required.
        """
        path = self.path_for(parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(value, ensure_ascii=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                if fsync:
                    handle.flush()
                    os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return path

    def get_or_fetch(
        self,
        parts: Sequence[str | int],
        fetch_fn: Callable[[], T],
        *,
        no_cache: bool = False,
    ) -> T:
        """Return cached value or call `fetch_fn` and persist atomically.

        When `no_cache=True`, skips cache reads, calls `fetch_fn`, and refreshes
        the cache entry on disk.
        """
        if not no_cache:
            hit, value = self.read(parts)
            if hit:
                return value
        fresh = fetch_fn()
        self.write(parts, fresh)
        return fresh
