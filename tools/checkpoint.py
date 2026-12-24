"""Stdlib-only opt-in thread-safe JSONL checkpoint and reply cache primitives.

Provides two narrow persistence helpers for long-running evaluation suites:
- ``RunCheckpoint``: run-level item checkpoints with metadata validation,
  ``fsync`` durability, and crash-safe recovery of truncated trailing lines.
- ``ReplyCache``: content-addressed model reply caching keyed by
  ``(scope, tier, config, messages, occurrence)`` with thread-safe append,
  ``fsync`` durability, and truncated-tail recovery.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import threading
import weakref
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

log = logging.getLogger(__name__)

_CHECKPOINT_SCHEMA_VERSION = 1
_CACHE_SCHEMA_VERSION = 2
_DEFAULT_SCOPE = "__default__"
_MISSING = object()

_CONFIG_SAMPLING_ATTRS = (
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "stop",
    "reasoning_effort",
    "thinking",
    "thinking_budget",
    "response_format",
    "extra_body",
    "sampling_params",
    "params",
    "options",
)


class CheckpointError(ValueError):
    """Raised when a checkpoint or cache JSONL file cannot be safely resumed."""


def _canonicalize(value: object) -> object:
    """Convert a config value into a deterministic JSON-serializable structure."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    enum_val = getattr(value, "value", _MISSING)
    if enum_val is not _MISSING and not isinstance(value, type):
        return _canonicalize(enum_val)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _canonicalize(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _canonicalize(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(v) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize(v) for v in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":")))
    return str(value)


def _config_fingerprint(config: object) -> dict[str, object]:
    """Extract canonical model and sampling settings from a backend config."""
    if config is None:
        return {}
    is_dict = isinstance(config, dict)
    fp: dict[str, object] = {}
    for attr in ("model", *_CONFIG_SAMPLING_ATTRS):
        val = config.get(attr, _MISSING) if is_dict else getattr(config, attr, _MISSING)
        if val is not _MISSING and val is not None:
            fp[attr] = _canonicalize(val)
    return fp


def _truncate_file(path: Path, offset: int) -> None:
    """Truncate ``path`` to ``offset`` bytes and fsync the descriptor."""
    with path.open("r+b") as fh:
        fh.truncate(offset)
        fh.flush()
        os.fsync(fh.fileno())


def _parse_json_line(raw_line: bytes, *, path: Path, line_no: int) -> dict[str, Any]:
    """Decode and parse one JSON object line."""
    try:
        text = raw_line.decode("utf-8").strip()
        record = json.loads(text)
    except (UnicodeDecodeError, ValueError) as exc:
        raise CheckpointError(
            f"checkpoint {path} line {line_no} is not valid JSON: {exc}; "
            "remove or repair the file before resuming"
        ) from exc
    if not isinstance(record, dict):
        raise CheckpointError(f"checkpoint {path} line {line_no} is not a JSON object")
    return record


def _find_last_nonempty_index(raw_lines: list[bytes]) -> int:
    """Return index of the final non-empty line, or -1 when none exist."""
    for idx in range(len(raw_lines) - 1, -1, -1):
        if raw_lines[idx].strip():
            return idx
    return -1


def _append_trailing_newline(path: Path) -> None:
    """Append a newline byte to ``path`` and fsync the descriptor."""
    with path.open("ab") as fh:
        fh.write(b"\n")
        fh.flush()
        os.fsync(fh.fileno())


def _load_jsonl_records(path: Path, *, truncate_corrupt_tail: bool = True) -> list[dict[str, Any]]:
    """Load JSON object lines from ``path``, safely recovering a truncated tail.

    If the final non-empty line is truncated or invalid JSON (as after a crash
    mid-write), it is ignored and—when ``truncate_corrupt_tail`` is True—the
    file is truncated back to the end of the last valid line so subsequent
    appends start cleanly on a newline boundary. Mid-file corruption always
    raises ``CheckpointError``.
    """
    if not path.exists():
        return []

    raw_lines = path.read_bytes().splitlines(keepends=True)
    last_nonempty_idx = _find_last_nonempty_index(raw_lines)
    if last_nonempty_idx == -1:
        return []

    records: list[dict[str, Any]] = []
    offset = 0
    last_valid_offset = 0
    needs_trailing_newline = False

    for idx, raw_line in enumerate(raw_lines[: last_nonempty_idx + 1]):
        if not raw_line.strip():
            offset += len(raw_line)
            last_valid_offset = offset
            continue

        try:
            record = _parse_json_line(raw_line, path=path, line_no=idx + 1)
        except CheckpointError:
            if idx != last_nonempty_idx:
                raise
            log.warning(
                "Ignoring truncated/corrupt trailing line %d in %s; recovering %d valid record(s)",
                idx + 1,
                path,
                len(records),
            )
            if truncate_corrupt_tail:
                _truncate_file(path, last_valid_offset)
            return records

        records.append(record)
        offset += len(raw_line)
        last_valid_offset = offset
        needs_trailing_newline = not raw_line.endswith(b"\n")

    if needs_trailing_newline and truncate_corrupt_tail:
        _append_trailing_newline(path)
    return records


def _metadata_values_equal(left: Any, right: Any) -> bool:
    """Compare metadata values while rejecting bool-vs-number coercion (True != 1, False != 0)."""
    if left is _MISSING or right is _MISSING:
        return left is right
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(_metadata_values_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return False
        return all(_metadata_values_equal(a, b) for a, b in zip(left, right, strict=True))
    return bool(left == right)


def _validate_metadata(
    expected: Mapping[str, Any],
    actual: Any,
    *,
    path: Path,
) -> None:
    """Ensure checkpoint header metadata matches the current run's metadata."""
    if not isinstance(actual, dict):
        raise CheckpointError(f"checkpoint {path} header 'metadata' is not a JSON object")
    expected_dict = dict(expected)
    all_keys = sorted(set(expected_dict) | set(actual))
    for key in all_keys:
        if not _metadata_values_equal(actual.get(key, _MISSING), expected_dict.get(key, _MISSING)):
            raise CheckpointError(
                f"checkpoint {path} metadata mismatch for {key!r}: "
                f"checkpoint has {actual.get(key)!r}, current run has {expected_dict.get(key)!r}; "
                "remove the checkpoint or re-run with matching flags"
            )


class RunCheckpoint:
    """Thread-safe JSONL checkpoint store for run-level completed items.

    Stores a ``{"type": "meta", "version": 1, "metadata": {...}}`` header
    followed by ``{"type": "item", "key": ..., "value": ...}`` lines. Every
    write is serialized under a lock and flushed (+ ``os.fsync`` by default)
    so interrupted runs preserve completed items.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        metadata: Mapping[str, Any] | None = None,
        fsync: bool = True,
    ) -> None:
        self.path = Path(path)
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        self._fsync = fsync
        self._lock = threading.Lock()
        self._items: dict[str, Any] = {}
        self._header_written = False
        self._file: TextIO | None = None
        self._finalizer: weakref.finalize | None = None
        self._load_existing()

    def _load_existing(self) -> None:
        records = _load_jsonl_records(self.path)
        if not records:
            return
        header = records[0]
        if header.get("type") != "meta" or header.get("version") != _CHECKPOINT_SCHEMA_VERSION:
            raise CheckpointError(f"checkpoint {self.path} line 1 is missing a valid metadata header")
        _validate_metadata(self.metadata, header.get("metadata"), path=self.path)
        self._header_written = True
        for idx, record in enumerate(records[1:], start=2):
            if (
                record.get("type") != "item"
                or not isinstance(record.get("key"), str)
                or "value" not in record
            ):
                raise CheckpointError(f"checkpoint {self.path} line {idx} is not a valid item record")
            self._items[record["key"]] = record["value"]

    def _ensure_open_locked(self) -> TextIO:
        if self._file is None or self._file.closed:
            if self._finalizer is not None:
                self._finalizer.detach()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", encoding="utf-8")
            self._finalizer = weakref.finalize(self, self._file.close)
        return self._file

    def _write_line_locked(self, payload: dict[str, Any]) -> None:
        handle = self._ensure_open_locked()
        handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
        handle.flush()
        if self._fsync:
            os.fsync(handle.fileno())

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._items

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def get(self, key: str, default: Any = None) -> Any:
        """Return the recorded value for ``key``, or ``default`` if absent."""
        with self._lock:
            return self._items.get(key, default)

    def items(self) -> dict[str, Any]:
        """Return a shallow copy of all recorded ``{key: value}`` entries."""
        with self._lock:
            return dict(self._items)

    def record(self, key: str, value: Any) -> None:
        """Durably append a completed item record for ``key``."""
        if not isinstance(key, str) or not key:
            raise ValueError("checkpoint key must be a non-empty string")
        with self._lock:
            if not self._header_written:
                self._write_line_locked(
                    {
                        "type": "meta",
                        "version": _CHECKPOINT_SCHEMA_VERSION,
                        "metadata": self.metadata,
                    }
                )
                self._header_written = True
            self._write_line_locked({"type": "item", "key": key, "value": value})
            self._items[key] = value

    def close(self) -> None:
        """Close the underlying file handle if open."""
        with self._lock:
            finalizer = self._finalizer
            self._finalizer = None
            handle = self._file
            self._file = None
            if finalizer is not None:
                finalizer()
            elif handle is not None:
                handle.close()

    def __enter__(self) -> RunCheckpoint:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class ReplyCache:
    """Content-addressed model call cache keyed by (scope, tier, config, messages, occurrence).

    Every outcome is kept, failures too (a status, or the transport error's
    name), so a rerun walks a review chain identically to the first run.
    Thread-safe; appends one JSON line per new outcome with ``flush()`` and
    optional ``os.fsync()`` (enabled by default), and tolerates a truncated
    trailing line on crash recovery.
    """

    def __init__(self, path: Path | str, *, fsync: bool = True) -> None:
        self.path = Path(path)
        self._fsync = fsync
        self._lock = threading.Lock()
        self._rows: dict[str, dict[str, Any]] = {}
        self._seen: Counter[tuple[str, str]] = Counter()
        self._file: TextIO | None = None
        self._finalizer: weakref.finalize | None = None
        self.hits = 0
        self.misses = 0
        self.models: Counter[str] = Counter()
        for row in _load_jsonl_records(self.path):
            key = row.get("key")
            if not isinstance(key, str):
                raise CheckpointError(f"reply cache {self.path} contains a row without a string 'key'")
            self._rows[key] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def digest(tier: str, messages: list[dict[str, Any]], config: object = None) -> str:
        """Compute a deterministic SHA-256 digest for ``(tier, config, messages)``."""
        payload = {
            "v": _CACHE_SCHEMA_VERSION,
            "tier": tier,
            "config": _config_fingerprint(config),
            "messages": messages,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()

    def _record_model(self, row: dict[str, Any]) -> None:
        if "body" in row:
            self.models[row.get("model") or "?"] += 1

    def next_key(self, digest: str, scope: str = _DEFAULT_SCOPE) -> str:
        """Allocate the next sequential occurrence key for ``(scope, digest)``."""
        with self._lock:
            slot = (scope, digest)
            idx = self._seen[slot]
            self._seen[slot] = idx + 1
            return f"{scope}:{digest}:{idx}"

    def reserve(self, digest: str, *, scope: str = _DEFAULT_SCOPE) -> tuple[str, dict[str, Any] | None]:
        """Atomically allocate the next occurrence key for ``(scope, digest)``
        and return ``(key, cached_row_or_None)``."""
        with self._lock:
            slot = (scope, digest)
            idx = self._seen[slot]
            self._seen[slot] = idx + 1
            key = f"{scope}:{digest}:{idx}"
            row = self._rows.get(key)
            if row is not None:
                self._record_model(row)
                self.hits += 1
            return key, row

    def get(self, key: str) -> dict[str, Any] | None:
        """Look up a cached row by full key."""
        with self._lock:
            row = self._rows.get(key)
            if row is not None:
                self._record_model(row)
                self.hits += 1
            return row

    def put(self, key: str, row: dict[str, Any]) -> None:
        """Durably append a new reply row under ``key``."""
        stored = {"key": key, **row}
        line = json.dumps(stored) + "\n"
        with self._lock:
            self._rows[key] = stored
            self._record_model(stored)
            self.misses += 1
            if self._file is None or self._file.closed:
                if self._finalizer is not None:
                    self._finalizer.detach()
                self._file = self.path.open("a", encoding="utf-8")
                self._finalizer = weakref.finalize(self, self._file.close)
            self._file.write(line)
            self._file.flush()
            if self._fsync:
                os.fsync(self._file.fileno())

    def close(self) -> None:
        """Close the underlying append handle if open."""
        with self._lock:
            finalizer = self._finalizer
            self._finalizer = None
            handle = self._file
            self._file = None
            if finalizer is not None:
                finalizer()
            elif handle is not None:
                handle.close()

    def __enter__(self) -> ReplyCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
