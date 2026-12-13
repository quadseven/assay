"""Root-contained path checks and symlink-safe file reads for fleet steering.

Steering trees under test may be PR-authored, so every read must stay inside
the configured `--root` directory and must never follow symlinks (neither leaf
file symlinks nor intermediate directory symlinks).
"""

from __future__ import annotations

import os
import stat
from pathlib import Path


def is_plain_relative(rel: str) -> bool:
    """True when `rel` is a non-empty relative path without leading `/` or `..`."""
    if not rel or "\x00" in rel or rel.startswith("/"):
        return False
    path = Path(rel)
    if path.is_absolute():
        return False
    parts = path.parts
    return bool(parts) and ".." not in parts


def _relative_parts(root: Path, root_resolved: Path, candidate: Path) -> tuple[str, ...] | None:
    rel: Path | None = None
    for base in (root, root_resolved):
        try:
            rel = candidate.relative_to(base)
            break
        except ValueError:
            continue
    if rel is None or not rel.parts or ".." in rel.parts:
        return None
    return rel.parts


def resolve_contained(root: Path, candidate: Path) -> Path | None:
    """Resolve `candidate` inside `root`, rejecting symlinks and escapes.

    Returns the resolved path when every component below `root` is not a
    symlink and the resolved target sits strictly inside `root.resolve()`.
    Returns `None` otherwise.
    """
    root_resolved = root.resolve()
    parts = _relative_parts(root, root_resolved, candidate)
    if parts is None:
        return None
    current = root_resolved
    for part in parts:
        current = current / part
        if current.is_symlink():
            return None
    try:
        resolved = current.resolve()
    except OSError:
        return None
    if resolved == root_resolved or not resolved.is_relative_to(root_resolved):
        return None
    return resolved


def _open_contained_fd(root_resolved: Path, parts: tuple[str, ...]) -> int:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if os.open in os.supports_dir_fd:
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        dir_fd = os.open(root_resolved, dir_flags)
        try:
            for part in parts[:-1]:
                next_fd = os.open(part, dir_flags | nofollow, dir_fd=dir_fd)
                os.close(dir_fd)
                dir_fd = next_fd
            return os.open(parts[-1], os.O_RDONLY | nofollow, dir_fd=dir_fd)
        finally:
            os.close(dir_fd)
    return os.open(root_resolved.joinpath(*parts), os.O_RDONLY | nofollow)


def read_contained_text(root: Path, candidate: Path, *, max_bytes: int | None = None) -> str | None:
    """Read a UTF-8 regular file strictly contained inside `root`.

    Rejects file symlinks, intermediate directory symlinks, paths escaping
    `root.resolve()`, non-regular files, files exceeding `max_bytes`, and
    unreadable or non-UTF-8 files by returning `None`.
    """
    resolved = resolve_contained(root, candidate)
    if resolved is None:
        return None
    root_resolved = root.resolve()
    parts = _relative_parts(root, root_resolved, candidate)
    if parts is None:
        return None
    fd = -1
    try:
        fd = _open_contained_fd(root_resolved, parts)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        if max_bytes is not None and st.st_size > max_bytes:
            return None
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1
            return handle.read()
    except (OSError, UnicodeDecodeError):
        return None
    finally:
        if fd >= 0:
            os.close(fd)
