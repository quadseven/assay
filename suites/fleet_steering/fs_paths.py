"""Root-contained path checks and symlink-safe file reads for fleet steering.

Steering trees under test may be PR-authored, so every read must stay inside
the configured `--root` directory and must never follow symlinks (neither leaf
file symlinks nor intermediate directory symlinks).
"""

from __future__ import annotations

import os
import stat
from collections.abc import Callable, Iterator
from collections.abc import Set as AbstractSet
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


def _resolve_contained_parts(root: Path, candidate: Path) -> tuple[Path, tuple[str, ...], Path] | None:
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
    return root_resolved, parts, resolved


def resolve_contained(root: Path, candidate: Path) -> Path | None:
    """Resolve `candidate` inside `root`, rejecting symlinks and escapes.

    Returns the resolved path when every component below `root` is not a
    symlink and the resolved target sits strictly inside `root.resolve()`.
    Returns `None` otherwise.
    """
    resolved_info = _resolve_contained_parts(root, candidate)
    return None if resolved_info is None else resolved_info[2]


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


def _read_fd_text(fd: int, *, max_bytes: int | None = None) -> str | None:
    """Read UTF-8 text from an open regular-file descriptor, always closing `fd`."""
    try:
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


def read_contained_text(root: Path, candidate: Path, *, max_bytes: int | None = None) -> str | None:
    """Read a UTF-8 regular file strictly contained inside `root`.

    Rejects file symlinks, intermediate directory symlinks, paths escaping
    `root.resolve()`, non-regular files, files exceeding `max_bytes`, and
    unreadable or non-UTF-8 files by returning `None`.
    """
    resolved_info = _resolve_contained_parts(root, candidate)
    if resolved_info is None:
        return None
    root_resolved, parts, _ = resolved_info
    try:
        fd = _open_contained_fd(root_resolved, parts)
    except OSError:
        return None
    return _read_fd_text(fd, max_bytes=max_bytes)


def _open_and_read_at(
    dir_fd: int,
    name: str,
    *,
    max_bytes: int | None,
    nofollow: int,
) -> str | None:
    try:
        fd = os.open(name, os.O_RDONLY | nofollow, dir_fd=dir_fd)
    except OSError:
        return None
    return _read_fd_text(fd, max_bytes=max_bytes)


def _walk_dir_fd(
    dir_fd: int,
    prefix: tuple[str, ...],
    *,
    skip_dirs: AbstractSet[str],
    max_bytes: int | None,
    include: Callable[[str], bool] | None,
    dir_flags: int,
    nofollow: int,
) -> Iterator[tuple[tuple[str, ...], str]]:
    subdirs: list[str] = []
    file_names: list[str] = []
    try:
        with os.scandir(dir_fd) as entries:
            for entry in entries:
                name = entry.name
                if name in skip_dirs:
                    continue
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        subdirs.append(name)
                    elif entry.is_file(follow_symlinks=False):
                        file_names.append(name)
                except OSError:
                    continue
    except OSError:
        return

    for name in file_names:
        parts = (*prefix, name)
        if include is not None and not include("/".join(parts)):
            continue
        text = _open_and_read_at(dir_fd, name, max_bytes=max_bytes, nofollow=nofollow)
        if text is not None:
            yield parts, text

    for name in subdirs:
        try:
            child_fd = os.open(name, dir_flags | nofollow, dir_fd=dir_fd)
        except OSError:
            continue
        try:
            yield from _walk_dir_fd(
                child_fd,
                (*prefix, name),
                skip_dirs=skip_dirs,
                max_bytes=max_bytes,
                include=include,
                dir_flags=dir_flags,
                nofollow=nofollow,
            )
        finally:
            os.close(child_fd)


def _walk_fallback(
    root_resolved: Path,
    *,
    skip_dirs: AbstractSet[str],
    max_bytes: int | None,
    include: Callable[[str], bool] | None,
    nofollow: int,
) -> Iterator[tuple[tuple[str, ...], str]]:
    for dirpath, dirnames, filenames in os.walk(root_resolved):
        dir_path = Path(dirpath)
        dirnames[:] = [d for d in dirnames if d not in skip_dirs and not (dir_path / d).is_symlink()]
        dir_parts = dir_path.relative_to(root_resolved).parts
        for filename in filenames:
            if filename in skip_dirs:
                continue
            parts = (*dir_parts, filename)
            if include is not None and not include("/".join(parts)):
                continue
            candidate = dir_path / filename
            try:
                if candidate.is_symlink():
                    continue
                fd = os.open(candidate, os.O_RDONLY | nofollow)
            except OSError:
                continue
            text = _read_fd_text(fd, max_bytes=max_bytes)
            if text is not None:
                yield parts, text


def walk_contained_texts(
    root: Path,
    *,
    skip_dirs: AbstractSet[str] = frozenset(),
    max_bytes: int | None = None,
    include: Callable[[str], bool] | None = None,
) -> Iterator[tuple[tuple[str, ...], str]]:
    """Yield `(relative_parts, text)` for contained regular UTF-8 files under `root`.

    Resolves `root` once and reuses directory file descriptors (`dir_fd`,
    `O_DIRECTORY`, `O_NOFOLLOW`) when supported, falling back to single-resolved
    `os.walk` otherwise. Skips symlinks, `skip_dirs` (in `root.parts`,
    subdirectories, and filenames), non-regular files, files exceeding
    `max_bytes`, and unreadable or non-UTF-8 files.
    """
    if skip_dirs and any(part in skip_dirs for part in root.parts):
        return
    root_resolved = root.resolve()
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if os.open in os.supports_dir_fd and os.scandir in os.supports_fd:
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        try:
            root_fd = os.open(root_resolved, dir_flags)
        except OSError:
            return
        try:
            yield from _walk_dir_fd(
                root_fd,
                (),
                skip_dirs=skip_dirs,
                max_bytes=max_bytes,
                include=include,
                dir_flags=dir_flags,
                nofollow=nofollow,
            )
        finally:
            os.close(root_fd)
        return
    yield from _walk_fallback(
        root_resolved,
        skip_dirs=skip_dirs,
        max_bytes=max_bytes,
        include=include,
        nofollow=nofollow,
    )
