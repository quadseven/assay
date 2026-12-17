"""Stdlib-only symlink-safe path containment helpers.

Shared by `tools/leakscan.py` and `suites/fleet_steering/fs_paths.py` so both
callers share one canonical implementation of relative-path extraction and
`dir_fd`/`O_NOFOLLOW` descriptor traversal.
"""

from __future__ import annotations

import os
from pathlib import Path


def relative_parts(root: Path, root_resolved: Path, candidate: Path) -> tuple[str, ...] | None:
    """Return path components of `candidate` strictly inside `root` or `root_resolved`.

    Returns `None` when `candidate` is outside both roots, equals either root
    (empty parts), or contains any `".."` traversal segment.
    """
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


def open_contained_fd(root_resolved: Path, parts: tuple[str, ...]) -> int:
    """Open `root_resolved.joinpath(*parts)` read-only without following symlinks.

    When `dir_fd` is supported, walks each intermediate directory with
    `O_DIRECTORY | O_NOFOLLOW` and opens the leaf with `O_RDONLY | O_NOFOLLOW`,
    updating `dir_fd` before closing the previous descriptor so `finally` never
    double-closes an already-closed descriptor if `os.close` raises.
    """
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if os.open in os.supports_dir_fd:
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        dir_fd = os.open(root_resolved, dir_flags)
        try:
            for part in parts[:-1]:
                next_fd = os.open(part, dir_flags | nofollow, dir_fd=dir_fd)
                old_fd = dir_fd
                dir_fd = next_fd
                os.close(old_fd)
            return os.open(parts[-1], os.O_RDONLY | nofollow, dir_fd=dir_fd)
        finally:
            os.close(dir_fd)
    return os.open(root_resolved.joinpath(*parts), os.O_RDONLY | nofollow)
