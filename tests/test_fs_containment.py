"""Unit tests for shared stdlib-only containment helpers in `tools/fs_containment.py`."""

from __future__ import annotations

import errno
import os
import subprocess
import sys
from pathlib import Path

import fs_containment
import fs_paths
import leakscan
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_relative_parts_accepts_root_and_resolved_root(tmp_path: Path) -> None:
    real_root = tmp_path / "real_root"
    real_root.mkdir()
    link_root = tmp_path / "link_root"
    link_root.symlink_to(real_root)

    root_resolved = link_root.resolve()
    assert fs_containment.relative_parts(link_root, root_resolved, link_root / "a" / "b.txt") == (
        "a",
        "b.txt",
    )
    assert fs_containment.relative_parts(link_root, root_resolved, root_resolved / "a" / "b.txt") == (
        "a",
        "b.txt",
    )


def test_relative_parts_rejects_root_itself_outside_and_dotdot(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    root_resolved = root.resolve()

    assert fs_containment.relative_parts(root, root_resolved, root) is None
    assert fs_containment.relative_parts(root, root_resolved, root_resolved) is None
    assert fs_containment.relative_parts(root, root_resolved, tmp_path / "outside.txt") is None
    assert fs_containment.relative_parts(root, root_resolved, root / "sub" / ".." / "file.txt") is None


def test_open_contained_fd_reads_nested_regular_file(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "note.txt"
    nested.parent.mkdir(parents=True)
    nested.write_text("hello containment\n", encoding="utf-8")

    fd = fs_containment.open_contained_fd(tmp_path.resolve(), ("a", "b", "note.txt"))
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        assert handle.read() == "hello containment\n"


def test_open_contained_fd_rejects_leaf_and_intermediate_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "nested.txt").write_text("secret\n", encoding="utf-8")

    root = tmp_path / "root"
    root.mkdir()
    (root / "leaf_link.txt").symlink_to(outside)
    (root / "dir_link").symlink_to(outside_dir)

    symlink_errnos = {errno.ELOOP, getattr(errno, "EMLINK", -1)}
    # Linux returns ENOTDIR for O_DIRECTORY | O_NOFOLLOW on a symlink; macOS/BSD return ELOOP/EMLINK.
    dir_symlink_errnos = symlink_errnos | {errno.ENOTDIR}
    root_resolved = root.resolve()

    with pytest.raises(OSError) as leaf_exc:
        fs_containment.open_contained_fd(root_resolved, ("leaf_link.txt",))
    assert leaf_exc.value.errno in symlink_errnos

    with pytest.raises(OSError) as dir_exc:
        fs_containment.open_contained_fd(root_resolved, ("dir_link", "nested.txt"))
    assert dir_exc.value.errno in dir_symlink_errnos


def test_open_contained_fd_fallback_without_dir_fd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample = tmp_path / "sub" / "plain.txt"
    sample.parent.mkdir()
    sample.write_text("fallback ok\n", encoding="utf-8")

    monkeypatch.setattr(os, "supports_dir_fd", set())
    fd = fs_containment.open_contained_fd(tmp_path.resolve(), ("sub", "plain.txt"))
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        assert handle.read() == "fallback ok\n"


def test_open_contained_fd_swaps_dir_fd_before_closing_previous_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If os.close(old_fd) raises mid-traversal, finally closes next_fd and never double-closes old_fd."""
    issued_fds = iter([101, 102, 103])
    closed_fds: list[int] = []

    def fake_open(*_args: object, **_kwargs: object) -> int:
        return next(issued_fds)

    def fake_close(fd: int) -> None:
        closed_fds.append(fd)
        if fd == 101:
            raise OSError(errno.EIO, "simulated close failure on prior dir_fd")

    monkeypatch.setattr(os, "open", fake_open)
    monkeypatch.setattr(os, "supports_dir_fd", {fake_open})
    monkeypatch.setattr(os, "close", fake_close)

    with pytest.raises(OSError, match="simulated close failure"):
        fs_containment.open_contained_fd(tmp_path.resolve(), ("sub", "leaf.txt"))

    assert closed_fds == [101, 102]


def test_open_contained_fd_closes_active_dir_fd_when_step_open_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    issued_fds = [201, 202]
    closed_fds: list[int] = []

    def fake_open(*_args: object, **_kwargs: object) -> int:
        if issued_fds:
            return issued_fds.pop(0)
        raise OSError(errno.ENOENT, "missing leaf")

    def fake_close(fd: int) -> None:
        closed_fds.append(fd)

    monkeypatch.setattr(os, "open", fake_open)
    monkeypatch.setattr(os, "supports_dir_fd", {fake_open})
    monkeypatch.setattr(os, "close", fake_close)

    with pytest.raises(OSError, match="missing leaf"):
        fs_containment.open_contained_fd(tmp_path.resolve(), ("sub", "missing.txt"))

    assert closed_fds == [201, 202]


def test_callers_do_not_redefine_containment_helpers() -> None:
    assert not hasattr(leakscan, "_relative_parts")
    assert not hasattr(leakscan, "_open_contained_fd")
    assert not hasattr(fs_paths, "_relative_parts")
    assert not hasattr(fs_paths, "_open_contained_fd")


def test_fs_paths_imports_tools_when_run_directly_without_pythonpath() -> None:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "suites" / "fleet_steering" / "fs_paths.py")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
