"""Task corpus fingerprinting, loading, tree copying, snapshotting, and harvesting."""

from __future__ import annotations

import json
import shutil
import stat
import sys
from pathlib import Path

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import corpus_hash  # noqa: E402

CorpusDrift = corpus_hash.CorpusDrift

HERE = Path(__file__).resolve().parent
TASKS = HERE / "tasks"
SIDECAR = HERE / "corpus.sha256"
FINGERPRINT_LEN = 16
HOME = Path.home()

# What running the agent's own tests leaves behind, in every task, on every
# attempt: not output, not graded, not carried into the grading box (a .pyc
# there could even be loaded in place of the source it claims to compile).
BYPRODUCT_DIRS = frozenset({"__pycache__", ".pytest_cache"})
BYPRODUCT_FILES = frozenset({".DS_Store"})


def corpus_fingerprint(tasks_dir: Path | None = None) -> str:
    """SHA-256 over every task file, so a run can prove the corpus it graded
    against is the corpus in the repo.

    This is not paranoia. During the first real run an agent modified a task's
    `before/` tree -- the source of truth, not its temp copy -- and both models
    then scored QUALIFY on a task that no longer contained the bug. Nothing
    surfaced it; the numbers just quietly stopped meaning anything. Recording
    the fingerprint beside the results makes that detectable afterwards, and
    re-checking it around every attempt makes it fatal at the time.
    """
    root = TASKS if tasks_dir is None else tasks_dir
    return corpus_hash.hash_tree(
        root,
        exclude_dirs=BYPRODUCT_DIRS,
        exclude_files=BYPRODUCT_FILES,
        truncate=FINGERPRINT_LEN,
    )


def recorded_fingerprint(sidecar: Path | None = None) -> str:
    """Return the 16-hex digest recorded in `sidecar`, or "" when absent."""
    sc = SIDECAR if sidecar is None else sidecar
    if not sc.exists():
        return ""
    return corpus_hash.read_sidecar(sc, hex_length=FINGERPRINT_LEN)


def verify(tasks_dir: Path | None = None, sidecar: Path | None = None) -> str:
    """Verify `tasks_dir` against `sidecar`, raising `CorpusDrift` on drift."""
    root = TASKS if tasks_dir is None else tasks_dir
    sc = SIDECAR if sidecar is None else sidecar
    return corpus_hash.verify_sidecar(
        corpus_fingerprint(root),
        sc,
        target=root,
        hex_length=FINGERPRINT_LEN,
    )


def _copy_tree(src: Path, dst: Path) -> None:
    """Recursively copy a task's `before/` tree into `dst`, skipping
    byproduct directories and macOS Finder metadata."""
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        if item.is_dir():
            if item.name in BYPRODUCT_DIRS:
                continue
            _copy_tree(item, dst / item.name)
        elif item.is_file() and item.name not in BYPRODUCT_FILES:
            shutil.copy2(item, dst / item.name)


def load_tasks(only: list[str] | None) -> list[dict]:
    out = []
    for spec in sorted(TASKS.glob("*/task.json")):
        task = json.loads(spec.read_text())
        task["dir"] = spec.parent
        if only and task["name"] not in only:
            continue
        out.append(task)
    return out


def _entries(root: Path, rel: str = "") -> list[tuple[str, Path, int]]:
    """(path relative to `root`, the entry, its lstat mode) for everything
    under `root`, in name order, symlinks never followed and by-product
    directories left out. The agent owned this tree, names included, so
    nothing here is trusted enough to follow."""
    out = []
    for p in sorted(root.iterdir()):
        name = f"{rel}/{p.name}" if rel else p.name
        mode = p.lstat().st_mode
        if stat.S_ISDIR(mode) and p.name in BYPRODUCT_DIRS:
            continue
        out.append((name, p, mode))
        if stat.S_ISDIR(mode):
            out.extend(_entries(p, name))
    return out


def snapshot(root: Path) -> dict[str, str]:
    """Every regular file's text, keyed by path relative to the tree root,
    subdirectories included. Used on both sides of the run so
    `changed_files` compares content, not timestamps; a file the agent put
    in a directory of its own is a change the task did not allow (Codex,
    round 8: the first version read the top level only, so `pkg/x.py` was
    invisible to the scope check). Symlinks are not followed: a link the
    agent left pointing at a host file is `harvest`'s finding."""
    return {name: p.read_text(errors="replace") for name, p, mode in _entries(root) if stat.S_ISREG(mode)}


def harvest(work: Path, dest: Path) -> list[str]:
    """Copy the agent's tree into `dest`, a directory the agent never had:
    regular files and directories only, byte for byte, each file created
    exclusively. Returns the paths of the entries that were neither.

    The agent owned `work` and everything in it is its output, names
    included. The first grader copied the hidden test INTO that tree with
    shutil.copy2, which follows a destination symlink: an agent that left
    `hidden_test.py -> ~/.ssh/authorized_keys` would have had the grader
    overwrite that file with the runner's privileges (Codex adversarial
    review, PR #6). Nothing is graded in place any more, and a link or a
    device anywhere in the tree is a finding that voids the attempt.
    """
    dest.mkdir()
    rejected = []
    for name, p, mode in _entries(work):
        if stat.S_ISREG(mode):
            with open(p, "rb") as src, open(dest / name, "xb") as out:
                shutil.copyfileobj(src, out)
        elif stat.S_ISDIR(mode):
            (dest / name).mkdir()
        else:
            rejected.append(f"{name}: {'symlink' if stat.S_ISLNK(mode) else 'not a regular file'}")
    return rejected
