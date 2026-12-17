"""Unit and parity tests for tools/corpus_hash.py."""

from __future__ import annotations

import hashlib
from pathlib import Path

import ac_corpus
import corpus_hash
import fs_behave
import fs_corpus
import lg_corpus
import prr_corpus
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_hash_file_matches_sha256(tmp_path):
    """hash_file matches hashlib.sha256 for empty and non-empty files."""
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    assert corpus_hash.hash_file(empty) == hashlib.sha256(b"").hexdigest()

    payload = b'{"id": "case-1", "text": "hello\n"}\n'
    data = tmp_path / "cases.json"
    data.write_bytes(payload)
    assert corpus_hash.hash_file(data) == hashlib.sha256(payload).hexdigest()


def test_hash_directory_is_deterministic_and_supports_pattern(tmp_path):
    """hash_directory sorts by filename, ignores subdirectories, and respects pattern."""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    for name, body in (("b.json", b'{"n": 2}\n'), ("a.json", b'{"n": 1}\n')):
        (dir_a / name).write_bytes(body)
    for name, body in (("a.json", b'{"n": 1}\n'), ("b.json", b'{"n": 2}\n')):
        (dir_b / name).write_bytes(body)
    (dir_a / "ignored.txt").write_text("skip", encoding="utf-8")
    (dir_a / "subdir.json").mkdir()

    digest_a = corpus_hash.hash_directory(dir_a)
    digest_b = corpus_hash.hash_directory(dir_b)
    assert digest_a == digest_b

    (dir_a / "c.jsonl").write_text('{"k": 1}\n', encoding="utf-8")
    assert corpus_hash.hash_directory(dir_a) == digest_a
    assert corpus_hash.hash_directory(dir_a, "*.jsonl") != digest_a


def test_hash_directory_missing_dir_raises(tmp_path):
    """hash_directory raises FileNotFoundError for a non-existent directory."""
    with pytest.raises(FileNotFoundError):
        corpus_hash.hash_directory(tmp_path / "does-not-exist")


def test_hash_tree_exclusions_and_truncation(tmp_path):
    """hash_tree excludes configured dirs/files and supports hex truncation."""
    (tmp_path / "t1").mkdir()
    (tmp_path / "t1" / "task.json").write_text('{"name": "t1"}\n', encoding="utf-8")
    (tmp_path / "t1" / "src").mkdir()
    (tmp_path / "t1" / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

    full_clean = corpus_hash.hash_tree(
        tmp_path,
        exclude_dirs=ac_corpus.BYPRODUCT_DIRS,
        exclude_files=ac_corpus.BYPRODUCT_FILES,
    )
    short_clean = corpus_hash.hash_tree(
        tmp_path,
        exclude_dirs=ac_corpus.BYPRODUCT_DIRS,
        exclude_files=ac_corpus.BYPRODUCT_FILES,
        truncate=16,
    )
    assert len(full_clean) == 64
    assert len(short_clean) == 16
    assert full_clean.startswith(short_clean)

    # Adding excluded byproducts must not change the digest.
    (tmp_path / "t1" / "__pycache__").mkdir()
    (tmp_path / "t1" / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"\x00\x01")
    (tmp_path / "t1" / ".pytest_cache").mkdir()
    (tmp_path / "t1" / ".pytest_cache" / "README.md").write_text("cache", encoding="utf-8")
    (tmp_path / "t1" / ".DS_Store").write_bytes(b"finder")

    assert (
        corpus_hash.hash_tree(
            tmp_path,
            exclude_dirs=ac_corpus.BYPRODUCT_DIRS,
            exclude_files=ac_corpus.BYPRODUCT_FILES,
            truncate=16,
        )
        == short_clean
    )
    # Without exclusions, the byproducts change the digest.
    assert corpus_hash.hash_tree(tmp_path) != full_clean


def test_hash_tree_invalid_arguments(tmp_path):
    """hash_tree rejects out-of-range truncation lengths and missing roots."""
    with pytest.raises(ValueError):
        corpus_hash.hash_tree(tmp_path, truncate=0)
    with pytest.raises(ValueError):
        corpus_hash.hash_tree(tmp_path, truncate=65)
    with pytest.raises(FileNotFoundError):
        corpus_hash.hash_tree(tmp_path / "missing")


def test_read_sidecar_supports_bare_and_sha256sum_formats(tmp_path):
    """read_sidecar parses bare-hash and sha256sum sidecars while ignoring blank lines."""
    digest = hashlib.sha256(b"corpus").hexdigest()

    bare = tmp_path / "bare.sha256"
    bare.write_text(f"\n  {digest}  \n\n", encoding="utf-8")
    assert corpus_hash.read_sidecar(bare) == digest

    sha256sum = tmp_path / "sum.sha256"
    sha256sum.write_text(f"\n{digest}  cases.json\n", encoding="utf-8")
    assert corpus_hash.read_sidecar(sha256sum) == digest

    spaced = tmp_path / "spaced.sha256"
    spaced.write_text(f"{digest}  path with spaces.json\n", encoding="utf-8")
    assert corpus_hash.read_sidecar(spaced) == digest

    short = tmp_path / "short.sha256"
    short.write_text(f"{digest[:16]}\n", encoding="utf-8")
    assert corpus_hash.read_sidecar(short, hex_length=16) == digest[:16]


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("", "empty file"),
        ("   \n\t\n", "empty file"),
        ("a" * 64 + "\n" + "b" * 64 + "\n", "expected 1 digest line"),
        ("not-a-valid-hex-digest\n", "64-char lowercase hex digest"),
        ("A" * 64 + "\n", "64-char lowercase hex digest"),
        ("a" * 16 + "\n", "64-char lowercase hex digest"),
    ],
)
def test_read_sidecar_rejects_malformed_files(tmp_path, content, match):
    """read_sidecar raises CorpusDrift on empty, multi-line, or non-hex sidecars."""
    sidecar = tmp_path / "corpus.sha256"
    sidecar.write_text(content, encoding="utf-8")
    with pytest.raises(corpus_hash.CorpusDrift, match=match) as exc_info:
        corpus_hash.read_sidecar(sidecar)
    assert str(sidecar) in str(exc_info.value)


def test_read_sidecar_missing_and_unreadable_raise_corpus_drift(tmp_path):
    """read_sidecar raises CorpusDrift when the sidecar is missing or unreadable."""
    missing = tmp_path / "missing.sha256"
    with pytest.raises(corpus_hash.CorpusDrift, match="cannot read corpus sidecar") as exc_info:
        corpus_hash.read_sidecar(missing)
    assert str(missing) in str(exc_info.value)

    binary = tmp_path / "binary.sha256"
    binary.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(corpus_hash.CorpusDrift, match="cannot read corpus sidecar"):
        corpus_hash.read_sidecar(binary)


def test_verify_sidecar_passes_and_reports_mismatch_details(tmp_path):
    """verify_sidecar returns expected digest on match and names path/digests on drift."""
    expected = hashlib.sha256(b"expected").hexdigest()
    actual = hashlib.sha256(b"actual").hexdigest()
    sidecar = tmp_path / "corpus.sha256"
    sidecar.write_text(f"{expected}  cases.json\n", encoding="utf-8")

    assert corpus_hash.verify_sidecar(expected, sidecar) == expected

    with pytest.raises(corpus_hash.CorpusDrift) as exc_info:
        corpus_hash.verify_sidecar(actual, sidecar)
    msg = str(exc_info.value)
    assert str(sidecar) in msg
    assert expected in msg
    assert actual in msg

    target = tmp_path / "cases.json"
    with pytest.raises(corpus_hash.CorpusDrift) as exc_info:
        corpus_hash.verify_sidecar(actual, sidecar, target=target)
    msg = str(exc_info.value)
    assert str(target) in msg
    assert str(sidecar) in msg
    assert expected in msg
    assert actual in msg


def test_parity_with_committed_sidecars_and_suite_fingerprints():
    """corpus_hash matches all existing committed sidecars and suite fingerprints byte-for-byte."""
    lg_dir = ROOT / "suites" / "loom_gates" / "cases"
    lg_sidecar = ROOT / "suites" / "loom_gates" / "corpus.sha256"
    lg_digest = corpus_hash.hash_directory(lg_dir)
    assert lg_digest == lg_corpus.fingerprint(lg_dir)
    assert corpus_hash.verify_sidecar(lg_digest, lg_sidecar, target=lg_dir) == lg_digest

    fs_dir = ROOT / "suites" / "fleet_steering" / "cases"
    fs_sidecar = ROOT / "suites" / "fleet_steering" / "corpus.sha256"
    fs_digest = corpus_hash.hash_directory(fs_dir)
    assert fs_digest == fs_corpus.fingerprint(fs_dir)
    assert corpus_hash.verify_sidecar(fs_digest, fs_sidecar, target=fs_dir) == fs_digest

    behave_dir = ROOT / "suites" / "fleet_steering" / "behave" / "cases"
    assert corpus_hash.hash_directory(behave_dir) == fs_behave.fingerprint(behave_dir)

    prr_file = ROOT / "suites" / "pr_review" / "cases.json"
    prr_sidecar = ROOT / "suites" / "pr_review" / "corpus.sha256"
    prr_digest = corpus_hash.hash_file(prr_file)
    assert prr_digest == prr_corpus.fingerprint(prr_file)
    assert corpus_hash.verify_sidecar(prr_digest, prr_sidecar, target=prr_file) == prr_digest

    ac_tasks = ROOT / "suites" / "agentic_coding" / "tasks"
    ac_digest = corpus_hash.hash_tree(
        ac_tasks,
        exclude_dirs=ac_corpus.BYPRODUCT_DIRS,
        exclude_files=ac_corpus.BYPRODUCT_FILES,
        truncate=16,
    )
    assert ac_digest == ac_corpus.corpus_fingerprint()
    assert len(ac_digest) == 16
