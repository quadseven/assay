"""Unit and parity tests for tools/corpus_hash.py."""

from __future__ import annotations

import hashlib
import subprocess
import sys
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


def test_suite_corpus_modules_delegate_to_corpus_hash(tmp_path, monkeypatch):
    """lg_corpus, fs_corpus, and prr_corpus delegate hashing and sidecar checks to corpus_hash."""
    calls: list[str] = []
    orig_hash_dir = corpus_hash.hash_directory
    orig_hash_file = corpus_hash.hash_file
    orig_read = corpus_hash.read_sidecar
    orig_verify = corpus_hash.verify_sidecar

    def spy_hash_dir(directory: Path, pattern: str = "*.json") -> str:
        calls.append("hash_directory")
        return orig_hash_dir(directory, pattern)

    def spy_hash_file(path: Path) -> str:
        calls.append("hash_file")
        return orig_hash_file(path)

    def spy_read(sidecar: Path, *, hex_length: int = corpus_hash.SHA256_HEX_LEN) -> str:
        calls.append("read_sidecar")
        return orig_read(sidecar, hex_length=hex_length)

    def spy_verify(
        actual: str,
        sidecar: Path,
        *,
        target: Path | str | None = None,
        hex_length: int = corpus_hash.SHA256_HEX_LEN,
    ) -> str:
        calls.append("verify_sidecar")
        return orig_verify(actual, sidecar, target=target, hex_length=hex_length)

    monkeypatch.setattr(corpus_hash, "hash_directory", spy_hash_dir)
    monkeypatch.setattr(corpus_hash, "hash_file", spy_hash_file)
    monkeypatch.setattr(corpus_hash, "read_sidecar", spy_read)
    monkeypatch.setattr(corpus_hash, "verify_sidecar", spy_verify)

    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    (cases_dir / "a.json").write_text('{"id": "a"}\n', encoding="utf-8")
    dir_sidecar = tmp_path / "dir.sha256"
    dir_digest = orig_hash_dir(cases_dir)
    dir_sidecar.write_text(f"{dir_digest}\n", encoding="utf-8")

    for mod in (lg_corpus, fs_corpus):
        assert mod.CorpusDrift is corpus_hash.CorpusDrift
        calls.clear()
        assert mod.fingerprint(cases_dir) == dir_digest
        assert mod.recorded_fingerprint(dir_sidecar) == dir_digest
        assert mod.verify(cases_dir, dir_sidecar) == dir_digest
        assert calls == ["hash_directory", "read_sidecar", "hash_directory", "verify_sidecar", "read_sidecar"]

    cases_file = tmp_path / "cases.json"
    cases_file.write_text('{"version": 1, "cases": []}\n', encoding="utf-8")
    file_digest = orig_hash_file(cases_file)
    file_sidecar = tmp_path / "file.sha256"
    file_sidecar.write_text(f"{file_digest}  cases.json\n", encoding="utf-8")
    monkeypatch.setattr(prr_corpus, "CASES", cases_file)
    monkeypatch.setattr(prr_corpus, "SIDECAR", file_sidecar)

    assert prr_corpus.CorpusDrift is corpus_hash.CorpusDrift
    calls.clear()
    assert prr_corpus.fingerprint(cases_file) == file_digest
    assert prr_corpus.recorded_fingerprint() == file_digest
    assert prr_corpus.verify() is None
    assert calls == ["hash_file", "read_sidecar", "hash_file", "verify_sidecar", "read_sidecar"]


@pytest.mark.parametrize("mod", [lg_corpus, fs_corpus], ids=["loom_gates", "fleet_steering"])
def test_directory_corpus_modules_handle_drift_and_missing_sidecars(tmp_path, mod):
    """lg_corpus and fs_corpus preserve missing-sidecar fallback and raise CorpusDrift on verify."""
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    case_file = cases_dir / "case-1.json"
    case_file.write_text('{"id": "case-1"}\n', encoding="utf-8")
    sidecar = tmp_path / "corpus.sha256"
    missing = tmp_path / "missing.sha256"

    assert mod.recorded_fingerprint(missing) == ""

    with pytest.raises(corpus_hash.CorpusDrift, match="cannot read corpus sidecar"):
        mod.verify(cases_dir, missing)

    digest = mod.fingerprint(cases_dir)
    sidecar.write_text(f"{digest}\n", encoding="utf-8")
    assert mod.verify(cases_dir, sidecar) == digest

    case_file.write_text('{"id": "case-1", "edited": true}\n', encoding="utf-8")
    with pytest.raises(mod.CorpusDrift) as exc_info:
        mod.verify(cases_dir, sidecar)
    assert str(cases_dir) in str(exc_info.value)
    assert str(sidecar) in str(exc_info.value)

    sidecar.write_text("not-hex\n", encoding="utf-8")
    with pytest.raises(mod.CorpusDrift, match="malformed corpus sidecar"):
        mod.recorded_fingerprint(sidecar)


def test_prr_corpus_verify_and_check_handle_drift_and_missing_sidecar(tmp_path, monkeypatch, capsys):
    """prr_corpus.verify and CLI `check` handle matching, drifted, missing, and non-public files."""
    cases_file = tmp_path / "cases.json"
    cases_file.write_text('{"version": 1, "cases": []}\n', encoding="utf-8")
    sidecar = tmp_path / "corpus.sha256"
    digest = prr_corpus.fingerprint(cases_file)
    sidecar.write_text(f"{digest}  cases.json\n", encoding="utf-8")

    monkeypatch.setattr(prr_corpus, "CASES", cases_file)
    monkeypatch.setattr(prr_corpus, "SIDECAR", sidecar)

    prr_corpus.verify()
    assert prr_corpus.main(["check"]) == 0
    assert "corpus matches its sidecar" in capsys.readouterr().out

    # Non-public path bypasses public sidecar verification.
    other = tmp_path / "cases.private.json"
    other.write_text('{"version": 1, "cases": []}\n', encoding="utf-8")
    prr_corpus.verify(other)

    # Drifted corpus raises CorpusDrift and `check` returns 1.
    cases_file.write_text('{"version": 1, "cases": [{"id": "x"}]}\n', encoding="utf-8")
    with pytest.raises(prr_corpus.CorpusDrift) as exc_info:
        prr_corpus.verify()
    assert str(cases_file) in str(exc_info.value)
    assert str(sidecar) in str(exc_info.value)
    assert prr_corpus.main(["check"]) == 1
    assert "corpus drifted from corpus.sha256" in capsys.readouterr().out

    # Missing sidecar raises CorpusDrift and `check` returns 1 cleanly.
    sidecar.unlink()
    with pytest.raises(prr_corpus.CorpusDrift, match="cannot read corpus sidecar"):
        prr_corpus.verify()
    assert prr_corpus.main(["check"]) == 1


@pytest.mark.parametrize(
    ("suite_dir", "module_name"),
    [
        ("loom_gates", "lg_corpus"),
        ("fleet_steering", "fs_corpus"),
        ("pr_review", "prr_corpus"),
    ],
)
def test_suite_corpus_modules_import_standalone_without_site_packages(suite_dir, module_name):
    """Each refactored corpus module imports tools/corpus_hash.py under `python -E -S`."""
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'suites' / suite_dir)!r}); "
        f"import {module_name} as m; "
        "assert m.fingerprint() == m.recorded_fingerprint(); "
        "m.verify()"
    )
    proc = subprocess.run([sys.executable, "-E", "-S", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
