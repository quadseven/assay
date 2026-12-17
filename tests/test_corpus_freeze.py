"""Unit and integration tests for tools/corpus_freeze.py and tools/corpus_manifest.json."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import corpus_freeze
import corpus_hash
import pytest

ROOT = Path(__file__).resolve().parents[1]

COMMITTED_FROZEN_CORPORA = (
    "loom_gates",
    "fleet_steering",
    "fleet_steering_behave",
    "pr_review",
    "lane_review",
    "agentic_coding",
    "nutrition",
)

PENDING_CORPORA = (
    "loom_lanes",
    "persona_chat",
    "spark_serving",
    "review_quality",
)


def _write_manifest(repo_root: Path, corpora: list[dict[str, object]]) -> Path:
    manifest = repo_root / "corpus_manifest.json"
    manifest.write_text(json.dumps({"version": 1, "corpora": corpora}, indent=2), encoding="utf-8")
    return manifest


def _make_sample_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Create a mini repo containing all five digest modes with valid sidecars."""
    # 1. dir mode
    dir_cases = tmp_path / "suites" / "alpha" / "cases"
    dir_cases.mkdir(parents=True)
    (dir_cases / "a.json").write_text('{"id": "a"}\n', encoding="utf-8")
    (dir_cases / "b.json").write_text('{"id": "b"}\n', encoding="utf-8")
    dir_digest = corpus_hash.hash_directory(dir_cases, "*.json")
    (tmp_path / "suites" / "alpha" / "corpus.sha256").write_text(f"{dir_digest}\n", encoding="utf-8")

    # 2. file mode (single data file: CSV)
    beta_dir = tmp_path / "suites" / "beta"
    beta_dir.mkdir(parents=True)
    csv_file = beta_dir / "prompts.csv"
    csv_file.write_text("id,prompt,kcal\n1,apple,95.125\n", encoding="utf-8")
    file_digest = corpus_hash.hash_file(csv_file)
    (beta_dir / "corpus.sha256").write_text(f"{file_digest}  prompts.csv\n", encoding="utf-8")

    # 3. tree mode (truncated with exclusions)
    gamma_tasks = tmp_path / "suites" / "gamma" / "tasks"
    (gamma_tasks / "t1").mkdir(parents=True)
    (gamma_tasks / "t1" / "task.json").write_text('{"name": "t1"}\n', encoding="utf-8")
    tree_digest = corpus_hash.hash_tree(
        gamma_tasks,
        exclude_dirs=("__pycache__",),
        exclude_files=(".DS_Store",),
        truncate=16,
    )
    (tmp_path / "suites" / "gamma" / "corpus.sha256").write_text(f"{tree_digest}\n", encoding="utf-8")

    # 4. files mode (multi-file data corpus)
    delta_dir = tmp_path / "suites" / "delta"
    delta_dir.mkdir(parents=True)
    (delta_dir / "a.csv").write_text("k,v\nx,1\n", encoding="utf-8")
    (delta_dir / "b.jsonl").write_text('{"k": "y"}\n', encoding="utf-8")
    files_digest = corpus_freeze.hash_files(
        ["suites/delta/a.csv", "suites/delta/b.jsonl"], repo_root=tmp_path
    )
    (delta_dir / "corpus.sha256").write_text(f"{files_digest}\n", encoding="utf-8")

    # 5. python mode (Python-defined corpus)
    eps_dir = tmp_path / "suites" / "epsilon"
    eps_dir.mkdir(parents=True)
    (eps_dir / "prompts.py").write_text('PROMPTS = ("hello", "world")\n', encoding="utf-8")
    py_digest = corpus_freeze.hash_files(["suites/epsilon/prompts.py"], repo_root=tmp_path)
    (eps_dir / "corpus.sha256").write_text(f"{py_digest}\n", encoding="utf-8")

    manifest = _write_manifest(
        tmp_path,
        [
            {
                "name": "alpha",
                "suite": "alpha",
                "mode": "dir",
                "inputs": ["suites/alpha/cases"],
                "pattern": "*.json",
                "sidecar": "suites/alpha/corpus.sha256",
                "status": "frozen",
            },
            {
                "name": "beta",
                "suite": "beta",
                "mode": "file",
                "inputs": ["suites/beta/prompts.csv"],
                "sidecar": "suites/beta/corpus.sha256",
                "status": "frozen",
            },
            {
                "name": "gamma",
                "suite": "gamma",
                "mode": "tree",
                "inputs": ["suites/gamma/tasks"],
                "sidecar": "suites/gamma/corpus.sha256",
                "hex_length": 16,
                "exclude_dirs": ["__pycache__"],
                "exclude_files": [".DS_Store"],
                "status": "frozen",
            },
            {
                "name": "delta",
                "suite": "delta",
                "mode": "files",
                "inputs": ["suites/delta/b.jsonl", "suites/delta/a.csv"],
                "sidecar": "suites/delta/corpus.sha256",
                "status": "frozen",
            },
            {
                "name": "epsilon",
                "suite": "epsilon",
                "mode": "python",
                "inputs": ["suites/epsilon/prompts.py"],
                "sidecar": "suites/epsilon/corpus.sha256",
                "status": "frozen",
            },
        ],
    )
    return tmp_path, manifest


# ---------------------------------------------------------------- digest modes & sensitivity


@pytest.mark.parametrize(
    ("corpus_name", "mutated_rel"),
    [
        ("alpha", "suites/alpha/cases/a.json"),
        ("beta", "suites/beta/prompts.csv"),
        ("gamma", "suites/gamma/tasks/t1/task.json"),
        ("delta", "suites/delta/a.csv"),
        ("epsilon", "suites/epsilon/prompts.py"),
    ],
)
def test_digest_modes_verify_and_detect_single_byte_edits(tmp_path: Path, corpus_name: str, mutated_rel: str):
    repo_root, manifest = _make_sample_repo(tmp_path)

    result = corpus_freeze.verify_corpus(corpus_name, manifest_path=manifest, repo_root=repo_root)
    assert result.frozen is True
    assert result.status == "verified"
    assert result.actual_digest == result.expected_digest
    assert result.to_dict()["frozen"] is True

    # Single-byte edit must fail closed with remediation guidance.
    target = repo_root / mutated_rel
    raw = target.read_bytes()
    target.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0x01]))

    with pytest.raises(corpus_freeze.CorpusFreezeError) as exc_info:
        corpus_freeze.verify_corpus(corpus_name, manifest_path=manifest, repo_root=repo_root)
    msg = str(exc_info.value)
    assert corpus_name in msg
    assert "--allow-unfrozen" in msg
    assert "Restore the corpus" in msg
    assert "regenerate the sidecar" in msg


def test_files_mode_is_order_independent_and_tree_excludes_byproducts(tmp_path: Path):
    repo_root, manifest = _make_sample_repo(tmp_path)
    entries = corpus_freeze.load_manifest(manifest, repo_root=repo_root)

    # delta listed inputs in reverse order; hash_files must be order-independent.
    d1 = corpus_freeze.compute_digest(entries["delta"], repo_root=repo_root)
    d2 = corpus_freeze.hash_files(["suites/delta/a.csv", "suites/delta/b.jsonl"], repo_root=repo_root)
    assert d1 == d2

    # Adding excluded byproducts to gamma tree must not change digest.
    pycache = repo_root / "suites" / "gamma" / "tasks" / "t1" / "__pycache__"
    pycache.mkdir()
    (pycache / "mod.pyc").write_bytes(b"\x00\x01")
    (repo_root / "suites" / "gamma" / "tasks" / ".DS_Store").write_bytes(b"meta")
    assert corpus_freeze.verify_corpus("gamma", manifest_path=manifest, repo_root=repo_root).frozen is True


# ---------------------------------------------------------------- fail-closed sidecar checks


@pytest.mark.parametrize(
    ("setup_kind", "expected_snippet"),
    [
        ("missing", "cannot read corpus sidecar"),
        ("empty", "empty file"),
        ("whitespace", "empty file"),
        ("invalid_utf8", "cannot read corpus sidecar"),
        ("malformed_hex", "64-char lowercase hex digest"),
        ("uppercase_hex", "64-char lowercase hex digest"),
        ("multiline", "expected 1 digest line"),
        ("mismatch", "does not match"),
    ],
)
def test_fail_closed_on_missing_empty_unreadable_malformed_or_mismatched_sidecar(
    tmp_path: Path, setup_kind: str, expected_snippet: str
):
    repo_root, manifest = _make_sample_repo(tmp_path)
    sidecar = repo_root / "suites" / "beta" / "corpus.sha256"

    if setup_kind == "missing":
        sidecar.unlink()
    elif setup_kind == "empty":
        sidecar.write_text("", encoding="utf-8")
    elif setup_kind == "whitespace":
        sidecar.write_text("   \n\t\n", encoding="utf-8")
    elif setup_kind == "invalid_utf8":
        sidecar.write_bytes(b"\xff\xfe\xfd")
    elif setup_kind == "malformed_hex":
        sidecar.write_text("not-a-hex-digest\n", encoding="utf-8")
    elif setup_kind == "uppercase_hex":
        sidecar.write_text("A" * 64 + "\n", encoding="utf-8")
    elif setup_kind == "multiline":
        sidecar.write_text("a" * 64 + "\n" + "b" * 64 + "\n", encoding="utf-8")
    elif setup_kind == "mismatch":
        sidecar.write_text("0" * 64 + "\n", encoding="utf-8")

    with pytest.raises(corpus_freeze.CorpusFreezeError) as exc_info:
        corpus_freeze.verify_corpus("beta", manifest_path=manifest, repo_root=repo_root)
    msg = str(exc_info.value)
    assert expected_snippet in msg
    assert "--allow-unfrozen" in msg


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses chmod 000")
def test_fail_closed_on_unreadable_permission_sidecar(tmp_path: Path):
    repo_root, manifest = _make_sample_repo(tmp_path)
    sidecar = repo_root / "suites" / "beta" / "corpus.sha256"
    sidecar.chmod(0)
    try:
        with pytest.raises(corpus_freeze.CorpusFreezeError, match="cannot read corpus sidecar"):
            corpus_freeze.verify_corpus("beta", manifest_path=manifest, repo_root=repo_root)
    finally:
        sidecar.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_allow_unfrozen_returns_frozen_false_instead_of_raising(tmp_path: Path):
    repo_root, manifest = _make_sample_repo(tmp_path)
    sidecar = repo_root / "suites" / "beta" / "corpus.sha256"

    # Matching sidecar with allow_unfrozen=True still marks frozen=False.
    res_match = corpus_freeze.verify_corpus(
        "beta", manifest_path=manifest, repo_root=repo_root, allow_unfrozen=True
    )
    assert res_match.frozen is False
    assert res_match.status == "unfrozen"
    assert res_match.expected_digest == res_match.actual_digest

    # Mismatched sidecar does not raise when allow_unfrozen=True.
    sidecar.write_text("0" * 64 + "\n", encoding="utf-8")
    res_drift = corpus_freeze.verify_corpus(
        "beta", manifest_path=manifest, repo_root=repo_root, allow_unfrozen=True
    )
    assert res_drift.frozen is False
    assert res_drift.status == "unfrozen"
    assert res_drift.expected_digest == "0" * 64
    assert "mismatch" in (res_drift.reason or "")

    # Missing sidecar does not raise when allow_unfrozen=True.
    sidecar.unlink()
    res_missing = corpus_freeze.verify_corpus(
        "beta", manifest_path=manifest, repo_root=repo_root, allow_unfrozen=True
    )
    assert res_missing.frozen is False
    assert res_missing.expected_digest is None
    assert "cannot read corpus sidecar" in (res_missing.reason or "")


# ---------------------------------------------------------------- path & manifest validation


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "/etc/passwd",
        "~/secret.json",
        "C:/data/cases.json",
        "suites\\alpha\\cases.json",
        "../outside.json",
        "suites/alpha/../../outside.json",
        "suites/./alpha/cases.json",
        "suites//alpha/cases.json",
        "suites/alpha/cases/",
        "suites/alpha/cases\x00.json",
    ],
)
def test_validate_repo_relative_path_rejects_unsafe_paths(tmp_path: Path, bad_path: str):
    with pytest.raises(corpus_freeze.ManifestError):
        corpus_freeze.resolve_repo_path(tmp_path, bad_path)


def test_resolve_repo_path_rejects_symlink_escaping_repo_root(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    link = repo / "escape.txt"
    link.symlink_to(outside)

    with pytest.raises(corpus_freeze.ManifestError, match="escapes repository root"):
        corpus_freeze.resolve_repo_path(repo, "escape.txt")


def test_manifest_rejects_unsafe_paths_and_invalid_schema(tmp_path: Path):
    bad_input_manifest = _write_manifest(
        tmp_path,
        [
            {
                "name": "bad",
                "suite": "bad",
                "mode": "file",
                "inputs": ["../outside.json"],
                "sidecar": "suites/bad/corpus.sha256",
            }
        ],
    )
    with pytest.raises(corpus_freeze.ManifestError):
        corpus_freeze.load_manifest(bad_input_manifest, repo_root=tmp_path)

    bad_sidecar_manifest = _write_manifest(
        tmp_path,
        [
            {
                "name": "bad",
                "suite": "bad",
                "mode": "file",
                "inputs": ["suites/bad/cases.json"],
                "sidecar": "/tmp/corpus.sha256",
            }
        ],
    )
    with pytest.raises(corpus_freeze.ManifestError):
        corpus_freeze.load_manifest(bad_sidecar_manifest, repo_root=tmp_path)

    bad_python_manifest = _write_manifest(
        tmp_path,
        [
            {
                "name": "bad_py",
                "suite": "bad_py",
                "mode": "python",
                "inputs": ["suites/bad_py/not_python.json"],
                "sidecar": "suites/bad_py/corpus.sha256",
            }
        ],
    )
    with pytest.raises(corpus_freeze.ManifestError, match=r"\.py files"):
        corpus_freeze.load_manifest(bad_python_manifest, repo_root=tmp_path)

    bad_version = tmp_path / "bad_version.json"
    bad_version.write_text('{"version": 99, "corpora": []}', encoding="utf-8")
    with pytest.raises(corpus_freeze.ManifestError, match="unsupported version"):
        corpus_freeze.load_manifest(bad_version, repo_root=tmp_path)


# ---------------------------------------------------------------- CLI behavior


def test_cli_exit_codes_json_and_print_digest(tmp_path: Path, capsys):
    repo_root, manifest = _make_sample_repo(tmp_path)

    rc = corpus_freeze.main(["--manifest", str(manifest), "--repo-root", str(repo_root), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 5
    assert all(item["frozen"] is True for item in payload)

    # --print-digest outputs the exact digest.
    rc = corpus_freeze.main(
        ["--manifest", str(manifest), "--repo-root", str(repo_root), "--print-digest", "beta"]
    )
    assert rc == 0
    printed = capsys.readouterr().out.strip()
    assert printed == corpus_hash.hash_file(repo_root / "suites" / "beta" / "prompts.csv")

    # Drift returns exit code 1 with error on stderr.
    (repo_root / "suites" / "beta" / "corpus.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    rc = corpus_freeze.main(["--manifest", str(manifest), "--repo-root", str(repo_root), "beta"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "--allow-unfrozen" in captured.err

    # --allow-unfrozen returns exit code 0 and marks frozen=False in JSON.
    rc = corpus_freeze.main(
        [
            "--manifest",
            str(manifest),
            "--repo-root",
            str(repo_root),
            "--allow-unfrozen",
            "--json",
            "beta",
        ]
    )
    assert rc == 0
    unfrozen_payload = json.loads(capsys.readouterr().out)
    assert unfrozen_payload[0]["frozen"] is False
    assert unfrozen_payload[0]["status"] == "unfrozen"

    # Unknown corpus returns exit code 2.
    rc = corpus_freeze.main(["--manifest", str(manifest), "--repo-root", str(repo_root), "nonexistent"])
    assert rc == 2
    assert "unknown corpus" in capsys.readouterr().err


# ---------------------------------------------------------------- integration with repo


def test_committed_manifest_verifies_all_committed_sidecars():
    entries = corpus_freeze.load_manifest()
    frozen_names = tuple(name for name, entry in entries.items() if entry.status == "frozen")
    assert frozen_names == COMMITTED_FROZEN_CORPORA

    results = corpus_freeze.verify_all()
    assert [r.name for r in results] == list(COMMITTED_FROZEN_CORPORA)
    assert all(r.frozen is True and r.status == "verified" for r in results)


def test_committed_manifest_covers_all_suite_directories_without_failing_pending():
    entries = corpus_freeze.load_manifest()
    suite_dirs = {p.name for p in (ROOT / "suites").iterdir() if p.is_dir()}
    registered_suites = {entry.suite for entry in entries.values()}
    assert registered_suites == suite_dirs

    pending_names = tuple(name for name, entry in entries.items() if entry.status == "pending")
    assert pending_names == PENDING_CORPORA

    # Pending entries must still have valid existing inputs that produce deterministic digests.
    for name in PENDING_CORPORA:
        entry = entries[name]
        digest = corpus_freeze.compute_digest(entry)
        assert corpus_hash.is_sha256_hex(digest, length=entry.hex_length)


@pytest.mark.parametrize("cwd", [ROOT, ROOT / "suites" / "fleet_steering"])
def test_cli_runs_standalone_without_site_packages_from_repo_and_suite_dir(cwd: Path):
    proc = subprocess.run(
        [sys.executable, "-E", "-S", str(ROOT / "tools" / "corpus_freeze.py"), "--json"],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert [item["name"] for item in payload] == list(COMMITTED_FROZEN_CORPORA)
    assert all(item["frozen"] is True for item in payload)
