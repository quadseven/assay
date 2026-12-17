"""Guard: verify every committed corpus.sha256 sidecar, runner wiring, and net_guard parity.

Modeled on `tests/test_suites_inventory.py`, this module enforces repository-wide
parity for frozen eval corpora and shared replay guards:
- Every `corpus.sha256` under `suites/` is registered in `CORPUS_SPECS` and
  matches its committed corpus on disk via `tools/corpus_hash.py`.
- `suites/README.md` lists every suite directory carrying a `corpus.sha256` sidecar.
- Modifying any file in any of the six pinned corpora fails verification with a
  clear mismatch message naming the sidecar path and expected vs. actual digest.
- `fs_behave.py`, `lr_runner.py`, and `agentic_coding/runner.py` enforce sidecar
  verification by default and honor `--allow-unfrozen` for local experiments.
- `block_network()` is defined only in `suites/loom_gates/adapters/net_guard.py`,
  blocks all six socket methods with `OSError`, and is packed by `lg_replay.py`
  as `harness/adapters/net_guard.py` without copying `tools/`.

Only Python stdlib, `pytest`, and repo-local modules are used.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import re
import shutil
import socket
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

import ac_corpus
import corpus_freeze
import corpus_hash
import fs_behave
import fs_corpus
import lg_corpus
import lg_replay
import lr_runner
import prr_corpus
import pytest
import runner as ac_runner
from _doc_guard import ROOT

ADAPTERS_DIR = ROOT / "suites" / "loom_gates" / "adapters"
_README_SIDECAR_RE = re.compile(r"`(suites/[A-Za-z0-9_/]+/)`")


@dataclass(frozen=True)
class CorpusSpec:
    """Specification for one committed `corpus.sha256`-pinned corpus."""

    name: str
    kind: str  # "file" | "files" | "dir" | "tree"
    target_rel: str
    sidecar_rel: str
    readme_entry: str
    target_rels: tuple[str, ...] = ()
    pattern: str = "*.json"
    hex_length: int = corpus_hash.SHA256_HEX_LEN
    exclude_dirs: tuple[str, ...] = ()
    exclude_files: tuple[str, ...] = ()


CORPUS_SPECS: tuple[CorpusSpec, ...] = (
    CorpusSpec(
        name="loom_gates",
        kind="dir",
        target_rel="suites/loom_gates/cases",
        sidecar_rel="suites/loom_gates/corpus.sha256",
        readme_entry="suites/loom_gates/",
        pattern="*.json",
    ),
    CorpusSpec(
        name="fleet_steering",
        kind="dir",
        target_rel="suites/fleet_steering/cases",
        sidecar_rel="suites/fleet_steering/corpus.sha256",
        readme_entry="suites/fleet_steering/",
        pattern="*.json",
    ),
    CorpusSpec(
        name="fleet_steering_behave",
        kind="dir",
        target_rel="suites/fleet_steering/behave/cases",
        sidecar_rel="suites/fleet_steering/behave/corpus.sha256",
        readme_entry="suites/fleet_steering/behave/",
        pattern="*.json",
    ),
    CorpusSpec(
        name="pr_review",
        kind="file",
        target_rel="suites/pr_review/cases.json",
        sidecar_rel="suites/pr_review/corpus.sha256",
        readme_entry="suites/pr_review/",
    ),
    CorpusSpec(
        name="lane_review",
        kind="dir",
        target_rel="suites/lane_review/fixtures",
        sidecar_rel="suites/lane_review/corpus.sha256",
        readme_entry="suites/lane_review/",
        pattern="*.jsonl",
    ),
    CorpusSpec(
        name="agentic_coding",
        kind="tree",
        target_rel="suites/agentic_coding/tasks",
        sidecar_rel="suites/agentic_coding/corpus.sha256",
        readme_entry="suites/agentic_coding/",
        hex_length=ac_corpus.FINGERPRINT_LEN,
        exclude_dirs=tuple(sorted(ac_corpus.BYPRODUCT_DIRS)),
        exclude_files=tuple(sorted(ac_corpus.BYPRODUCT_FILES)),
    ),
    CorpusSpec(
        name="nutrition",
        kind="files",
        target_rel="suites/nutrition/eval_prompts_nutribench.csv",
        target_rels=(
            "suites/nutrition/eval_prompts_nutribench.csv",
            "suites/nutrition/eval_prompts_realworld.csv",
        ),
        sidecar_rel="suites/nutrition/corpus.sha256",
        readme_entry="suites/nutrition/",
    ),
    CorpusSpec(
        name="loom_lanes",
        kind="file",
        target_rel="suites/loom_lanes/fixtures/collected.json",
        sidecar_rel="suites/loom_lanes/corpus.sha256",
        readme_entry="suites/loom_lanes/",
    ),
    CorpusSpec(
        name="persona_chat",
        kind="files",
        target_rel="suites/persona_chat/persona_prompts.py",
        target_rels=("suites/persona_chat/persona_prompts.py",),
        sidecar_rel="suites/persona_chat/corpus.sha256",
        readme_entry="suites/persona_chat/",
    ),
    CorpusSpec(
        name="spark_serving",
        kind="files",
        target_rel="suites/spark_serving/contracts.py",
        target_rels=("suites/spark_serving/contracts.py",),
        sidecar_rel="suites/spark_serving/corpus.sha256",
        readme_entry="suites/spark_serving/",
    ),
)


def compute_spec_digest(spec: CorpusSpec, root: Path = ROOT) -> str:
    """Compute the deterministic digest for `spec` rooted at `root`."""
    target = root / spec.target_rel
    if spec.kind == "file":
        return corpus_hash.hash_file(target)
    if spec.kind == "files":
        return corpus_freeze.hash_files(spec.target_rels, repo_root=root)
    if spec.kind == "dir":
        return corpus_hash.hash_directory(target, spec.pattern)
    if spec.kind == "tree":
        truncate = None if spec.hex_length == corpus_hash.SHA256_HEX_LEN else spec.hex_length
        return corpus_hash.hash_tree(
            target,
            exclude_dirs=spec.exclude_dirs,
            exclude_files=spec.exclude_files,
            truncate=truncate,
        )
    raise ValueError(f"unknown CorpusSpec kind: {spec.kind!r}")


def discover_sidecar_paths(root: Path = ROOT) -> set[str]:
    """Return relative POSIX paths of all `corpus.sha256` files under `suites/`."""
    suites_dir = root / "suites"
    if not suites_dir.is_dir():
        return set()
    return {path.relative_to(root).as_posix() for path in suites_dir.rglob("corpus.sha256") if path.is_file()}


def verify_spec(spec: CorpusSpec, root: Path = ROOT) -> str:
    """Verify `spec` against its sidecar under `root`, raising `CorpusDrift` on drift."""
    actual = compute_spec_digest(spec, root)
    return corpus_hash.verify_sidecar(
        actual,
        root / spec.sidecar_rel,
        target=root / spec.target_rel,
        hex_length=spec.hex_length,
    )


def find_sidecar_errors(
    root: Path = ROOT,
    specs: tuple[CorpusSpec, ...] = CORPUS_SPECS,
) -> list[str]:
    """Return human-readable parity and digest errors for all `corpus.sha256` sidecars."""
    errors: list[str] = []
    expected_paths = {spec.sidecar_rel for spec in specs}
    actual_paths = discover_sidecar_paths(root)

    for unregistered in sorted(actual_paths - expected_paths):
        errors.append(f"Unregistered corpus sidecar found: {unregistered}")
    for missing in sorted(expected_paths - actual_paths):
        errors.append(f"Missing expected corpus sidecar: {missing}")

    for spec in specs:
        if spec.sidecar_rel not in actual_paths:
            continue
        try:
            verify_spec(spec, root)
        except (corpus_hash.CorpusDrift, FileNotFoundError) as exc:
            errors.append(f"{spec.name}: {exc}")
    return errors


def _readme_sidecar_entries(root: Path = ROOT) -> set[str]:
    """Extract suite directory entries listed in the `corpus.sha256` bullet of `suites/README.md`."""
    text = (root / "suites" / "README.md").read_text(encoding="utf-8")
    bullet_lines: list[str] = []
    collecting = False
    for line in text.splitlines():
        if "**`corpus.sha256`**" in line:
            collecting = True
        elif collecting and line.lstrip().startswith("- **"):
            break
        if collecting:
            bullet_lines.append(line)
    return set(_README_SIDECAR_RE.findall("\n".join(bullet_lines)))


def _copy_spec_to_temp(spec: CorpusSpec, dest_root: Path) -> Path:
    """Copy a single corpus target and its sidecar into `dest_root` and return a file to mutate."""
    src_target = ROOT / spec.target_rel
    dst_target = dest_root / spec.target_rel
    dst_sidecar = dest_root / spec.sidecar_rel
    dst_sidecar.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / spec.sidecar_rel, dst_sidecar)

    if spec.kind == "file":
        dst_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_target, dst_target)
        return dst_target

    if spec.kind == "files":
        copied: list[Path] = []
        for rel in spec.target_rels:
            dst = dest_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst)
            copied.append(dst)
        return copied[0]

    shutil.copytree(src_target, dst_target)
    if spec.kind == "dir":
        files = sorted(p for p in dst_target.glob(spec.pattern) if p.is_file())
        assert files, f"no matching files in {dst_target}"
        return files[0]
    files = sorted(
        p
        for p in dst_target.rglob("*")
        if p.is_file()
        and not any(part in spec.exclude_dirs for part in p.relative_to(dst_target).parts)
        and p.name not in spec.exclude_files
    )
    assert files, f"no matching task files in {dst_target}"
    return files[0]


# ---------------------------------------------------------------- sidecar parity


def test_all_committed_corpus_sidecars_match_disk():
    errors = find_sidecar_errors(ROOT)
    assert not errors, "Corpus sidecar drift detected:\n- " + "\n- ".join(errors)


def test_suites_readme_lists_all_corpus_sidecar_suites():
    documented = _readme_sidecar_entries(ROOT)
    expected = {spec.readme_entry for spec in CORPUS_SPECS}
    assert documented == expected


def test_suite_modules_agree_with_committed_sidecars():
    assert lg_corpus.verify() == lg_corpus.fingerprint()
    assert fs_corpus.verify() == fs_corpus.fingerprint()
    assert fs_behave.verify() == fs_behave.fingerprint()
    assert prr_corpus.verify() is None
    assert prr_corpus.recorded_fingerprint() == prr_corpus.fingerprint()
    assert lr_runner.verify() == lr_runner.fingerprint()
    assert ac_corpus.verify() == ac_corpus.corpus_fingerprint()
    assert len(ac_corpus.corpus_fingerprint()) == 16
    assert ac_runner.corpus_fingerprint() == ac_corpus.corpus_fingerprint()


@pytest.mark.parametrize("spec", CORPUS_SPECS, ids=[s.name for s in CORPUS_SPECS])
def test_modifying_any_pinned_corpus_fails_with_clear_mismatch(tmp_path: Path, spec: CorpusSpec):
    mutated_file = _copy_spec_to_temp(spec, tmp_path)
    assert find_sidecar_errors(tmp_path, specs=(spec,)) == []

    expected_digest = corpus_hash.read_sidecar(tmp_path / spec.sidecar_rel, hex_length=spec.hex_length)
    mutated_file.write_bytes(mutated_file.read_bytes() + b"\n")
    drifted_digest = compute_spec_digest(spec, tmp_path)
    assert drifted_digest != expected_digest

    errors = find_sidecar_errors(tmp_path, specs=(spec,))
    assert len(errors) == 1
    msg = errors[0]
    assert spec.sidecar_rel in msg
    assert expected_digest in msg
    assert drifted_digest in msg


def test_find_sidecar_errors_reports_unregistered_and_missing_sidecars(tmp_path: Path):
    spec = CORPUS_SPECS[0]
    _copy_spec_to_temp(spec, tmp_path)
    extra = tmp_path / "suites" / "extra_suite" / "corpus.sha256"
    extra.parent.mkdir(parents=True)
    extra.write_text("a" * 64 + "\n", encoding="utf-8")

    errors = find_sidecar_errors(tmp_path, specs=(spec,))
    assert any(
        "Unregistered corpus sidecar" in err and "suites/extra_suite/corpus.sha256" in err for err in errors
    )

    (tmp_path / spec.sidecar_rel).unlink()
    errors = find_sidecar_errors(tmp_path, specs=(spec,))
    assert any("Missing expected corpus sidecar" in err and spec.sidecar_rel in err for err in errors)


# ---------------------------------------------------------------- runner wiring


def test_fs_behave_main_rejects_drifted_sidecar_and_honors_allow_unfrozen(
    tmp_path: Path, monkeypatch, capsys
):
    cases_dir = tmp_path / "behave" / "cases"
    cases_dir.mkdir(parents=True)
    src_case = sorted((ROOT / "suites" / "fleet_steering" / "behave" / "cases").glob("*.json"))[0]
    shutil.copy2(src_case, cases_dir / src_case.name)
    (tmp_path / "behave" / "corpus.sha256").write_text("0" * 64 + "\n", encoding="utf-8")

    fleet = tmp_path / "fleet"
    fleet.mkdir()
    monkeypatch.setattr(fs_behave, "_engine", lambda _args: fs_behave.Engine("codex", "/bin/true", "m"))
    monkeypatch.setattr(
        fs_behave,
        "run_all",
        lambda _args, _roots, _engine: {
            "passed": 1,
            "graded": 1,
            "degraded": 0,
            "unchanged": 0,
            "pass_rate": 1.0,
            "engine": "codex/m",
            "results": [],
        },
    )

    base_argv = ["run", "--root", f"fleet={fleet}", "--cases", str(cases_dir)]
    assert fs_behave.main(base_argv) == 2
    err = capsys.readouterr().err
    assert "corpus.sha256" in err
    assert "--allow-unfrozen" in err

    assert fs_behave.main([*base_argv, "--allow-unfrozen"]) == 0


def test_lr_runner_main_rejects_drifted_sidecar_and_honors_allow_unfrozen(tmp_path: Path, capsys):
    fixtures_dir = tmp_path / "lane_review" / "fixtures"
    fixtures_dir.mkdir(parents=True)
    corpus_file = fixtures_dir / "corpus.jsonl"
    row = {
        "id": "d1",
        "label": "GOOD",
        "classes": [],
        "elder_live": {"conclusion": "success", "title": "Elder clear - no markings"},
    }
    corpus_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    (tmp_path / "lane_review" / "corpus.sha256").write_text("0" * 64 + "\n", encoding="utf-8")

    assert lr_runner.main(["--live", "--corpus", str(corpus_file)]) == 2
    err = capsys.readouterr().err
    assert "corpus.sha256" in err
    assert "--allow-unfrozen" in err

    assert lr_runner.main(["--live", "--corpus", str(corpus_file), "--allow-unfrozen"]) == 0


def test_agentic_coding_runner_rejects_drifted_sidecar_and_honors_allow_unfrozen(
    tmp_path: Path, monkeypatch, capsys
):
    drifted_sidecar = tmp_path / "corpus.sha256"
    drifted_sidecar.write_text("0" * 16 + "\n", encoding="utf-8")
    monkeypatch.setattr(ac_runner, "SIDECAR", drifted_sidecar)
    monkeypatch.setattr(ac_runner, "sweep", lambda *_a, **_k: 0)

    base_argv = [
        "--agent",
        "echo",
        "--label",
        "test-model",
        "--endpoint",
        "127.0.0.1:8000",
        "--env",
        "HOST={endpoint_host}",
        "--env",
        "PORT={endpoint_port}",
    ]
    assert ac_runner.main(base_argv) == 2
    err = capsys.readouterr().err
    assert "corpus.sha256" in err
    assert "--allow-unfrozen" in err

    assert ac_runner.main([*base_argv, "--allow-unfrozen"]) == 0
    assert ac_runner.main(["--rescore", str(tmp_path / "r.json"), "--allow-unfrozen"]) == 2


@pytest.mark.parametrize(
    ("suite_dir", "module_name", "check_expr"),
    [
        ("fleet_steering", "fs_behave", "assert m.fingerprint() == m.recorded_fingerprint(); m.verify()"),
        ("lane_review", "lr_runner", "assert m.fingerprint() == m.recorded_fingerprint(); m.verify()"),
        (
            "agentic_coding",
            "ac_corpus",
            "assert m.corpus_fingerprint() == m.recorded_fingerprint(); m.verify()",
        ),
    ],
)
def test_wired_suite_modules_import_tools_corpus_hash_standalone(
    suite_dir: str, module_name: str, check_expr: str
):
    """Standalone suite scripts add `tools/` to `sys.path` and verify sidecars under `python -E -S`."""
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'suites' / suite_dir)!r}); "
        f"import {module_name} as m; "
        f"{check_expr}"
    )
    proc = subprocess.run([sys.executable, "-E", "-S", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------- net_guard parity


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_block_network_is_defined_only_in_net_guard():
    """AST scan confirms `def block_network` exists only in suites/loom_gates/adapters/net_guard.py."""
    definers: list[str] = []
    for py_file in sorted((ROOT / "suites").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "block_network":
                definers.append(py_file.relative_to(ROOT).as_posix())
    assert definers == ["suites/loom_gates/adapters/net_guard.py"]


def test_net_guard_blocks_all_six_socket_methods_with_oserror(monkeypatch):
    net_guard = _load_module(ADAPTERS_DIR / "net_guard.py", "sidecar_test_net_guard")
    targets = (
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
        (socket.socket, "sendto"),
        (socket.socket, "sendmsg"),
        (socket, "create_connection"),
        (socket, "getaddrinfo"),
    )
    originals = [(owner, name, getattr(owner, name)) for owner, name in targets]
    for owner, name, orig in originals:
        monkeypatch.setattr(owner, name, orig)

    net_guard.block_network()

    with pytest.raises(OSError, match="network is off"):
        socket.create_connection(("192.0.2.1", 80))
    with pytest.raises(OSError, match="network is off"):
        socket.getaddrinfo("example.com", 80)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for method_name, call_args in (
            ("connect", (("192.0.2.1", 80),)),
            ("connect_ex", (("192.0.2.1", 80),)),
            ("sendto", (b"x", ("192.0.2.1", 80))),
            ("sendmsg", ([b"x"],)),
        ):
            with pytest.raises(OSError, match="network is off"):
                getattr(sock, method_name)(*call_args)
    finally:
        sock.close()

    monkeypatch.undo()
    for owner, name, orig in originals:
        assert getattr(owner, name) is orig


def test_lg_replay_payload_packs_net_guard_without_tools_dir(monkeypatch):
    monkeypatch.setattr(lg_replay, "_add_archive", lambda *_a, **_k: None)
    raw = lg_replay.payload(lg_corpus.load()[:1], {}, None)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r") as tar:
        names = set(tar.getnames())
    assert "harness/adapters/net_guard.py" in names
    assert not any(name == "tools" or name.startswith("tools/") or "/tools/" in name for name in names)
