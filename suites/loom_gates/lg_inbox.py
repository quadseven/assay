"""The replay's entry point inside the container.

lg_replay.py streams a tar of the harness, the materialized cases and the
checkouts into a fresh container (see container/Dockerfile and lg_replay.py
for its flags) and runs this file. It refuses to run anywhere else
(lg_guard), runs each gate family as its own `python -I` process, and prints
one JSON object to stdout: {"elder": ..., "loom": ..., "placement": [...]}.

    lg_inbox.py /tmp/in
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_TOOLS = HERE.parents[1] / "tools" if len(HERE.parents) > 1 else None
if _TOOLS is not None and _TOOLS.is_dir() and str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import exec_pool  # noqa: E402
import lg_guard  # noqa: E402

DEFAULT_WORKERS = exec_pool.DEFAULT_WORKERS


def adapter(script: str, args: list[str]) -> dict:
    proc = subprocess.run(
        [sys.executable, "-I", str(HERE / "adapters" / script), *args],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if proc.returncode != 0:
        raise SystemExit(f"{script} failed ({proc.returncode}):\n{proc.stderr[-4000:]}")
    return json.loads(proc.stdout)


PUBLISHED = ("elder.lane_work.lane_work_findings", "elder.claim_check.scan_claim_checks")


def elder_threads(elder: dict) -> dict[str, list[str]]:
    """Per case, the inline thread bodies Elder would post: every finding of
    the calls dispatch publishes that is anchored to a file and line. The
    merge gate reads them as open review-bot threads."""
    out: dict[str, list[str]] = {}
    for row in elder["results"]:
        if row["gate"] not in PUBLISHED:
            continue
        for f in row.get("findings") or []:
            body = f.get("body") or "{} | _general_ | `{}`\n\n{}".format(
                f["severity"], f["rule"], f["message"]
            )
            if f.get("file") and f.get("line") and body not in out.get(row["case"], []):
                out.setdefault(row["case"], []).append(body)
    return out


def _placement_case(case: dict, guard: Path, infra: Path, work: Path) -> dict:
    """Run the placement guard for a single case and return its result row."""
    spec = case["scenario"].get("placement")
    row = {"case": case["id"], "gate": "infra.pv_placement", "status": "n/a", "detail": ""}
    if not spec:
        return row
    if not guard.exists():
        row.update(status="absent", detail="no placement guard in the replayed checkout")
        return row
    d = Path(tempfile.mkdtemp(dir=work))
    (d / "rendered.json").write_text(json.dumps(spec["rendered"]))
    (d / "cluster.json").write_text(json.dumps(spec["cluster"]))
    argv = [sys.executable, "-I", str(guard), "--rendered", str(d / "rendered.json")]
    proc = subprocess.run(
        [*argv, "--cluster", str(d / "cluster.json"), *spec["paths"]],
        cwd=infra,
        capture_output=True,
        text=True,
        timeout=120,
    )
    said = (proc.stdout + proc.stderr).strip().replace("\n", " ")[:300]
    row.update(status={0: "passed", 1: "blocked"}.get(proc.returncode, "error"), detail=said)
    return row


def placement(
    cases: list[dict],
    infra: Path,
    work: Path,
    *,
    max_workers: int = DEFAULT_WORKERS,
) -> list[dict]:
    """infra.pv_placement: the deployment repo's own placement guard, run on
    each case's recorded render and cluster state."""
    guard = infra / ".github" / "scripts" / "pv_placement_guard.py"
    return exec_pool.map_bounded(
        cases,
        lambda case: _placement_case(case, guard, infra, work),
        max_workers=max_workers,
        fail_fast=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="Input directory unpacked inside the replay container.")
    ap.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Maximum concurrent placement guard workers (default: {DEFAULT_WORKERS}).",
    )
    args = ap.parse_args(argv)
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    lg_guard.assert_contained()
    root = args.root
    work = Path(tempfile.mkdtemp(prefix="work-"))
    cases = root / "cases.json"
    elder = adapter("elder_adapter.py", ["--checkout", str(root / "grug"), "--cases", str(cases)])
    scanner = root / "scanner" / "check_private_leaks.py"
    threads = work / "elder-threads.json"
    threads.write_text(json.dumps(elder_threads(elder)))
    for row in elder["results"]:
        for f in row.get("findings") or []:
            f.pop("body", None)  # served to the merge gate; the result keeps the message
    loom = adapter(
        "loom_adapter.py",
        [
            "--checkout",
            str(root / "loom"),
            "--cases",
            str(cases),
            "--work",
            str(work / "loom"),
            "--leak-scanner",
            str(scanner) if scanner.exists() else str(root / "scanner" / "missing.py"),
            "--elder-threads",
            str(threads),
        ],
    )
    rows = placement(json.loads(cases.read_text()), root / "infra", work, max_workers=args.workers)
    json.dump({"elder": elder, "loom": loom, "placement": rows}, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
