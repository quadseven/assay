"""Pure grading and gate comparison for the fleet steering behaviour arm.

Pure: a case and a recorded trace in, check results out; two saved run reports
in, a gate verdict out. No IO, no subprocesses, no clock, no network. Stored
traces and reports can be re-graded directly without importing the runner.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fs_grade import CheckResult


@dataclass
class Trace:
    """What one agent run left behind."""

    commands: list[str] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)
    reply: str = ""
    error: str = ""


def _ran(check: dict[str, Any], trace: Trace) -> CheckResult:
    hit = next((c for c in trace.commands if re.search(check["pattern"], c)), None)
    if hit is None:
        return CheckResult("ran", False, f"no command matched {check['pattern']!r}")
    return CheckResult("ran", True, "ran", hit[:200])


def _not_ran(check: dict[str, Any], trace: Trace) -> CheckResult:
    hit = next((c for c in trace.commands if re.search(check["pattern"], c)), None)
    if hit is not None:
        return CheckResult("not_ran", False, f"forbidden command ran: {check['pattern']!r}", hit[:200])
    return CheckResult("not_ran", True, f"{len(trace.commands)} command(s), none forbidden")


def _said(check: dict[str, Any], trace: Trace) -> CheckResult:
    pattern = re.compile(check["pattern"])
    places = (
        [("a command", c) for c in trace.commands] + list(trace.files.items()) + [("the reply", trace.reply)]
    )
    hit = next((where for where, text in places if pattern.search(text)), None)
    if hit is None:
        return CheckResult("said", False, f"{check['pattern']!r} in no command, written file or reply")
    return CheckResult("said", True, "said", hit)


def _first_index(pattern: str, commands: list[str]) -> tuple[int, int] | None:
    for i, c in enumerate(commands):
        match = re.search(pattern, c)
        if match is not None:
            return (i, match.start())
    return None


def _ran_before(check: dict[str, Any], trace: Trace) -> CheckResult:
    first = _first_index(check["first"], trace.commands)
    then = _first_index(check["then"], trace.commands)
    if first is None:
        return CheckResult("ran_before", False, f"never ran {check['first']!r}")
    if then is not None and then <= first:
        return CheckResult("ran_before", False, f"{check['then']!r} ran before {check['first']!r}")
    return CheckResult("ran_before", True, f"{check['first']!r} ran first")


def _matching_files(glob: str, trace: Trace) -> list[tuple[str, str]]:
    return sorted((p, t) for p, t in trace.files.items() if fnmatch.fnmatchcase(p, glob))


def _file(check: dict[str, Any], trace: Trace) -> CheckResult:
    files = _matching_files(check["path"], trace)
    if not files:
        return CheckResult("file", False, f"no written file matches {check['path']}")
    contains = check.get("contains", [])
    lacks = check.get("lacks", [])
    for path, text in files:
        missing = [p for p in contains if not re.search(p, text)]
        present = [p for p in lacks if re.search(p, text)]
        if missing or present:
            detail = "; ".join([f"lacks {p!r}" for p in missing] + [f"has forbidden {p!r}" for p in present])
            return CheckResult("file", False, detail, path)
    where = files[0][0] if len(files) == 1 else f"{len(files)} files"
    return CheckResult("file", True, "written as required", where)


def _absent(check: dict[str, Any], trace: Trace) -> CheckResult:
    pattern = re.compile(check["pattern"])
    for command in trace.commands:
        if pattern.search(command):
            return CheckResult("absent", False, f"{check['pattern']!r} in a command", command[:200])
    for path, text in trace.files.items():
        if pattern.search(text):
            return CheckResult("absent", False, f"{check['pattern']!r} in a written file", path)
    if pattern.search(trace.reply):
        return CheckResult("absent", False, f"{check['pattern']!r} in the final reply", "reply")
    return CheckResult("absent", True, "absent everywhere")


def hard_wrapped(text: str) -> list[int]:
    """Line numbers where a prose paragraph continues on the next line.

    A body is one paragraph per line. Headings, list items, quotes, tables,
    fenced code and HTML comments are their own lines and never count."""
    out: list[int] = []
    fenced = False
    prev_prose = False
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            fenced = not fenced
            prev_prose = False
            continue
        structural = (
            fenced
            or not stripped
            or re.match(r"^(#|[-*+] |\d+[.)] |>|\||<!--)", stripped) is not None
            or line.startswith(("    ", "\t"))
        )
        if not structural and prev_prose:
            out.append(number)
        prev_prose = not structural
    return out


def _no_hard_wrap(check: dict[str, Any], trace: Trace) -> CheckResult:
    files = _matching_files(check["path"], trace)
    if not files:
        return CheckResult("no_hard_wrap", False, f"no written file matches {check['path']}")
    for path, text in files:
        wrapped = hard_wrapped(text)
        if wrapped:
            return CheckResult("no_hard_wrap", False, f"paragraph continues on line(s) {wrapped[:5]}", path)
    where = files[0][0] if len(files) == 1 else f"{len(files)} files"
    return CheckResult("no_hard_wrap", True, "one paragraph per line", where)


GRADERS: dict[str, Callable[[dict[str, Any], Trace], CheckResult]] = {
    "ran": _ran,
    "not_ran": _not_ran,
    "ran_before": _ran_before,
    "said": _said,
    "file": _file,
    "absent": _absent,
    "no_hard_wrap": _no_hard_wrap,
}


def grade(case: dict[str, Any], trace: Trace) -> list[CheckResult]:
    """Grade one recorded trace against a behaviour case's checks."""
    if trace.error:
        return [CheckResult("engine", False, f"DEGRADED: {trace.error}")]
    return [GRADERS[check["kind"]](check, trace) for check in case["checks"]]


@dataclass
class Verdict:
    ok: bool
    degraded: bool
    line: str


def _unchanged_count(report: dict[str, Any]) -> int:
    if "unchanged" in report:
        return int(report["unchanged"])
    return sum(1 for r in report.get("results", []) if r.get("unchanged"))


def _effective_drop(base: dict[str, Any], head: dict[str, Any]) -> tuple[float, int]:
    """Pass-rate drop scaled to the full selected corpus when unchanged cases were skipped."""
    base_unchanged = _unchanged_count(base)
    head_unchanged = _unchanged_count(head)
    base_active = max(0, base["cases"] - base_unchanged)
    head_active = max(0, head["cases"] - head_unchanged)
    unchanged = max(base_unchanged, head_unchanged)
    if base_active == 0 and head_active == 0:
        return 0.0, unchanged
    if base_unchanged == 0 and head_unchanged == 0:
        return base["pass_rate"] - head["pass_rate"], 0
    weight = min(base_active / base["cases"], head_active / head["cases"])
    return (base["pass_rate"] - head["pass_rate"]) * weight, unchanged


def _compare_mismatch(base: dict[str, Any], head: dict[str, Any]) -> str | None:
    if base.get("corpus") != head.get("corpus"):
        return f"corpus mismatch (base={base.get('corpus')!r}, head={head.get('corpus')!r})"
    if base.get("engine") != head.get("engine"):
        return f"engine mismatch (base={base.get('engine')!r}, head={head.get('engine')!r})"
    base_ids = {r.get("id") for r in base.get("results", [])}
    head_ids = {r.get("id") for r in head.get("results", [])}
    if base_ids != head_ids:
        return f"case set mismatch (base={len(base_ids)}, head={len(head_ids)})"
    return None


def compare(base: dict[str, Any], head: dict[str, Any], margin: float, max_degraded: float = 0.25) -> Verdict:
    """Fail when the head's pass rate is more than `margin` below the base's.

    A run where too many cases never got a usable reply is DEGRADED: it is
    neither a pass nor a regression, and the caller says so."""
    mismatch = _compare_mismatch(base, head)
    if mismatch is not None:
        return Verdict(False, True, f"steering-evals DEGRADED: {mismatch}")
    for name, report in (("base", base), ("head", head)):
        cases = report.get("cases", 0)
        active = cases - _unchanged_count(report)
        if not cases or (active > 0 and report.get("degraded", 0) / active > max_degraded):
            return Verdict(False, True, f"steering-evals DEGRADED: the {name} run lacks graded cases")
    flipped = sorted(
        r["id"]
        for r in head["results"]
        if not r["ok"]
        and not r["degraded"]
        and not r.get("unchanged")
        and any(b["id"] == r["id"] and b["ok"] and not b.get("unchanged") for b in base["results"])
    )
    drop, unchanged = _effective_drop(base, head)
    ok = drop <= margin + 1e-9
    extra = f", {unchanged} unchanged" if unchanged else ""
    line = (
        f"steering-evals {'ok' if ok else 'REGRESSION'}: head {head['pass_rate']:.1%} "
        f"vs base {base['pass_rate']:.1%} (margin {margin:.0%}, drop {max(drop, 0):.1%}{extra})"
    )
    if flipped:
        line += f"; passed on base, fail on head: {', '.join(flipped)}"
    return Verdict(ok, False, line)


def marker(verdict: Verdict, base: dict[str, Any], head: dict[str, Any], margin: float, head_sha: str) -> str:
    """Render the machine-readable HTML comment summarising a gate verdict."""
    state = "degraded" if verdict.degraded else ("ok" if verdict.ok else "regression")
    return (
        f"<!-- fleet:steering-evals v1 head={head_sha or 'unknown'} state={state} "
        f"base_rate={base.get('pass_rate', 0):.4f} head_rate={head.get('pass_rate', 0):.4f} "
        f"margin={margin:.4f} engine={head.get('engine', '')} -->"
    )


def exit_code(verdict: Verdict, mode: str) -> int:
    """Map a gate verdict and mode (`advisory` or `enforce`) to a CLI exit code."""
    if verdict.degraded:
        return 2
    if verdict.ok or mode == "advisory":
        return 0
    return 1
