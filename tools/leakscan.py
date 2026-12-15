#!/usr/bin/env python3
"""Scan the tree for things that must not be published.

Weighted toward TOPOLOGY -- private addresses, cluster and host naming,
filesystem paths carrying a username -- because those are the classes a
credential-focused scrub misses.

Two rules this file obeys, both learned the hard way:

1. Run `--selftest` before trusting a clean report. Every pattern is checked
   against a control string it must match. A scanner whose regex silently
   stopped compiling reports "clean" and is worse than no scanner.

2. No identifying literal lives in this file. Patterns that need to match a
   specific person, host or private repository read their terms from a local,
   gitignored file (`tools/leakscan.local.txt`, or $LEAKSCAN_TERMS), so that
   publishing the scanner does not publish the thing it is looking for. Those
   terms are self-tested at runtime exactly like the built-ins.

    python3 tools/leakscan.py --selftest
    python3 tools/leakscan.py .
"""

from __future__ import annotations

import argparse
import ast
import bisect
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

# (class, regex, control string the regex MUST match)
# Controls are synthetic. Nothing here is a real address, key or name.
PATTERNS: list[tuple[str, str, str]] = [
    # --- topology ---
    (
        "cgnat-100.64/10",
        r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b",
        "100.99.99.99",  # leak-guard-allow: synthetic scanner control
    ),
    (
        "rfc1918-ip",
        r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b",
        "192.168.0.1",  # leak-guard-allow: synthetic scanner control
    ),
    ("tailnet-domain", r"(?i)\b[\w-]+\.(?:ts\.net|tailnet\.[\w-]+)\b", "example.ts.net"),
    (
        "cluster-topology",
        r"(?i)\b(?:CNPG|postgres-rw|kubectl\s+-n\s|k3s\b|OKE cluster|DGX)",
        "kubectl -n databases",
    ),
    (
        "private-hostname-url",
        r"(?i)https?://(?:[a-z0-9-]+\.)*(?:local|lan|internal|home)\b",
        "http://host.internal",
    ),
    # --- identity ---
    (
        "username-path",
        r"(?i)/(?:Users|home)/(?!<|\$|USER\b|you\b|runner\b|ubuntu\b)[a-z][a-z0-9_.-]{1,31}/",
        "/Users/someone/",  # leak-guard-allow: synthetic scanner control
    ),
    ("email", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "person@example.org"),
    ("apple-team-id", r"(?i)\bteam[ _-]?id\b[^\n]{0,24}?['\"]?\b[A-Z0-9]{10}\b", "TEAM_ID = 'AB12CD34EF'"),
    # --- credentials ---
    ("aws-access-key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", "AKIAIOSFODNN7EXAMPLE"),
    (
        "private-key-block",
        r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----",
        # Split so a key-detecting hook does not flag the scanner itself.
        "-----BEGIN " + "PRIVATE KEY-----",
    ),
    (
        "secret-literal",
        r"(?i)\b(?:api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*['\"][A-Za-z0-9/+_\-]{16,}['\"]",
        "api_key = 'abcdefghijklmnopqrst'",
    ),
    (
        "provider-token",
        r"\b(?:xox[baprs]-[A-Za-z0-9-]{10,}|gh[pousr]_[A-Za-z0-9]{36}|sk-ant-[A-Za-z0-9_\-]{20,}|sk-[A-Za-z0-9]{32,})\b",
        "xoxb-1234567890-abcdefghij",
    ),
    ("cloud-param-path", r"(?<![\w.])/(?:infra|prod|staging)/[a-z0-9_/-]{4,}", "/infra/llm/some_api_key"),
    # --- false cross-references once this repo is public ---
    ("bare-issue-ref", r"(?<![\w/#&])#\d{2,5}\b", "see #1683"),
]


class _AnchorSpec(NamedTuple):
    case_insensitive: bool
    mode: str  # "prefix" | "email" | "filter"
    anchors: tuple[str, ...]


def _derive_cluster_topology_anchors() -> dict[tuple[str, str], _AnchorSpec]:
    """Derive cluster-topology's anchor spec from PATTERNS without duplicating its literals."""
    for name, regex, _ in PATTERNS:
        if name != "cluster-topology":
            continue
        match = re.fullmatch(r"\(\?i\)\\b\(\?:([^()]+)\)", regex)
        if not match:
            return {}
        anchors: list[str] = []
        for branch in match.group(1).split("|"):
            prefix_match = re.match(r"[A-Za-z0-9 _-]+", branch)
            if not prefix_match:
                return {}
            tail = branch[prefix_match.end() :]
            if tail.startswith(("?", "*", "{0,")):
                return {}
            anchors.append(prefix_match.group(0).lower())
        return {(name, regex): _AnchorSpec(True, "prefix", tuple(anchors))}
    return {}


# Keyed by (name, regex) so any regex edit in PATTERNS never silently drifts
# from its literal anchors; unkeyed entries automatically fall back to per-line
# regex matching.
PATTERN_ANCHORS: dict[tuple[str, str], _AnchorSpec] = {
    (
        "cgnat-100.64/10",
        r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b",
    ): _AnchorSpec(False, "prefix", ("100.",)),
    (
        "rfc1918-ip",
        r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b",
    ): _AnchorSpec(False, "prefix", ("192.168.", "10.", "172.")),
    (
        "tailnet-domain",
        r"(?i)\b[\w-]+\.(?:ts\.net|tailnet\.[\w-]+)\b",
    ): _AnchorSpec(True, "filter", (".ts.net", ".tailnet.")),
    **_derive_cluster_topology_anchors(),
    (
        "private-hostname-url",
        r"(?i)https?://(?:[a-z0-9-]+\.)*(?:local|lan|internal|home)\b",
    ): _AnchorSpec(True, "prefix", ("http://", "https://")),
    (
        "username-path",
        r"(?i)/(?:Users|home)/(?!<|\$|USER\b|you\b|runner\b|ubuntu\b)[a-z][a-z0-9_.-]{1,31}/",
    ): _AnchorSpec(True, "prefix", ("/users/", "/home/")),
    (
        "email",
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    ): _AnchorSpec(False, "email", ("@",)),
    (
        "apple-team-id",
        r"(?i)\bteam[ _-]?id\b[^\n]{0,24}?['\"]?\b[A-Z0-9]{10}\b",
    ): _AnchorSpec(True, "prefix", ("teamid", "team id", "team_id", "team-id")),
    (
        "aws-access-key",
        r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    ): _AnchorSpec(False, "prefix", ("AKIA", "ASIA")),
    (
        "private-key-block",
        r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----",
    ): _AnchorSpec(False, "prefix", ("-----BEGIN ",)),
    (
        "secret-literal",
        r"(?i)\b(?:api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*['\"][A-Za-z0-9/+_\-]{16,}['\"]",
    ): _AnchorSpec(True, "prefix", ("apikey", "api_key", "api-key", "secret", "token", "password", "passwd")),
    (
        "provider-token",
        r"\b(?:xox[baprs]-[A-Za-z0-9-]{10,}|gh[pousr]_[A-Za-z0-9]{36}|sk-ant-[A-Za-z0-9_\-]{20,}|sk-[A-Za-z0-9]{32,})\b",
    ): _AnchorSpec(
        False,
        "prefix",
        ("xoxb-", "xoxa-", "xoxp-", "xoxr-", "xoxs-", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "sk-"),
    ),
    (
        "cloud-param-path",
        r"(?<![\w.])/(?:infra|prod|staging)/[a-z0-9_/-]{4,}",
    ): _AnchorSpec(False, "prefix", ("/infra/", "/prod/", "/staging/")),
    (
        "bare-issue-ref",
        r"(?<![\w/#&])#\d{2,5}\b",
    ): _AnchorSpec(False, "prefix", ("#",)),
}

TERMS_DEFAULT = Path(__file__).resolve().parent / "leakscan.local.txt"
# Reported for a candidate file that could not be read at all.
UNREADABLE = "unreadable-file"
SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".pytest_cache", ".ruff_cache"}
BINARY_EXT = {".parquet", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".whl", ".pyc", ".ico"}


def load_terms(path: Path | None) -> list[tuple[str, str, str]]:
    """Literal terms from a gitignored local file, one per line.

    Each becomes its own case-insensitive pattern class, self-tested like the
    built-ins. Keeping them out of this file is the point: the scanner is
    published, the terms are not.
    """
    env_terms = os.environ.get("LEAKSCAN_TERMS")
    explicit = path is not None or bool(env_terms)
    p = path if path is not None else (Path(env_terms) if env_terms else TERMS_DEFAULT)
    if not p.exists():
        if explicit:
            raise FileNotFoundError(f"terms file not found: {p}")
        return []
    if not p.is_file():
        if explicit:
            raise FileNotFoundError(f"terms path is not a file: {p}")
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        term = line.strip()
        if not term or term.startswith("#"):
            continue
        out.append((f"local-term[{term}]", r"(?i)" + re.escape(term), term))
    return out


SELF_PATH = Path(__file__).resolve()


def _own_table_span(table_name: str) -> tuple[int, int]:
    """Return the inclusive 1-based (start, end) line span of a top-level table in this file."""
    tree = ast.parse(SELF_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == table_name
        ):
            return (node.lineno, node.end_lineno or node.lineno)
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == table_name for target in node.targets
        ):
            return (node.lineno, node.end_lineno or node.lineno)
    raise RuntimeError(f"{table_name} definition not found in leakscan.py")


_PATTERNS_SPAN = _own_table_span("PATTERNS")
_OWN_TABLE_SPANS = (_PATTERNS_SPAN, _own_table_span("PATTERN_ANCHORS"))


def _is_own_control_table(name: str, path: Path, lineno: int) -> bool:
    """This file's own PATTERNS and PATTERN_ANCHORS tables match themselves, by construction.

    Built-in controls and anchor literals are synthetic and published deliberately,
    so they are suppressed within those definitions only. Local-term hits are NOT
    suppressed even here: a private term appearing in this published file is a
    real leak, and that is exactly the hole a blanket self-exclusion would open.
    """
    if name.startswith("local-term[") or path.resolve() != SELF_PATH:
        return False
    return any(start <= lineno <= end for start, end in _OWN_TABLE_SPANS)


def _candidate_files(root: Path) -> list[Path]:
    """Prefer tracked and untracked non-ignored git files; handle single files directly."""
    import subprocess

    if root.is_file():
        return [root]

    try:
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout
        return sorted(root / n for n in out.split("\0") if n)
    except (OSError, subprocess.CalledProcessError):
        pass
    return sorted(root.rglob("*"))


class _ScanEntry(NamedTuple):
    index: int
    name: str
    pattern: str
    rx: re.Pattern[str] | None
    case_insensitive: bool
    mode: str  # "prefix" | "email" | "filter" | "local_ascii" | "fallback"
    anchors: tuple[str, ...]


def _ascii_local_term(name: str, pattern: str) -> str | None:
    """Return the lowercased literal if (name, pattern) is a pure-ASCII local term."""
    if not (name.startswith("local-term[") and name.endswith("]")):
        return None
    term = name[len("local-term[") : -1]
    if not term or not term.isascii() or len(term.splitlines()) != 1:
        return None
    if pattern != r"(?i)" + re.escape(term):
        return None
    return term.lower()


def _build_scan_plan(patterns, only: set[str] | None) -> tuple[list[_ScanEntry], bool]:
    entries: list[_ScanEntry] = []
    needs_lower = False
    for name, pattern, _ in patterns:
        if only is not None and name not in only:
            continue
        idx = len(entries)
        local_needle = _ascii_local_term(name, pattern)
        if local_needle is not None:
            entries.append(_ScanEntry(idx, name, pattern, None, True, "local_ascii", (local_needle,)))
            needs_lower = True
            continue
        spec = PATTERN_ANCHORS.get((name, pattern))
        rx = re.compile(pattern)
        if spec is not None:
            entries.append(_ScanEntry(idx, name, pattern, rx, spec.case_insensitive, spec.mode, spec.anchors))
            if spec.case_insensitive:
                needs_lower = True
        else:
            entries.append(_ScanEntry(idx, name, pattern, rx, False, "fallback", ()))
    return entries, needs_lower


def _build_line_index(text: str) -> tuple[list[str], list[int]]:
    raw_lines = text.splitlines(keepends=True)
    lines = text.splitlines()
    starts: list[int] = []
    offset = 0
    for raw in raw_lines:
        starts.append(offset)
        offset += len(raw)
    return lines, starts


class _FileScanState:
    __slots__ = ("text", "path", "lines", "line_starts", "file_hits", "seen")

    def __init__(self, text: str, path: Path) -> None:
        self.text = text
        self.path = path
        self.lines: list[str] | None = None
        self.line_starts: list[int] | None = None
        self.file_hits: list[tuple[int, int, str, str]] = []
        self.seen: set[tuple[str, int]] = set()

    def ensure_lines(self) -> tuple[list[str], list[int]]:
        if self.lines is None or self.line_starts is None:
            self.lines, self.line_starts = _build_line_index(self.text)
        return self.lines, self.line_starts

    def record_hit(self, entry: _ScanEntry, lineno: int, line: str) -> None:
        key = (entry.name, lineno)
        if key in self.seen or _is_own_control_table(entry.name, self.path, lineno):
            return
        self.seen.add(key)
        self.file_hits.append((lineno, entry.index, entry.name, line.strip()[:160]))


def _resolve_fallback_rx(entry: _ScanEntry, lazy_local_rx: dict[int, re.Pattern[str]]) -> re.Pattern[str]:
    if entry.rx is not None:
        return entry.rx
    rx = lazy_local_rx.get(entry.index)
    if rx is None:
        rx = re.compile(entry.pattern)
        lazy_local_rx[entry.index] = rx
    return rx


def _scan_lines_with_regex(state: _FileScanState, entry: _ScanEntry, rx: re.Pattern[str]) -> None:
    file_lines, _ = state.ensure_lines()
    for lineno, line in enumerate(file_lines, 1):
        if rx.search(line):
            state.record_hit(entry, lineno, line)


def _scan_local_ascii(state: _FileScanState, entry: _ScanEntry, search_text: str) -> None:
    needle = entry.anchors[0]
    start = 0
    while (pos := search_text.find(needle, start)) != -1:
        file_lines, starts = state.ensure_lines()
        line_idx = bisect.bisect_right(starts, pos) - 1
        # scan_tree emits at most one hit per (pattern, line) via state.seen, matching rx.search(line).
        state.record_hit(entry, line_idx + 1, file_lines[line_idx])
        start = pos + 1


def _scan_filter(state: _FileScanState, entry: _ScanEntry, search_text: str) -> None:
    rx = entry.rx
    assert rx is not None
    checked_lines: set[int] = set()
    for anchor in entry.anchors:
        start = 0
        while (pos := search_text.find(anchor, start)) != -1:
            _, starts = state.ensure_lines()
            line_idx = bisect.bisect_right(starts, pos) - 1
            if line_idx not in checked_lines:
                checked_lines.add(line_idx)
                _confirm_anchored_hit(state, entry, rx, pos)
            start = pos + 1


def _confirm_anchored_hit(state: _FileScanState, entry: _ScanEntry, rx: re.Pattern[str], pos: int) -> None:
    file_lines, starts = state.ensure_lines()
    line_idx = bisect.bisect_right(starts, pos) - 1
    lineno = line_idx + 1
    # scan_tree emits at most one hit per (pattern, line), matching per-line rx.search(line).
    if (entry.name, lineno) in state.seen:
        return
    line = file_lines[line_idx]
    # Confirm on the single line to reject cross-newline \s matches.
    if rx.search(line):
        state.record_hit(entry, lineno, line)


def _scan_anchored_entry(state: _FileScanState, entry: _ScanEntry, search_text: str) -> None:
    rx = entry.rx
    assert rx is not None
    offset = 1 if entry.mode == "email" else 0
    text = state.text
    for anchor in entry.anchors:
        start = 0
        while (pos := search_text.find(anchor, start)) != -1:
            match_pos = pos - offset
            if match_pos >= 0 and rx.match(text, match_pos) is not None:
                _confirm_anchored_hit(state, entry, rx, pos)
            start = pos + 1


def _scan_entry(
    state: _FileScanState,
    entry: _ScanEntry,
    text_lower: str | None,
    lower_aligned: bool,
    lazy_local_rx: dict[int, re.Pattern[str]],
) -> None:
    if entry.mode == "fallback" or (entry.case_insensitive and not lower_aligned):
        rx = _resolve_fallback_rx(entry, lazy_local_rx)
        _scan_lines_with_regex(state, entry, rx)
        return

    search_text = text_lower if entry.case_insensitive else state.text
    assert search_text is not None

    if entry.mode == "local_ascii":
        _scan_local_ascii(state, entry, search_text)
    elif entry.mode == "filter":
        _scan_filter(state, entry, search_text)
    else:
        _scan_anchored_entry(state, entry, search_text)


def _scan_text(
    text: str,
    path: Path,
    rel: str,
    plan: list[_ScanEntry],
    needs_lower: bool,
    lazy_local_rx: dict[int, re.Pattern[str]],
) -> list[tuple[str, str, int, str]]:
    if not text:
        return []

    text_lower = text.lower() if needs_lower else None
    lower_aligned = text_lower is not None and len(text_lower) == len(text)
    state = _FileScanState(text, path)

    for entry in plan:
        _scan_entry(state, entry, text_lower, lower_aligned, lazy_local_rx)

    if not state.file_hits:
        return []
    state.file_hits.sort()
    return [(name, rel, lineno, snippet) for lineno, _, name, snippet in state.file_hits]


def scan_tree(root: Path, patterns, only: set[str] | None = None):
    # A name in `only` that no pattern has would leave fewer patterns than
    # asked for, or none, and a scan with none prints CLEAN over anything.
    unknown = sorted(only - {n for n, _, _ in patterns}) if only is not None else []
    if unknown:
        raise ValueError(f"--only names no pattern class: {unknown}")
    findings = []
    plan, needs_lower = _build_scan_plan(patterns, only)
    lazy_local_rx: dict[int, re.Pattern[str]] = {}
    single_file = root.is_file()
    for path in _candidate_files(root):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in BINARY_EXT:
            continue
        rel = path.name if single_file else str(path.relative_to(root))
        try:
            data = path.read_bytes()
        except OSError as error:
            # A file that was not read was not checked, so the run must not
            # print CLEAN over it. The error type only: no content, no path
            # beyond the tracked name.
            findings.append((UNREADABLE, rel, 0, type(error).__name__))
            continue
        # Bytes that are not UTF-8 (a corpus row saved in Latin-1, one stray
        # byte) are replaced, not a reason to skip the file. Skipping it used
        # to report the whole file clean whatever else it held.
        text = data.decode("utf-8", errors="replace")
        findings.extend(_scan_text(text, path, rel, plan, needs_lower, lazy_local_rx))
    return findings


def selftest(patterns) -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i, (_, _, control) in enumerate(patterns):
            (root / f"control_{i}.txt").write_text(f"control: {control}\n", encoding="utf-8")
        found = {f[0] for f in scan_tree(root, patterns)}
        expected = {p[0] for p in patterns}
        for name in sorted(expected):
            print(f"  {'FIRED  ' if name in found else 'BROKEN '} {name}")
        missing = expected - found
        print(f"\npositive control: {len(found)}/{len(expected)} classes fired")
        if missing:
            print(f"FAIL: pattern(s) that never matched their own control: {sorted(missing)}")
            return 1
        print("PASS: every class fires on its own control, so a clean report means something.")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--terms", type=Path, default=None)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    try:
        terms = load_terms(args.terms)
    except FileNotFoundError as error:
        ap.error(str(error))
    patterns = PATTERNS + terms
    if terms:
        print(f"(loaded {len(terms)} local term(s))", file=sys.stderr)

    if args.selftest:
        return selftest(patterns)
    if not args.root:
        ap.error("root required unless --selftest")

    only = set(args.only.split(",")) if args.only else None
    try:
        findings = scan_tree(Path(args.root).resolve(), patterns, only)
    except ValueError as error:
        ap.error(str(error))
    if not findings:
        print(f"CLEAN: 0 findings under {args.root}")
        return 0
    by_class: dict[str, list] = {}
    for f in findings:
        by_class.setdefault(f[0], []).append(f)
    for name in sorted(by_class):
        print(f"\n### {name}  ({len(by_class[name])} hits)")
        for _, rel, ln, line in by_class[name][:25]:
            print(f"  {rel}:{ln}: {line}")
        if len(by_class[name]) > 25:
            print(f"  ... {len(by_class[name]) - 25} more")
    print(f"\nTOTAL: {len(findings)} findings in {len({f[1] for f in findings})} files")
    return 1


if __name__ == "__main__":
    sys.exit(main())
