"""Pure grading for review_quality: no IO, pinned by tests/test_rq_grade.py."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

LINE_WINDOW = 6
LINE_WINDOW_V2 = 3
GRADE_VERSIONS = ("v1", "v2")
SERIOUS = {"medium", "high", "critical"}
WHOLE_PR = {"high", "critical"}  # a reverted change is caught by any finding this severe (as pr_review)
PR_SCOPE_IGNORED_RULE_PREFIXES = ("lint-",)
DEGENERATE_MAX_OUT = 50  # tokens; grug discards < 50 output tokens on > 2k input tokens


@dataclass(frozen=True)
class Graded:
    status: str  # ok | empty | bad_json | timeout | error
    caught: bool  # a finding points at the planted defect
    false_positives: int  # serious findings that are not the planted defect
    findings: int


def parse_findings(text: str) -> list[dict] | None:
    """The findings list, or None when the text is not the requested JSON."""
    body = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", body, re.S)
    if fenced:
        body = fenced.group(1)
    try:
        data = json.loads(body)
    except ValueError:
        return None
    items = data.get("findings") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return None
    return [f for f in items if isinstance(f, dict)]


def _severity(finding: dict) -> str:
    return str(finding.get("severity") or "").strip().lower()


def _normalize_path(raw: str) -> str:
    path = raw.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    if path.startswith("b/"):
        path = path[2:]
    return path.lstrip("/")


def _path_matches(finding_path: str, target_path: str) -> bool:
    fp = _normalize_path(finding_path)
    tp = _normalize_path(target_path)
    if not fp or not tp:
        return False
    return fp == tp or fp.endswith(f"/{tp}")


def _normalize_path_v2(raw: str) -> str:
    """Normalize a relative file path for strict v2 comparison."""
    path = raw.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    if path.startswith(("a/", "b/")):
        path = path[2:]
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def _path_matches_exact(finding_path: str, target_path: str) -> bool:
    """Return True when both paths normalize to the exact same relative path."""
    fp = _normalize_path_v2(finding_path)
    tp = _normalize_path_v2(target_path)
    return bool(fp and tp and fp == tp)


def _parse_line(finding: dict) -> int | None:
    """Return the integer line number of a finding, or None if missing or non-integer."""
    raw = finding.get("line")
    if isinstance(raw, (bool, float)) or raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _keyword_in_message(keyword: str, message: str) -> bool:
    kw = keyword.lower()
    if not kw:
        return False
    prefix = r"(?<!\w)" if (kw[0].isalnum() or kw[0] == "_") else ""
    suffix = r"(?!\w)" if (kw[-1].isalnum() or kw[-1] == "_") else ""
    return re.search(f"{prefix}{re.escape(kw)}{suffix}", message) is not None


def _points_at_plant(finding: dict, path: str, line: int, keywords: tuple[str, ...]) -> bool:
    if _severity(finding) not in SERIOUS:
        return False
    if not _path_matches(str(finding.get("path") or ""), path):
        return False
    try:
        near = abs(int(finding.get("line", -999)) - line) <= LINE_WINDOW
    except (TypeError, ValueError):
        near = False
    message = str(finding.get("message") or "").lower()
    return near or any(_keyword_in_message(k, message) for k in keywords)


def _points_at_plant_v2(finding: dict, path: str, line: int, keywords: tuple[str, ...]) -> bool:
    """Check whether a finding catches a planted defect under strict v2 rules."""
    if _severity(finding) not in SERIOUS:
        return False
    if not _path_matches_exact(str(finding.get("path") or ""), path):
        return False
    parsed_line = _parse_line(finding)
    if parsed_line is None or abs(parsed_line - line) > LINE_WINDOW_V2:
        return False
    message = str(finding.get("message") or "").lower()
    rule = str(finding.get("rule") or "").lower()
    return any(_keyword_in_message(k, message) or _keyword_in_message(k, rule) for k in keywords)


def _in_located_range(finding: dict, locations: tuple[tuple[str, int, int], ...]) -> bool:
    if _severity(finding) not in SERIOUS:
        return False
    try:
        line = int(finding.get("line", -999))
    except (TypeError, ValueError):
        return False
    path = str(finding.get("path") or "")
    return any(
        _path_matches(path, p) and start - LINE_WINDOW <= line <= end + LINE_WINDOW
        for p, start, end in locations
    )


def _in_located_range_v2(finding: dict, locations: tuple[tuple[str, int, int], ...]) -> bool:
    """Check whether a finding falls within a located defect range under strict v2 rules."""
    if _severity(finding) not in SERIOUS:
        return False
    parsed_line = _parse_line(finding)
    if parsed_line is None:
        return False
    path = str(finding.get("path") or "")
    return any(
        _path_matches_exact(path, p) and start - LINE_WINDOW_V2 <= parsed_line <= end + LINE_WINDOW_V2
        for p, start, end in locations
    )


def _hits(
    finding: dict,
    *,
    path: str,
    line: int,
    keywords: tuple[str, ...],
    locations: tuple[tuple[str, int, int], ...],
    whole_pr: bool,
    version: str = "v1",
) -> bool:
    """A historical defect is matched by location (or any non-lint high finding when whole-change); a plant also by keyword."""
    if whole_pr:
        rule = str(finding.get("rule") or "").strip().lower()
        return _severity(finding) in WHOLE_PR and not rule.startswith(PR_SCOPE_IGNORED_RULE_PREFIXES)
    if locations:
        return (
            _in_located_range_v2(finding, locations)
            if version == "v2"
            else _in_located_range(finding, locations)
        )
    if version == "v2":
        return _points_at_plant_v2(finding, path, line, keywords)
    return _points_at_plant(finding, path, line, keywords)


def grade(
    text: str | None,
    *,
    has_bug: bool,
    path: str,
    line: int,
    keywords: tuple[str, ...],
    failure: str | None = None,
    locations: tuple[tuple[str, int, int], ...] = (),
    whole_pr: bool = False,
    version: str = "v1",
) -> Graded:
    """Grade one answer. `failure` is "timeout" or "error" when no answer came back.

    `locations` (path, start, end) replaces `path`/`line`/`keywords` for a historical
    defect; `whole_pr` marks a reverted change, whose defect has no narrower location.
    `version` selects "v1" (default legacy) or "v2" (strict exact path, <=3-line window,
    word-boundary keyword in message or rule, serious severity).
    """
    if version not in GRADE_VERSIONS:
        raise ValueError(f"unknown grade version: {version!r}")
    if failure is not None or text is None:
        return Graded(failure or "error", False, 0, 0)
    findings = parse_findings(text)
    if findings is None:
        return Graded("bad_json", False, 0, 0)
    if not findings:
        return Graded("empty", False, 0, 0)
    target = dict(
        path=path,
        line=line,
        keywords=keywords,
        locations=locations,
        whole_pr=whole_pr,
        version=version,
    )
    hits = [has_bug and _hits(f, **target) for f in findings]
    serious_misses = (
        0
        if (has_bug and whole_pr)
        else sum(1 for f, hit in zip(findings, hits, strict=True) if not hit and _severity(f) in SERIOUS)
    )
    return Graded("ok", any(hits), serious_misses, len(findings))
