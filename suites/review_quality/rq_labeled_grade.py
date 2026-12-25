"""Pure grading for the labeled review-comment slice: no network IO, pinned by tests/test_rq_labeled_grade.py."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import rq_labeled_corpus

VALID_VERDICTS: tuple[str, ...] = rq_labeled_corpus.JUDGMENTS
POSITIVE_VERDICT = "acted_on"
QUALITY_STATUSES: tuple[str, ...] = ("ok", "bad_json")


class LabeledCorpusError(RuntimeError):
    """Raised when the frozen labeled review-comment corpus fails integrity verification."""


@dataclass(frozen=True)
class LabeledGraded:
    """Result of grading one model response against a labeled review-comment row."""

    status: str  # ok | bad_json | timeout | error
    predicted: str | None  # acted_on | declined | None
    expected: str  # acted_on | declined
    correct: bool


@dataclass(frozen=True)
class ClassificationMetrics:
    """Separate accuracy, precision, and recall counts and rates for a set of graded rows."""

    total: int
    evaluated: int
    valid: int
    bad_json: int
    timeouts: int
    errors: int
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float | None
    precision: float | None
    recall: float | None


@dataclass(frozen=True)
class LabeledScore:
    """Overall and per-change_kind classification metrics for labeled review-comment grading."""

    overall: ClassificationMetrics
    by_kind: dict[str, ClassificationMetrics]


def parse_verdict(text: str) -> str | None:
    """Parse a model JSON response and return 'acted_on' or 'declined', or None if invalid."""
    if not isinstance(text, str):
        return None
    body = text.strip()
    if not body:
        return None
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", body, re.S)
    if fenced:
        body = fenced.group(1)
    try:
        data = json.loads(body)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    raw = data.get("verdict")
    if not isinstance(raw, str):
        return None
    normalized = raw.strip().lower()
    return normalized if normalized in VALID_VERDICTS else None


def grade_verdict(
    text: str | None,
    *,
    expected: str,
    failure: str | None = None,
) -> LabeledGraded:
    """Grade one reviewer verdict response against the expected ground-truth judgment."""
    if expected not in VALID_VERDICTS:
        raise ValueError(f"unknown expected verdict: {expected!r}")
    if failure is not None or text is None:
        return LabeledGraded(status=failure or "error", predicted=None, expected=expected, correct=False)
    predicted = parse_verdict(text)
    if predicted is None:
        return LabeledGraded(status="bad_json", predicted=None, expected=expected, correct=False)
    return LabeledGraded(
        status="ok",
        predicted=predicted,
        expected=expected,
        correct=(predicted == expected),
    )


def _ratio(numerator: int, denominator: int) -> float | None:
    """Return numerator / denominator, or None when denominator is zero."""
    return numerator / denominator if denominator > 0 else None


def _confusion_counts(evaluable: Sequence[Mapping[str, object]]) -> tuple[int, int, int, int]:
    """Compute (tp, fp, tn, fn) with POSITIVE_VERDICT as the positive class."""
    tp = fp = tn = fn = 0
    for row in evaluable:
        expected = row.get("expected")
        predicted = row.get("predicted")
        if expected == POSITIVE_VERDICT:
            if predicted == POSITIVE_VERDICT:
                tp += 1
            else:
                fn += 1
        elif predicted == POSITIVE_VERDICT:
            fp += 1
        elif predicted == "declined":
            tn += 1
    return tp, fp, tn, fn


def compute_metrics(rows: Sequence[Mapping[str, object]]) -> ClassificationMetrics:
    """Compute accuracy, separate precision, and separate recall over graded rows.

    Timeouts and transport errors are excluded from quality denominators while
    bad_json responses remain in quality denominators (reducing accuracy and,
    on acted_on rows, recall).
    """
    evaluable = [row for row in rows if row.get("status") in QUALITY_STATUSES]
    valid = sum(1 for row in rows if row.get("status") == "ok")
    bad_json = sum(1 for row in rows if row.get("status") == "bad_json")
    timeouts = sum(1 for row in rows if row.get("status") == "timeout")
    errors = sum(1 for row in rows if row.get("status") == "error")
    tp, fp, tn, fn = _confusion_counts(evaluable)
    evaluated = len(evaluable)
    return ClassificationMetrics(
        total=len(rows),
        evaluated=evaluated,
        valid=valid,
        bad_json=bad_json,
        timeouts=timeouts,
        errors=errors,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=_ratio(tp + tn, evaluated),
        precision=_ratio(tp, tp + fp),
        recall=_ratio(tp, tp + fn),
    )


def score_rows(rows: Sequence[Mapping[str, object]]) -> LabeledScore:
    """Compute overall and per-change_kind metrics for graded labeled-comment rows."""
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        kind = str(row.get("change_kind") or "unknown")
        grouped.setdefault(kind, []).append(row)

    ordered_kinds = [kind for kind in rq_labeled_corpus.KINDS if kind in grouped]
    extra_kinds = sorted(kind for kind in grouped if kind not in rq_labeled_corpus.KINDS)
    by_kind = {kind: compute_metrics(grouped[kind]) for kind in (*ordered_kinds, *extra_kinds)}
    return LabeledScore(overall=compute_metrics(rows), by_kind=by_kind)


def verify_labeled_corpus(rows: object, metadata: object) -> None:
    """Verify labeled corpus rows against sidecar metadata; raise LabeledCorpusError on any mismatch."""
    if not isinstance(rows, list):
        raise LabeledCorpusError("labeled corpus must be a JSON array of row objects")
    if not isinstance(metadata, dict):
        raise LabeledCorpusError("labeled corpus metadata must be a JSON object")
    try:
        rq_labeled_corpus.validate_corpus(rows)
    except ValueError as exc:
        raise LabeledCorpusError(str(exc)) from exc

    expected_total = metadata.get("total_rows")
    if expected_total != len(rows):
        raise LabeledCorpusError(
            f"total_rows mismatch: metadata has {expected_total!r}, corpus has {len(rows)}"
        )

    expected_hashes = metadata.get("row_hashes")
    actual_hashes = [rq_labeled_corpus.row_hash(row) for row in rows]
    if expected_hashes != actual_hashes:
        raise LabeledCorpusError("row_hashes mismatch between labeled corpus and metadata sidecar")

    expected_digest = metadata.get("digest")
    actual_digest = rq_labeled_corpus.corpus_digest(rows)
    if expected_digest != actual_digest:
        raise LabeledCorpusError(
            f"corpus digest mismatch: metadata has {expected_digest!r}, computed {actual_digest!r}"
        )


def _read_json_file(path: Path, label: str) -> object:
    """Read and parse a local JSON file, raising LabeledCorpusError on IO or parse failure."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise LabeledCorpusError(f"unable to read {label} at {path}: {exc}") from exc
    try:
        return json.loads(text)
    except ValueError as exc:
        raise LabeledCorpusError(f"invalid JSON in {label} at {path}: {exc}") from exc


def load_verified_corpus(
    data_path: Path = rq_labeled_corpus.DATA_FILE,
    metadata_path: Path = rq_labeled_corpus.METADATA_FILE,
) -> tuple[list[dict], dict]:
    """Load and verify the frozen labeled review-comment corpus against its metadata sidecar.

    Fails closed by raising LabeledCorpusError if either file is missing, invalid JSON,
    fails schema/uniqueness validation, or mismatches total_rows, row_hashes, or digest.
    """
    rows = _read_json_file(data_path, "labeled corpus")
    metadata = _read_json_file(metadata_path, "labeled corpus metadata")
    verify_labeled_corpus(rows, metadata)
    assert isinstance(rows, list) and isinstance(metadata, dict)
    return rows, metadata
