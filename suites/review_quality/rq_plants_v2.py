"""Planted multi-function defect fixtures for the review_quality v2 corpus.

Loads static synthetic benchmark defect fixtures from ``data/plants_v2/corpus.jsonl``
on disk (``rq_grade.py`` and ``rq_recommend.py`` remain strictly pure with no I/O).
Each JSON Lines record contains intentional synthetic defect examples used
exclusively to evaluate code-review models; none are executed as production code
in this repository.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

PLANTS_V2_DATA_DIR = Path(__file__).resolve().parent / "data" / "plants_v2"
PLANTS_V2_CORPUS_PATH = PLANTS_V2_DATA_DIR / "corpus.jsonl"
_REQUIRED_FIELDS = frozenset({"kind", "path", "source", "line", "keywords"})


@dataclass(frozen=True)
class Plant:
    """One synthetic v2 planted-defect module specification."""

    kind: str
    path: str
    source: str
    line: int
    keywords: tuple[str, ...]


@cache
def load_plants_v2() -> tuple[Plant, ...]:
    """Load and validate the static v2 planted-defect corpus from JSON Lines."""
    if not PLANTS_V2_CORPUS_PATH.is_file():
        raise FileNotFoundError(f"missing plants v2 corpus: {PLANTS_V2_CORPUS_PATH}")

    raw_text = PLANTS_V2_CORPUS_PATH.read_text(encoding="utf-8")
    if not raw_text.strip():
        raise ValueError(f"empty plants v2 corpus: {PLANTS_V2_CORPUS_PATH}")

    plants: list[Plant] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        entry = json.loads(stripped)
        if not isinstance(entry, dict):
            raise ValueError(f"plants v2 corpus line {line_no} must be a JSON object")
        missing = _REQUIRED_FIELDS - entry.keys()
        if missing:
            raise ValueError(f"plants v2 corpus line {line_no} missing fields: {sorted(missing)}")
        kind = entry["kind"]
        path = entry["path"]
        source = entry["source"]
        line = entry["line"]
        keywords = entry["keywords"]
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError(f"plants v2 corpus line {line_no} has invalid kind")
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"plants v2 corpus line {line_no} has invalid path")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"plants v2 corpus line {line_no} has empty source")
        if isinstance(line, bool) or not isinstance(line, int):
            raise ValueError(f"plants v2 corpus line {line_no} has non-integer line")
        if not isinstance(keywords, list) or not all(isinstance(k, str) for k in keywords):
            raise ValueError(f"plants v2 corpus line {line_no} has invalid keywords")
        plants.append(
            Plant(
                kind=kind,
                path=path,
                source=source,
                line=line,
                keywords=tuple(keywords),
            )
        )
    if not plants:
        raise ValueError(f"plants v2 corpus contains no records: {PLANTS_V2_CORPUS_PATH}")
    return tuple(plants)


PLANTS_V2: tuple[Plant, ...] = load_plants_v2()
