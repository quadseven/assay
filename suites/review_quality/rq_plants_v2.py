"""Planted multi-function defect fixtures for the review_quality v2 corpus.

Loads static synthetic benchmark defect fixtures from ``data/plants_v2/`` on
disk (``rq_grade.py`` and ``rq_recommend.py`` remain strictly pure with no I/O).
Each fixture file contains intentional synthetic defect examples used
exclusively to evaluate code-review models; none are executed as production code
in this repository.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

PLANTS_V2_DATA_DIR = Path(__file__).resolve().parent / "data" / "plants_v2"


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
    """Load and validate the static v2 planted-defect fixtures from disk."""
    manifest_path = PLANTS_V2_DATA_DIR / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing plants v2 manifest: {manifest_path}")

    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("plants v2 manifest must be a non-empty list")

    plants: list[Plant] = []
    for entry in entries:
        fixture_path = (PLANTS_V2_DATA_DIR / entry["file"]).resolve()
        if fixture_path.parent != PLANTS_V2_DATA_DIR or not fixture_path.is_file():
            raise FileNotFoundError(f"missing plants v2 fixture: {entry['file']!r}")
        source = fixture_path.read_text(encoding="utf-8")
        if not source.strip():
            raise ValueError(f"empty plants v2 fixture: {fixture_path.name}")
        plants.append(
            Plant(
                kind=entry["kind"],
                path=entry["path"],
                source=source,
                line=int(entry["line"]),
                keywords=tuple(entry["keywords"]),
            )
        )
    return tuple(plants)


PLANTS_V2: tuple[Plant, ...] = load_plants_v2()
