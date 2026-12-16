"""Focused unit tests for review_quality v2 planted defect modules."""

from __future__ import annotations

import ast
import json
import re

import rq_corpus
import rq_grade
import rq_plants_v2

_ALLOWED_DOMAINS = frozenset({"billing", "inventory", "webhooks", "permissions", "scheduling"})
_PATH_RE = re.compile(r"^services/([a-z]+)/([a-z][a-z0-9_]*)\.py$")
_GAMING_RE = re.compile(r"bug|vuln|plant|clean|filler|chunk_|helpers_", re.IGNORECASE)


def _symbol_names(tree: ast.AST) -> list[str]:
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.append(node.name)
        elif isinstance(node, ast.arg):
            names.append(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.append(node.id)
    return names


def test_plants_v2_count_unique_ids_and_domain_paths():
    plants = rq_plants_v2.PLANTS_V2
    assert len(plants) == 7
    assert len({p.kind for p in plants}) == 7
    assert len({p.path for p in plants}) == 7
    for plant in plants:
        match = _PATH_RE.match(plant.path)
        assert match is not None and match.group(1) in _ALLOWED_DOMAINS


def test_plants_v2_parse_length_functions_and_line_bounds():
    for plant in rq_plants_v2.PLANTS_V2:
        tree = ast.parse(plant.source)
        lines = plant.source.splitlines()
        assert 40 <= len(lines) <= 80, f"{plant.kind}: {len(lines)} lines"
        top_funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        assert len(top_funcs) >= 3, f"{plant.kind}: only {len(top_funcs)} functions"
        assert 10 <= plant.line <= len(lines) - 3, f"{plant.kind}: line {plant.line}/{len(lines)}"
        assert lines[plant.line - 1].strip()


def test_plants_v2_no_gaming_paths_or_symbols():
    for plant in rq_plants_v2.PLANTS_V2:
        assert not _GAMING_RE.search(plant.path), f"gaming path: {plant.path}"
        names = _symbol_names(ast.parse(plant.source))
        assert names and all(not _GAMING_RE.search(name) for name in names)


def test_plants_v2_strict_v2_grading_and_dummy_rejection():
    for plant in rq_plants_v2.PLANTS_V2:
        assert plant.keywords
        hit_finding = {
            "path": plant.path,
            "line": plant.line,
            "severity": "high",
            "message": f"Defect involving {plant.keywords[0]}",
        }
        hit = rq_grade.grade(
            json.dumps({"findings": [hit_finding]}),
            has_bug=True,
            path=plant.path,
            line=plant.line,
            keywords=plant.keywords,
            version="v2",
        )
        assert hit.caught and hit.false_positives == 0

        dummy_finding = {"path": plant.path, "line": 1, "severity": "low", "message": "review"}
        dummy = rq_grade.grade(
            json.dumps({"findings": [dummy_finding]}),
            has_bug=True,
            path=plant.path,
            line=plant.line,
            keywords=plant.keywords,
            version="v2",
        )
        assert not dummy.caught and dummy.false_positives == 0


def test_v1_corpus_digest_unchanged():
    digest = rq_corpus.corpus_digest(rq_corpus.build_corpus())
    assert digest.startswith("e392da75e320ec1b")


def test_plants_v2_data_files_exist_and_load_deterministically():
    data_dir = rq_plants_v2.PLANTS_V2_DATA_DIR
    corpus_path = rq_plants_v2.PLANTS_V2_CORPUS_PATH
    assert data_dir.parts[-4:] == ("suites", "review_quality", "data", "plants_v2")
    assert corpus_path == data_dir / "corpus.jsonl"
    assert corpus_path.is_file()
    assert not list(data_dir.glob("*.txt"))

    raw_lines = [line for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw_lines) == 7
    for raw_line in raw_lines:
        record = json.loads(raw_line)
        assert isinstance(record, dict)
        assert {"kind", "path", "line", "keywords", "source"} <= record.keys()
        assert isinstance(record["source"], str) and record["source"].strip()

    rq_plants_v2.load_plants_v2.cache_clear()
    reloaded = rq_plants_v2.load_plants_v2()
    assert reloaded == rq_plants_v2.PLANTS_V2
