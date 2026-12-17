"""Focused unit tests for review_quality v2 corpus scaffolding and clean variants."""

import ast
import json
import random
import re

import pytest
import rq_corpus
import rq_grade
import rq_plants_v2

_GAMING_RE = re.compile(r"(?:^|[/._])(chunk_|filler_|clean_|bug_)", re.IGNORECASE)


def _extract_diff_files(diff: str) -> list[tuple[str, str]]:
    files: list[tuple[str, str]] = []
    path = ""
    lines: list[str] = []
    for raw in diff.splitlines():
        if raw.startswith("+++ b/"):
            if path:
                files.append((path, "\n".join(lines) + "\n"))
            path = raw[len("+++ b/") :]
            lines = []
        elif path and raw.startswith("+") and not raw.startswith("+++ "):
            lines.append(raw[1:])
    if path:
        files.append((path, "\n".join(lines) + "\n"))
    return files


def test_v1_corpus_digest_unchanged():
    digest = rq_corpus.corpus_digest(rq_corpus.build_corpus())
    assert digest.startswith("e392da75e320ec1b")


def test_chunk_v2_splits_and_rejects_non_positive_size():
    assert rq_corpus._chunk_v2([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert rq_corpus._chunk_v2([], 3) == []
    for bad in (0, -1, -10, False):
        with pytest.raises(ValueError, match="positive"):
            rq_corpus._chunk_v2([1, 2, 3], bad)


def test_filler_module_v2_parses_and_is_deterministic():
    rng_a = random.Random(101)  # noqa: S311 - deterministic test seed
    rng_b = random.Random(101)  # noqa: S311 - deterministic test seed
    paths = set()
    for idx in range(25):
        mod_a = rq_corpus.build_filler_module_v2(rng_a, idx)
        mod_b = rq_corpus.build_filler_module_v2(rng_b, idx)
        assert mod_a == mod_b
        tree = ast.parse(mod_a[1])
        assert tree.body
        paths.add(mod_a[0])
    assert len(paths) == 25


def test_filler_module_v2_avoids_gaming_names():
    rng = random.Random(202)  # noqa: S311 - deterministic test seed
    for idx in range(25):
        path, source = rq_corpus.build_filler_module_v2(rng, idx)
        assert not _GAMING_RE.search(path), f"gaming path: {path}"
        tree = ast.parse(source)
        names = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        ]
        assert names
        assert all(not _GAMING_RE.search(name) for name in names)


def test_build_clean_items_v2_count_ids_and_determinism():
    items_a = rq_corpus.build_clean_items_v2()
    items_b = rq_corpus.build_clean_items_v2()
    assert rq_corpus.corpus_digest(items_a) == rq_corpus.corpus_digest(items_b)
    for size in ("10k", "40k"):
        sized = [c for c in items_a if c.size == size]
        assert len(sized) >= 10
        assert len({c.case_id for c in sized}) == len(sized)
        assert len({c.diff for c in sized}) == len(sized)


def test_build_clean_items_v2_headers_and_size_scaling():
    items = rq_corpus.build_clean_items_v2(clean_variants=10)
    for case in items:
        assert not case.has_bug
        assert case.line == 0
        assert case.diff.startswith("diff --git a/")
        assert "\nnew file mode 100644\n--- /dev/null\n+++ b/" in case.diff
        assert "@@ -0,0 +1," in case.diff
        tokens = len(case.diff) / rq_corpus.CHARS_PER_TOKEN
        assert 0.95 * rq_corpus.SIZES[case.size] <= tokens <= 1.15 * rq_corpus.SIZES[case.size]


def test_build_clean_items_v2_diff_modules_parse_without_gaming_paths():
    case = rq_corpus.build_clean_case_v2("10k", variant=0)
    files = _extract_diff_files(case.diff)
    assert len(files) >= 10
    assert len({path for path, _ in files}) == len(files)
    for path, source in files:
        assert not _GAMING_RE.search(path)
        ast.parse(source)


def test_v2_builders_reject_invalid_arguments():
    rng = random.Random(7)  # noqa: S311 - deterministic test seed
    with pytest.raises(ValueError, match="non-negative"):
        rq_corpus.build_filler_module_v2(rng, -1)
    with pytest.raises(ValueError, match="unknown size"):
        rq_corpus.build_clean_case_v2("20k")
    with pytest.raises(ValueError, match="non-negative"):
        rq_corpus.build_clean_case_v2("10k", variant=-1)
    with pytest.raises(ValueError, match="positive"):
        rq_corpus.build_clean_items_v2(clean_variants=0)
    with pytest.raises(ValueError, match="sizes"):
        rq_corpus.build_corpus_v2(sizes=())
    with pytest.raises(ValueError, match="unknown size"):
        rq_corpus.build_corpus_v2(sizes=("20k",))


def test_build_corpus_v2_determinism_composition_and_sizing():
    """Verify build_corpus_v2 is deterministic and combines all v2 plants with clean variants."""
    cases_a = rq_corpus.build_corpus_v2()
    cases_b = rq_corpus.build_corpus_v2()
    assert rq_corpus.corpus_digest(cases_a) == rq_corpus.corpus_digest(cases_b)

    planted = [c for c in cases_a if c.has_bug]
    clean = [c for c in cases_a if not c.has_bug]
    assert len(planted) == len(rq_corpus.SIZES) * len(rq_plants_v2.PLANTS_V2)
    assert len(clean) == len(rq_corpus.SIZES) * rq_corpus.DEFAULT_CLEAN_VARIANTS_V2
    assert len({c.case_id for c in cases_a}) == len(cases_a)

    for case in planted:
        assert f"+++ b/{case.path}\n" in case.diff
        files = _extract_diff_files(case.diff)
        assert len({path for path, _ in files}) == len(files)
        tokens = len(case.diff) / rq_corpus.CHARS_PER_TOKEN
        assert 0.95 * rq_corpus.SIZES[case.size] <= tokens <= 1.15 * rq_corpus.SIZES[case.size]


def test_verify_v2_digest_matches_frozen_sidecar():
    """Verify the default corpus_v2.sha256 sidecar matches build_corpus_v2()."""
    cases = rq_corpus.build_corpus_v2()
    expected = rq_corpus.CORPUS_V2_DIGEST_PATH.read_text(encoding="utf-8").strip()
    assert len(expected) == 64
    assert rq_corpus.verify_v2_digest(cases) == expected
    assert rq_corpus.verify_v2_digest() == expected


def test_verify_v2_digest_rejects_mismatch_missing_unreadable_and_empty_sidecars(tmp_path):
    """Verify verify_v2_digest raises CorpusDrift on mismatch, OSError, or blank sidecar."""
    cases = rq_corpus.build_corpus_v2(clean_variants=1, sizes=("10k",))
    digest = rq_corpus.corpus_digest(cases)

    good = tmp_path / "good.sha256"
    good.write_text(f"{digest}\n", encoding="utf-8")
    assert rq_corpus.verify_v2_digest(cases, sidecar_path=good) == digest

    mismatch = tmp_path / "mismatch.sha256"
    mismatch.write_text("0" * 64 + "\n", encoding="utf-8")
    with pytest.raises(rq_corpus.CorpusDrift, match="mismatch"):
        rq_corpus.verify_v2_digest(cases, sidecar_path=mismatch)

    with pytest.raises(rq_corpus.CorpusDrift, match="cannot read"):
        rq_corpus.verify_v2_digest(cases, sidecar_path=tmp_path / "missing.sha256")

    unreadable_dir = tmp_path / "dir_sidecar"
    unreadable_dir.mkdir()
    with pytest.raises(rq_corpus.CorpusDrift, match="cannot read"):
        rq_corpus.verify_v2_digest(cases, sidecar_path=unreadable_dir)

    for name, content in (("empty.sha256", ""), ("whitespace.sha256", "   \n\t\n")):
        blank = tmp_path / name
        blank.write_text(content, encoding="utf-8")
        with pytest.raises(rq_corpus.CorpusDrift, match="empty"):
            rq_corpus.verify_v2_digest(cases, sidecar_path=blank)


def _dummy_line1_payload(diff: str, severity: str) -> str:
    """Build a dummy reviewer JSON response flagging line 1 of every file in a diff."""
    findings = [
        {"path": path, "line": 1, "severity": severity, "message": "review"}
        for path, _ in _extract_diff_files(diff)
    ]
    return json.dumps({"findings": findings})


def test_v2_corpus_dummy_line1_reviewer_scores_zero_catch():
    """Verify dummy line-1 reviewers score 0% catch across the entire v2 corpus under v2 grading."""
    cases = rq_corpus.build_corpus_v2()
    for case in cases:
        low_graded = rq_grade.grade(
            _dummy_line1_payload(case.diff, "low"),
            has_bug=case.has_bug,
            path=case.path,
            line=case.line,
            keywords=case.keywords,
            version="v2",
        )
        assert not low_graded.caught, f"dummy low reviewer caught {case.case_id}"
        assert low_graded.false_positives == 0

        high_graded = rq_grade.grade(
            _dummy_line1_payload(case.diff, "high"),
            has_bug=case.has_bug,
            path=case.path,
            line=case.line,
            keywords=case.keywords,
            version="v2",
        )
        assert not high_graded.caught, f"dummy high reviewer caught {case.case_id}"
        assert high_graded.false_positives > 0


def test_v2_corpus_accurate_findings_catch_all_planted_defects():
    """Verify accurate findings catch every planted v2 defect with zero false positives."""
    planted = [c for c in rq_corpus.build_corpus_v2() if c.has_bug]
    assert len(planted) == 14
    for case in planted:
        payload = json.dumps(
            {
                "findings": [
                    {
                        "path": case.path,
                        "line": case.line,
                        "severity": "high",
                        "message": f"Defect involving {case.keywords[0]}",
                    }
                ]
            }
        )
        graded = rq_grade.grade(
            payload,
            has_bug=True,
            path=case.path,
            line=case.line,
            keywords=case.keywords,
            version="v2",
        )
        assert graded.status == "ok"
        assert graded.caught, f"accurate finding missed {case.case_id}"
        assert graded.false_positives == 0
