"""Focused unit tests for review_quality v2 corpus scaffolding and clean variants."""

import ast
import random
import re

import pytest
import rq_corpus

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
