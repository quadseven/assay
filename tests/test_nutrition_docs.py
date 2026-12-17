"""Regression guard keeping nutrition suite docs aligned with runtime code.

Uses only Python stdlib (`ast`, `pathlib`, `re`) so it runs without optional
or third-party runtime dependencies.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUTRITION_README = ROOT / "suites" / "nutrition" / "README.md"
RAG_RUNNER = ROOT / "suites" / "nutrition" / "nutribench_runner_rag.py"


def _extract_table_row(markdown: str, module_name: str) -> str:
    pattern = re.compile(rf"^\|\s*`{re.escape(module_name)}`\s*\|.*$", re.MULTILINE)
    match = pattern.search(markdown)
    assert match is not None, f"Missing Arms table row for `{module_name}` in suites/nutrition/README.md"
    return match.group(0)


def _extract_section(markdown: str, heading: str) -> str:
    pattern = re.compile(rf"^##\s+{re.escape(heading)}\s*$", re.MULTILINE)
    match = pattern.search(markdown)
    assert match is not None, f"Missing `## {heading}` section in suites/nutrition/README.md"
    rest = markdown[match.end() :]
    next_heading = re.search(r"^##\s+", rest, re.MULTILINE)
    return rest[: next_heading.start()] if next_heading is not None else rest


def test_nutrition_readme_documents_off_parquet_sqlite_fts5_sidecar() -> None:
    readme = NUTRITION_README.read_text(encoding="utf-8")
    row = _extract_table_row(readme, "off_parquet.py")
    low = row.lower()

    assert "sqlite" in low, f"off_parquet.py Arms row must mention SQLite sidecar: {row!r}"
    assert "fts5" in low, f"off_parquet.py Arms row must mention FTS5: {row!r}"
    assert "trigram" in low, f"off_parquet.py Arms row must mention trigram index: {row!r}"
    assert "sidecar" in low, f"off_parquet.py Arms row must mention sidecar index: {row!r}"
    assert "lazily" in low or "lazy" in low, (
        f"off_parquet.py Arms row must mention lazy sidecar build: {row!r}"
    )


def test_nutrition_readme_documents_core_retry_and_transport_error_helpers() -> None:
    readme = NUTRITION_README.read_text(encoding="utf-8")
    row = _extract_table_row(readme, "nutribench_core.py")

    assert "RetryPolicy" in row, f"nutribench_core.py Arms row must mention RetryPolicy: {row!r}"
    assert "run_with_retry" in row, f"nutribench_core.py Arms row must mention run_with_retry: {row!r}"
    assert "transport-error" in row.lower() or "transport error" in row.lower(), (
        f"nutribench_core.py Arms row must mention transport-error helpers: {row!r}"
    )


def test_nutrition_readme_method_documents_transport_errors_and_http_retries() -> None:
    readme = NUTRITION_README.read_text(encoding="utf-8")
    method = _extract_section(readme, "Method")
    low = method.lower()

    assert "transport errors: n" in low, "Method section must document `transport errors: N`"
    assert "denominator" in low and "latenc" in low, (
        "Method section must explain exclusion of transport errors from denominators and latencies"
    )
    assert "non-zero exit" in low, "Method section must document non-zero exit on transport errors"
    assert "exponential backoff" in low, "Method section must document bounded exponential backoff"
    assert "429" in method and "5xx" in low, "Method section must document retries on HTTP 429 and 5xx faults"


def test_rag_runner_docstring_describes_chunked_batch_sidecar_retrieval() -> None:
    tree = ast.parse(RAG_RUNNER.read_text(encoding="utf-8"), filename=str(RAG_RUNNER))
    doc = ast.get_docstring(tree)
    assert doc is not None, "suites/nutrition/nutribench_runner_rag.py must have a module docstring"
    low = doc.lower()

    assert "up front" in low or "upfront" in low, (
        "RAG runner docstring must describe upfront keyword extraction"
    )
    assert "deduplicat" in low, "RAG runner docstring must describe keyword deduplication"
    assert "off_parquet.search_many" in doc, (
        "RAG runner docstring must reference `off_parquet.search_many` batch retrieval"
    )
    assert "BATCH_KEYWORD_CHUNK_SIZE" in doc and "512" in doc, (
        "RAG runner docstring must document `BATCH_KEYWORD_CHUNK_SIZE = 512`"
    )
    assert "sqlite" in low and "fts5" in low and "sidecar" in low, (
        "RAG runner docstring must describe retrieval over the SQLite FTS5 sidecar"
    )
    assert "search the off parquet" not in low, (
        "RAG runner docstring must not describe stale per-row parquet scans"
    )
