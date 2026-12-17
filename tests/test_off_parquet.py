"""Tests for Open Food Facts parquet lookup caching."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import off_parquet
import pytest


def _write_sample_parquet(path: Path, extra_item: tuple[str, float] | None = None) -> None:
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            """
            CREATE TABLE items (
                product_name STRUCT(lang VARCHAR, text VARCHAR)[],
                brands VARCHAR,
                code VARCHAR,
                nutriments STRUCT(name VARCHAR, "100g" DOUBLE)[]
            )
            """
        )
        records = [
            (
                [{"lang": "en", "text": "Grilled Chicken Breast"}],
                "Acme",
                "1001",
                [
                    {"name": "energy-kcal", "100g": 165.0},
                    {"name": "proteins", "100g": 31.0},
                    {"name": "carbohydrates", "100g": 0.0},
                    {"name": "fat", "100g": 3.6},
                ],
            ),
            (
                [{"lang": "en", "text": "Brown Rice"}],
                "GrainCo",
                "1002",
                [
                    {"name": "energy-kcal", "100g": 123.0},
                    {"name": "proteins", "100g": 2.7},
                    {"name": "carbohydrates", "100g": 25.6},
                    {"name": "fat", "100g": 1.0},
                ],
            ),
        ]
        if extra_item is not None:
            title, kcal = extra_item
            records.append(
                (
                    [{"lang": "en", "text": title}],
                    "ExtraBrand",
                    "1003",
                    [
                        {"name": "energy-kcal", "100g": kcal},
                        {"name": "proteins", "100g": 10.0},
                        {"name": "carbohydrates", "100g": 5.0},
                        {"name": "fat", "100g": 2.0},
                    ],
                )
            )
        con.executemany("INSERT INTO items VALUES (?, ?, ?, ?)", records)
        con.table("items").write_parquet(str(path))
    finally:
        con.close()


class _CountingConnection:
    def __init__(self, real_con: duckdb.DuckDBPyConnection) -> None:
        self._real_con = real_con
        self.execute_count = 0

    def execute(self, sql: str, params=None):
        self.execute_count += 1
        return self._real_con.execute(sql, params)


@pytest.fixture(autouse=True)
def _reset_cache():
    off_parquet.clear_search_cache()
    off_parquet._close_thread_connection()
    yield
    off_parquet.clear_search_cache()
    off_parquet._close_thread_connection()


def test_repeated_parquet_lookup_hits_cache_and_normalizes_case(monkeypatch, tmp_path):
    parquet_file = tmp_path / "food.parquet"
    _write_sample_parquet(parquet_file)

    real_con = duckdb.connect(":memory:")
    counting_con = _CountingConnection(real_con)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.setattr(off_parquet, "_connection", lambda: counting_con)

    try:
        first = off_parquet.search("chicken", k=5)
        second = off_parquet.search("Chicken", k=5)
        third = off_parquet.search("  CHICKEN  ", k=5)

        assert len(first) == 1
        assert first[0].name == "Grilled Chicken Breast"
        assert second == first
        assert third == first
        assert counting_con.execute_count == 1
        info = off_parquet.search_cache_info()
        assert info.hits == 2
        assert info.misses == 1
    finally:
        real_con.close()


def test_returned_list_mutation_does_not_corrupt_cache(monkeypatch, tmp_path):
    parquet_file = tmp_path / "food.parquet"
    _write_sample_parquet(parquet_file)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)

    first = off_parquet.search("rice", k=5)
    assert len(first) == 1
    first.clear()

    second = off_parquet.search("rice", k=5)
    assert len(second) == 1
    assert second[0].name == "Brown Rice"


def test_cache_keys_on_k_and_parquet_path_and_supports_clear(monkeypatch, tmp_path):
    parquet_a = tmp_path / "a.parquet"
    parquet_b = tmp_path / "b.parquet"
    _write_sample_parquet(parquet_a)
    _write_sample_parquet(parquet_b, extra_item=("Roast Chicken Thigh", 210.0))

    real_con = duckdb.connect(":memory:")
    counting_con = _CountingConnection(real_con)
    monkeypatch.setattr(off_parquet, "_connection", lambda: counting_con)

    sqlite_queries = 0
    orig_query = off_parquet._query_sqlite

    def _counting_query(con, q, k):
        nonlocal sqlite_queries
        sqlite_queries += 1
        return orig_query(con, q, k)

    monkeypatch.setattr(off_parquet, "_query_sqlite", _counting_query)

    try:
        monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_a)
        res_a_k5 = off_parquet.search("chicken", k=5)
        res_a_k10 = off_parquet.search("chicken", k=10)
        assert len(res_a_k5) == 1
        assert len(res_a_k10) == 1
        assert counting_con.execute_count == 1
        assert sqlite_queries == 2

        monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_b)
        res_b = off_parquet.search("chicken", k=5)
        assert len(res_b) == 2
        assert counting_con.execute_count == 2
        assert sqlite_queries == 3

        off_parquet.clear_search_cache()
        off_parquet.search("chicken", k=5)
        assert counting_con.execute_count == 2
        assert sqlite_queries == 4
    finally:
        real_con.close()


def test_concurrent_cache_misses_use_isolated_per_thread_connections(monkeypatch, tmp_path):
    """Concurrent cache misses run in parallel on isolated per-thread SQLite connections."""
    parquet_file = tmp_path / "rich.parquet"
    _write_rich_parquet(parquet_file)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    # Pre-build sidecar so all threads exercise the read path concurrently.
    assert len(off_parquet.search("broccoli", k=3)) == 1
    off_parquet.clear_search_cache()

    num_threads = 6
    barrier = threading.Barrier(num_threads)
    active, peak, guard = [0], [0], threading.Lock()
    conn_ids: set[int] = set()
    orig_query = off_parquet._query_sqlite

    def _tracked_query(con, q, k):
        with guard:
            conn_ids.add(id(con))
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        barrier.wait(timeout=5)
        try:
            return orig_query(con, q, k)
        finally:
            with guard:
                active[0] -= 1

    monkeypatch.setattr(off_parquet, "_query_sqlite", _tracked_query)
    queries = ["broccoli", "brown sugar", "carrots", "chicken", "garden peas", "sweet corn"]

    def _worker(q: str) -> tuple[str, list]:
        try:
            return q, off_parquet.search(q, k=3)
        finally:
            off_parquet._close_thread_connection()

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        futures = [pool.submit(_worker, q) for q in queries]
        results = dict(f.result(timeout=15) for f in futures)

    assert peak[0] == num_threads
    assert len(conn_ids) == num_threads
    assert all(len(results[q]) == 1 for q in queries)


def _write_rich_parquet(path: Path) -> None:
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            """
            CREATE TABLE items (
                product_name STRUCT(lang VARCHAR, text VARCHAR)[],
                brands VARCHAR,
                code VARCHAR,
                nutriments STRUCT(name VARCHAR, "100g" DOUBLE)[]
            )
            """
        )
        records = [
            # Multi-language: English is in slot 2 (not slot 1)
            (
                [
                    {"lang": "fr", "text": "Sucre Brun Bio"},
                    {"lang": "en", "text": "Organic Brown Sugar"},
                ],
                "SweetCo",
                "2001",
                [
                    {"name": "energy-kcal", "100g": 380.0},
                    {"name": "proteins", "100g": 0.1},
                    {"name": "carbohydrates", "100g": 98.0},
                    {"name": "fat", "100g": 0.0},
                ],
            ),
            # Empty brand -> defaults to " -- "
            (
                [{"lang": "en", "text": "Fresh Broccoli Florets"}],
                "",
                "2002",
                [
                    {"name": "energy-kcal", "100g": 34.0},
                    {"name": "proteins", "100g": 2.8},
                    {"name": "carbohydrates", "100g": 6.6},
                    {"name": "fat", "100g": 0.4},
                ],
            ),
            # NULL nutriments -> must be excluded
            (
                [{"lang": "en", "text": "Broccoli No Nutrients"}],
                "NoNutr",
                "2003",
                None,
            ),
            # Zero kcal -> must be excluded
            (
                [{"lang": "en", "text": "Zero Cal Carrots"}],
                "DietCo",
                "2004",
                [
                    {"name": "energy-kcal", "100g": 0.0},
                    {"name": "proteins", "100g": 0.0},
                ],
            ),
            (
                [{"lang": "en", "text": "Baby Carrots"}],
                "FarmCo",
                "2005",
                [
                    {"name": "energy-kcal", "100g": 41.0},
                    {"name": "proteins", "100g": 0.9},
                    {"name": "carbohydrates", "100g": 9.6},
                    {"name": "fat", "100g": 0.2},
                ],
            ),
            # Shared barcode across two keywords (e.g. "chicken" and "rice")
            (
                [{"lang": "en", "text": "Chicken Rice Bowl"}],
                "BowlCo",
                "2006",
                [
                    {"name": "energy-kcal", "100g": 180.0},
                    {"name": "proteins", "100g": 15.0},
                    {"name": "carbohydrates", "100g": 20.0},
                    {"name": "fat", "100g": 4.0},
                ],
            ),
            (
                [{"lang": "en", "text": "Garden Peas"}],
                "GreenCo",
                "2007",
                [
                    {"name": "energy-kcal", "100g": 81.0},
                    {"name": "proteins", "100g": 5.4},
                    {"name": "carbohydrates", "100g": 14.5},
                    {"name": "fat", "100g": 0.4},
                ],
            ),
            (
                [{"lang": "en", "text": "Sweet Corn Kernels"}],
                "CornCo",
                "2008",
                [
                    {"name": "energy-kcal", "100g": 86.0},
                    {"name": "proteins", "100g": 3.3},
                    {"name": "carbohydrates", "100g": 19.0},
                    {"name": "fat", "100g": 1.4},
                ],
            ),
        ]
        con.executemany("INSERT INTO items VALUES (?, ?, ?, ?)", records)
        con.table("items").write_parquet(str(path))
    finally:
        con.close()


def test_retrieve_for_row_batches_five_uncached_keywords_in_one_execute(monkeypatch, tmp_path):
    import nutribench_runner_rag

    parquet_file = tmp_path / "food.parquet"
    _write_rich_parquet(parquet_file)

    real_con = duckdb.connect(":memory:")
    counting_con = _CountingConnection(real_con)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.setattr(off_parquet, "_connection", lambda: counting_con)

    meal = "For lunch I had 100g broccoli, 20g brown sugar, 50g carrots, 80g garden peas, and 40g sweet corn."
    keywords = nutribench_runner_rag.extract_food_keywords(meal)
    assert len(keywords) == 5

    try:
        candidates, used_keywords = nutribench_runner_rag.retrieve_for_row(meal)
        assert used_keywords == keywords
        assert counting_con.execute_count == 1
        assert len(candidates) >= 1
        # Barcodes are unique and non-empty
        barcodes = [p.barcode for p in candidates]
        assert len(barcodes) == len(set(barcodes))
        assert all(barcodes)

        # Second call for the same meal hits the cache completely (0 additional executes)
        candidates_again, _ = nutribench_runner_rag.retrieve_for_row(meal)
        assert candidates_again == candidates
        assert counting_con.execute_count == 1
    finally:
        real_con.close()


def test_search_many_missing_file_optional_env_and_equivalence(monkeypatch, tmp_path):
    missing_path = tmp_path / "does_not_exist.parquet"
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", missing_path)
    monkeypatch.delenv("OFF_PARQUET_OPTIONAL", raising=False)

    with pytest.raises(FileNotFoundError):
        off_parquet.search_many(["chicken", "rice"], k=5)

    monkeypatch.setenv("OFF_PARQUET_OPTIONAL", "1")
    optional_res = off_parquet.search_many(["Chicken", "  RICE  ", ""], k=5)
    assert optional_res == {"chicken": [], "rice": []}

    # Equivalence with sequential search on rich fixture (multi-lang, NULL nutriments, 0 kcal, empty brand)
    parquet_file = tmp_path / "rich.parquet"
    _write_rich_parquet(parquet_file)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.delenv("OFF_PARQUET_OPTIONAL", raising=False)

    queries = ["Brown Sugar", "BROCCOLI", "carrots", "chicken", "nonexistent", "lang"]
    off_parquet.clear_search_cache()
    sequential = {q.strip().lower(): off_parquet.search(q, k=4) for q in queries}

    off_parquet.clear_search_cache()
    batched = off_parquet.search_many(queries, k=4)

    assert batched == sequential
    # Multi-language slot 2 English match worked
    assert len(batched["brown sugar"]) == 1
    assert batched["brown sugar"][0].name == "Organic Brown Sugar"
    # Empty brand defaulted to " -- "
    assert batched["broccoli"][0].brand == " -- "
    # Struct field key "lang" must NOT match product_name struct wrapper
    assert batched["lang"] == []
    # Mutating returned lists does not corrupt cache
    batched["brown sugar"].clear()
    assert len(off_parquet.search("brown sugar", k=4)) == 1


def test_search_many_uses_cache_for_partial_hits(monkeypatch, tmp_path):
    parquet_file = tmp_path / "rich.parquet"
    _write_rich_parquet(parquet_file)

    real_con = duckdb.connect(":memory:")
    counting_con = _CountingConnection(real_con)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.setattr(off_parquet, "_connection", lambda: counting_con)

    sqlite_queries = 0
    orig_query = off_parquet._query_sqlite

    def _counting_query(con, q, k):
        nonlocal sqlite_queries
        sqlite_queries += 1
        return orig_query(con, q, k)

    monkeypatch.setattr(off_parquet, "_query_sqlite", _counting_query)

    try:
        # Warm one keyword via search (builds sidecar once + 1 SQLite lookup)
        single = off_parquet.search("broccoli", k=4)
        assert counting_con.execute_count == 1
        assert sqlite_queries == 1

        # Batch with 1 cached + 2 uncached -> 0 DuckDB rebuilds, 2 SQLite lookups
        batch = off_parquet.search_many(["BROCCOLI", "carrots", "garden peas"], k=4)
        assert counting_con.execute_count == 1
        assert sqlite_queries == 3
        assert batch["broccoli"] == single
        assert len(batch["carrots"]) == 1
        assert len(batch["garden peas"]) == 1

        # Subsequent single search for newly cached keyword hits cache
        assert off_parquet.search("carrots", k=4) == batch["carrots"]
        assert sqlite_queries == 3
    finally:
        real_con.close()


def test_concurrent_search_many_uses_isolated_per_thread_connections(monkeypatch, tmp_path):
    parquet_file = tmp_path / "rich.parquet"
    _write_rich_parquet(parquet_file)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    assert len(off_parquet.search("broccoli", k=3)) == 1
    off_parquet.clear_search_cache()

    batches = [
        ["broccoli", "carrots"],
        ["brown sugar", "chicken"],
        ["garden peas", "sweet corn"],
        ["rice", "sugar"],
    ]
    barrier = threading.Barrier(len(batches))
    active, peak, guard = [0], [0], threading.Lock()
    conn_ids: set[int] = set()
    orig_query = off_parquet._query_sqlite

    def _tracked_query(con, q, k):
        with guard:
            first_for_thread = id(con) not in conn_ids
            conn_ids.add(id(con))
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        if first_for_thread:
            barrier.wait(timeout=5)
        try:
            return orig_query(con, q, k)
        finally:
            with guard:
                active[0] -= 1

    monkeypatch.setattr(off_parquet, "_query_sqlite", _tracked_query)

    def _worker(qs: list[str]) -> dict[str, list]:
        try:
            return off_parquet.search_many(qs, k=3)
        finally:
            off_parquet._close_thread_connection()

    with ThreadPoolExecutor(max_workers=len(batches)) as pool:
        futures = [pool.submit(_worker, b) for b in batches]
        outputs = [f.result(timeout=15) for f in futures]

    assert (peak[0], len(conn_ids), len(outputs)) == (len(batches), len(batches), len(batches))
    assert all(v for out in outputs for v in out.values())


def test_search_many_matches_sequential_search_with_regex_metacharacters(monkeypatch, tmp_path):
    parquet_file = tmp_path / "meta.parquet"
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            """
            CREATE TABLE items (
                product_name STRUCT(lang VARCHAR, text VARCHAR)[],
                brands VARCHAR,
                code VARCHAR,
                nutriments STRUCT(name VARCHAR, "100g" DOUBLE)[]
            )
            """
        )
        nutr = [
            {"name": "energy-kcal", "100g": 150.0},
            {"name": "proteins", "100g": 5.0},
            {"name": "carbohydrates", "100g": 20.0},
            {"name": "fat", "100g": 2.0},
        ]
        records = [
            ([{"lang": "en", "text": "Sugar (Brown) Raw"}], "SweetCo", "3001", nutr),
            ([{"lang": "en", "text": "Sugar Brown Plain"}], "SweetCo", "3002", nutr),
            ([{"lang": "en", "text": "Chicken+Drumstick Pack"}], "FarmCo", "3003", nutr),
            ([{"lang": "en", "text": "Chicken Drumstick Plain"}], "FarmCo", "3004", nutr),
            ([{"lang": "en", "text": "Oat|Barley Mix"}], "GrainCo", "3005", nutr),
            ([{"lang": "en", "text": "Oat Cereal"}], "GrainCo", "3006", nutr),
            ([{"lang": "en", "text": "100% Pure A.B* Juice"}], "JuiceCo", "3007", nutr),
            ([{"lang": "en", "text": "100% Pure AxB Juice"}], "JuiceCo", "3008", nutr),
            ([{"lang": "en", "text": r"Trail\Mix \d Pack"}], "TrailCo", "3009", nutr),
            ([{"lang": "en", "text": "TrailMix 5 Pack"}], "TrailCo", "3010", nutr),
            ([{"lang": "en", "text": "Cheese [Aged] Block"}], "DairyCo", "3011", nutr),
            ([{"lang": "en", "text": "Cheese a Block"}], "DairyCo", "3012", nutr),
            ([{"lang": "en", "text": "Tea {2,3} Steep"}], "TeaCo", "3013", nutr),
            ([{"lang": "en", "text": "Tea  Steep"}], "TeaCo", "3014", nutr),
            ([{"lang": "en", "text": "Prefix ^Apple$ Suffix"}], "FruitCo", "3015", nutr),
            ([{"lang": "en", "text": "Apple"}], "FruitCo", "3016", nutr),
            ([{"lang": "en", "text": "Why? Sauce"}], "SauceCo", "3017", nutr),
            ([{"lang": "en", "text": "Wh Sauce"}], "SauceCo", "3018", nutr),
        ]
        con.executemany("INSERT INTO items VALUES (?, ?, ?, ?)", records)
        con.table("items").write_parquet(str(parquet_file))
    finally:
        con.close()

    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    queries = [
        "sugar (brown)",
        "chicken+drumstick",
        "oat|barley",
        "a.b*",
        r"trail\mix \d",
        "cheese [aged]",
        "tea {2,3}",
        "^apple$",
        "why?",
    ]

    off_parquet.clear_search_cache()
    sequential = {q: off_parquet.search(q, k=5) for q in queries}

    off_parquet.clear_search_cache()
    batched = off_parquet.search_many(queries, k=5)

    assert batched == sequential
    expected_barcodes = {
        "sugar (brown)": ["3001"],
        "chicken+drumstick": ["3003"],
        "oat|barley": ["3005"],
        "a.b*": ["3007"],
        r"trail\mix \d": ["3009"],
        "cheese [aged]": ["3011"],
        "tea {2,3}": ["3013"],
        "^apple$": ["3015"],
        "why?": ["3017"],
    }
    got_barcodes = {q: [p.barcode for p in batched[q]] for q in queries}
    assert got_barcodes == expected_barcodes


def test_missing_parquet_error_message_and_optional_fallback(monkeypatch, tmp_path):
    missing_path = tmp_path / "missing_food.parquet"
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", missing_path)
    monkeypatch.delenv("OFF_PARQUET_OPTIONAL", raising=False)

    with pytest.raises(FileNotFoundError) as exc_info:
        off_parquet.search("chicken", k=5)

    message = str(exc_info.value)
    assert str(missing_path) in message
    assert "openfoodfacts/product-database" in message
    assert "OFF_PARQUET_PATH" in message
    assert "suites/nutrition/README.md" in message
    assert "OFF_PARQUET_OPTIONAL=1" in message
    assert "data/README.md" not in message

    monkeypatch.setenv("OFF_PARQUET_OPTIONAL", "1")
    assert off_parquet.search("chicken", k=5) == []


def test_nutrition_readme_has_no_stale_setup_references():
    readme = (Path(__file__).resolve().parent.parent / "suites" / "nutrition" / "README.md").read_text(
        encoding="utf-8"
    )
    assert "data/README.md" not in readme
    assert "OFF_USE_API" not in readme
    assert "assay[llmobs]" not in readme

    assert "dongx1997/NutriBench" in readme
    assert "suites/nutrition/data/nutribench/" in readme
    assert "openfoodfacts/product-database" in readme
    assert "suites/nutrition/data/food.parquet" in readme
    assert "OFF_PARQUET_PATH" in readme
    assert "uv sync --extra llmobs" in readme
    assert "uv run --extra llmobs" in readme


def _write_custom_parquet(path: Path, records: list[tuple]) -> None:
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            """
            CREATE TABLE items (
                product_name STRUCT(lang VARCHAR, text VARCHAR)[],
                brands VARCHAR,
                code VARCHAR,
                nutriments STRUCT(name VARCHAR, "100g" DOUBLE)[]
            )
            """
        )
        con.executemany("INSERT INTO items VALUES (?, ?, ?, ?)", records)
        con.table("items").write_parquet(str(path))
    finally:
        con.close()


def test_search_and_search_many_order_deterministically_regardless_of_row_order(monkeypatch, tmp_path):
    nutr = [
        {"name": "energy-kcal", "100g": 150.0},
        {"name": "proteins", "100g": 12.0},
        {"name": "carbohydrates", "100g": 10.0},
        {"name": "fat", "100g": 5.0},
    ]
    # Include distinct codes, tied codes with different names, tied codes+names
    # with different brands, and NULL code to exercise full tie-breaking.
    records = [
        ([{"lang": "en", "text": "Chicken Zeta"}], "BrandZ", "2002", nutr),
        ([{"lang": "en", "text": "Chicken Beta"}], "BrandB", "1001", nutr),
        ([{"lang": "en", "text": "Chicken Alpha"}], "BrandC", "1001", nutr),
        ([{"lang": "en", "text": "Chicken Alpha"}], "BrandA", "1001", nutr),
        ([{"lang": "en", "text": "Chicken NullCode"}], "BrandN", None, nutr),
        ([{"lang": "en", "text": "Chicken Gamma"}], "BrandG", "1002", nutr),
        ([{"lang": "en", "text": "Rice Bowl B"}], "GrainB", "3002", nutr),
        ([{"lang": "en", "text": "Rice Bowl A"}], "GrainA", "3001", nutr),
    ]
    forward_parquet = tmp_path / "forward.parquet"
    reversed_parquet = tmp_path / "reversed.parquet"
    _write_custom_parquet(forward_parquet, records)
    _write_custom_parquet(reversed_parquet, list(reversed(records)))

    expected_all_chicken = [
        ("1001", "Chicken Alpha", "BrandA"),
        ("1001", "Chicken Alpha", "BrandC"),
        ("1001", "Chicken Beta", "BrandB"),
        ("1002", "Chicken Gamma", "BrandG"),
        ("2002", "Chicken Zeta", "BrandZ"),
        ("", "Chicken NullCode", "BrandN"),
    ]

    for k in (2, 10):
        monkeypatch.setattr(off_parquet, "PARQUET_PATH", forward_parquet)
        off_parquet.clear_search_cache()
        fwd_single = off_parquet.search("chicken", k=k)
        off_parquet.clear_search_cache()
        fwd_batch = off_parquet.search_many(["chicken", "rice"], k=k)

        monkeypatch.setattr(off_parquet, "PARQUET_PATH", reversed_parquet)
        off_parquet.clear_search_cache()
        rev_single = off_parquet.search("chicken", k=k)
        off_parquet.clear_search_cache()
        rev_batch = off_parquet.search_many(["chicken", "rice"], k=k)

        assert fwd_single == rev_single
        assert fwd_batch == rev_batch
        assert fwd_batch["chicken"] == fwd_single
        assert [(p.barcode, p.name, p.brand) for p in fwd_single] == expected_all_chicken[:k]
        assert [p.barcode for p in fwd_batch["rice"]] == ["3001", "3002"][:k]


def test_parameterized_queries_handle_sql_special_chars_in_path_and_query(monkeypatch, tmp_path):
    nutr = [
        {"name": "energy-kcal", "100g": 220.0},
        {"name": "proteins", "100g": 18.0},
        {"name": "carbohydrates", "100g": 12.0},
        {"name": "fat", "100g": 8.0},
    ]
    records = [
        ([{"lang": "en", "text": "Chef's Roasted Chicken"}], "Kitchen's Best", "5001", nutr),
        ([{"lang": "en", "text": "Chef's Wild Rice"}], "Grain's Co", "5002", nutr),
    ]
    special_path = tmp_path / "food's_sample'; DROP TABLE items;--.parquet"
    _write_custom_parquet(special_path, records)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", special_path)

    single = off_parquet.search("chef's roasted", k=5)
    assert [p.barcode for p in single] == ["5001"]
    assert single[0].name == "Chef's Roasted Chicken"

    off_parquet.clear_search_cache()
    batched = off_parquet.search_many(["chef's roasted", "chef's wild"], k=5)
    assert [p.barcode for p in batched["chef's roasted"]] == ["5001"]
    assert [p.barcode for p in batched["chef's wild"]] == ["5002"]


def test_retrieve_for_rows_batches_frozen_nutribench_csv_in_one_scan(monkeypatch, tmp_path):
    import csv

    import nutribench_runner_rag

    csv_path = Path(__file__).resolve().parent.parent / "suites" / "nutrition" / "eval_prompts_nutribench.csv"
    with csv_path.open(encoding="utf-8", newline="") as f:
        descriptions = [row["meal_description"] for row in csv.DictReader(f)]
    assert len(descriptions) == 30

    parquet_file = tmp_path / "rich.parquet"
    _write_rich_parquet(parquet_file)

    real_con = duckdb.connect(":memory:")
    counting_con = _CountingConnection(real_con)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.setattr(off_parquet, "_connection", lambda: counting_con)

    try:
        off_parquet.clear_search_cache()
        per_row = [nutribench_runner_rag.retrieve_for_row(desc) for desc in descriptions]
        # Sidecar is built once by DuckDB and reused for all 30 rows.
        assert counting_con.execute_count == 1

        off_parquet.clear_search_cache()
        batched = nutribench_runner_rag.retrieve_for_rows(descriptions)

        assert counting_con.execute_count == 1
        assert batched == per_row
        assert any(candidates for candidates, _ in batched)
    finally:
        real_con.close()


def test_main_uses_upfront_cross_row_batching(monkeypatch, tmp_path):
    import sys

    import nutribench_runner_rag

    parquet_file = tmp_path / "rich.parquet"
    _write_rich_parquet(parquet_file)

    real_con = duckdb.connect(":memory:")
    counting_con = _CountingConnection(real_con)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.setattr(off_parquet, "_connection", lambda: counting_con)

    rows = [
        {
            "meal_description": "100g fresh broccoli and 20g brown sugar",
            "energy": 110.0,
            "protein": 3.0,
            "carb": 26.0,
            "fat": 0.4,
        },
        {
            "meal_description": "80g baby carrots and 50g garden peas",
            "energy": 73.0,
            "protein": 3.4,
            "carb": 14.9,
            "fat": 0.4,
        },
        {
            "meal_description": "120g chicken rice bowl with sweet corn",
            "energy": 250.0,
            "protein": 18.0,
            "carb": 30.0,
            "fat": 5.0,
        },
    ]
    seen_calls: list[tuple[str, list[str]]] = []

    def _fake_generate(*, model: str, meal_description: str, candidates):
        seen_calls.append((meal_description, [p.barcode for p in candidates]))
        return {"energy": 100.0, "protein": 5.0, "carb": 15.0, "fat": 2.0}, 0.05, "{}"

    monkeypatch.setattr(nutribench_runner_rag, "load_split", lambda split, max_rows: rows)
    monkeypatch.setattr(nutribench_runner_rag, "ollama_generate_rag", _fake_generate)
    monkeypatch.setattr(sys, "argv", ["nutribench_runner_rag.py", "--model", "test-model", "--max-rows", "3"])

    try:
        rc = nutribench_runner_rag.main()
        assert rc == 0
        assert counting_con.execute_count == 1
        assert len(seen_calls) == 3
        assert seen_calls[0][1] == ["2002", "2001"]
        assert seen_calls[1][1] == ["2005", "2007"]
        assert seen_calls[2][1] == ["2006", "2008"]
    finally:
        real_con.close()


def test_retrieve_for_rows_chunks_above_cache_maxsize_without_eviction_rescans(monkeypatch, tmp_path):
    import math

    import nutribench_runner_rag

    assert nutribench_runner_rag.BATCH_KEYWORD_CHUNK_SIZE < off_parquet.SEARCH_CACHE_MAXSIZE

    nutr = [
        {"name": "energy-kcal", "100g": 120.0},
        {"name": "proteins", "100g": 4.0},
        {"name": "carbohydrates", "100g": 20.0},
        {"name": "fat", "100g": 2.0},
    ]
    # Include products matching the first and last synthetic tokens so we can
    # verify an evicted early keyword still resolves from the run-local map.
    records = [
        ([{"lang": "en", "text": "tokaaaa special food"}], "BrandA", "6001", nutr),
        ([{"lang": "en", "text": "tokazzz special food"}], "BrandZ", "6002", nutr),
    ]
    parquet_file = tmp_path / "chunk_test.parquet"
    _write_custom_parquet(parquet_file, records)

    real_con = duckdb.connect(":memory:")
    counting_con = _CountingConnection(real_con)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.setattr(off_parquet, "_connection", lambda: counting_con)

    # Generate 1,100 unique alphabetic tokens (> SEARCH_CACHE_MAXSIZE = 1024),
    # then repeat the very first token in an extra final row.
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    tokens = [
        f"tok{alphabet[(i // 676) % 26]}{alphabet[(i // 26) % 26]}{alphabet[i % 26]}a" for i in range(1100)
    ]
    tokens[0] = "tokaaaa"
    tokens[-1] = "tokazzz"
    descriptions = [*tokens, "tokaaaa"]

    chunk_size = nutribench_runner_rag.BATCH_KEYWORD_CHUNK_SIZE
    expected_scans = math.ceil(len(tokens) / chunk_size)

    batch_calls = 0
    orig_batch = off_parquet._execute_batch_query

    def _counting_batch(parquet_path, normalized_queries, k, source_stat=None):
        nonlocal batch_calls
        batch_calls += 1
        return orig_batch(parquet_path, normalized_queries, k, source_stat)

    monkeypatch.setattr(off_parquet, "_execute_batch_query", _counting_batch)

    try:
        results = nutribench_runner_rag.retrieve_for_rows(descriptions, chunk_size=chunk_size)

        assert counting_con.execute_count == 1
        assert batch_calls == expected_scans == 3
        assert off_parquet.search_cache_info().currsize == off_parquet.SEARCH_CACHE_MAXSIZE
        # First, last unique, and final repeated-evicted rows all resolve with zero extra scans.
        got = (
            len(results),
            tuple(p.barcode for p in results[0][0]),
            tuple(p.barcode for p in results[-2][0]),
            tuple(p.barcode for p in results[-1][0]),
        )
        assert got == (len(descriptions), ("6001",), ("6002",), ("6001",))
    finally:
        real_con.close()


def test_retrieve_for_rows_empty_and_invalid_chunk_size():
    import nutribench_runner_rag

    assert nutribench_runner_rag.retrieve_for_rows([]) == []
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        nutribench_runner_rag.retrieve_for_rows(["chicken"], chunk_size=0)


def test_sidecar_build_metadata_and_reuse_across_cache_clear(monkeypatch, tmp_path):
    parquet_file = tmp_path / "rich.parquet"
    _write_rich_parquet(parquet_file)

    real_con = duckdb.connect(":memory:")
    counting_con = _CountingConnection(real_con)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.setattr(off_parquet, "_connection", lambda: counting_con)
    monkeypatch.delenv("OFF_INDEX_PATH", raising=False)

    try:
        first = off_parquet.search("broccoli", k=5)
        assert [p.barcode for p in first] == ["2002"]
        assert counting_con.execute_count == 1

        sidecar = parquet_file.with_name(f"{parquet_file.name}.fts5.sqlite")
        assert sidecar.is_file()
        stat = parquet_file.stat()

        # Verify metadata and filtered rows (NULL nutriments, 0 kcal) directly from SQLite.
        with sqlite3.connect(off_parquet._sqlite_ro_uri(sidecar), uri=True) as con:
            meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
            barcodes = [r[0] for r in con.execute("SELECT barcode FROM products ORDER BY id").fetchall()]
        assert meta == {
            "schema_version": "1",
            "source_size": str(stat.st_size),
            "source_mtime_ns": str(stat.st_mtime_ns),
        }
        assert "2003" not in barcodes
        assert "2004" not in barcodes

        # Clearing cache and closing thread connection still reuses the sidecar without rebuilding.
        off_parquet.clear_search_cache()
        off_parquet._close_thread_connection()
        again = off_parquet.search("broccoli", k=5)
        assert again == first
        assert counting_con.execute_count == 1
    finally:
        real_con.close()


def test_sidecar_invalidates_on_size_and_mtime_change(monkeypatch, tmp_path):
    parquet_file = tmp_path / "food.parquet"
    _write_sample_parquet(parquet_file)

    real_con = duckdb.connect(":memory:")
    counting_con = _CountingConnection(real_con)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.setattr(off_parquet, "_connection", lambda: counting_con)
    monkeypatch.delenv("OFF_INDEX_PATH", raising=False)

    try:
        first = off_parquet.search("chicken", k=5)
        assert len(first) == 1
        assert counting_con.execute_count == 1
        initial_conn = off_parquet._thread_local.index_conn.con

        # Size + content change triggers rebuild and stale connection reopen even without clear_search_cache.
        _write_sample_parquet(parquet_file, extra_item=("Roast Chicken Thigh", 210.0))
        second = off_parquet.search("chicken", k=5)
        assert len(second) == 2
        assert counting_con.execute_count == 2
        reopened_conn = off_parquet._thread_local.index_conn.con
        assert reopened_conn is not initial_conn

        # Pure mtime bump with identical size also invalidates and rebuilds sidecar.
        stat = parquet_file.stat()
        os.utime(parquet_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        third = off_parquet.search("chicken", k=5)
        assert len(third) == 2
        assert counting_con.execute_count == 3
    finally:
        real_con.close()


def test_short_one_and_two_char_queries_use_instr_fallback(monkeypatch, tmp_path):
    nutr = [{"name": "energy-kcal", "100g": 100.0}]
    records = [
        ([{"lang": "en", "text": "Ox Tail Soup"}], "SoupCo", "7001", nutr),
        ([{"lang": "en", "text": "Boxed Tea"}], "TeaCo", "7002", nutr),
        ([{"lang": "en", "text": "Zest Lemon"}], "CitrusCo", "7003", nutr),
        ([{"lang": "en", "text": "Plain Water"}], "AquaCo", "7004", nutr),
    ]
    parquet_file = tmp_path / "short.parquet"
    _write_custom_parquet(parquet_file, records)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)

    assert [p.barcode for p in off_parquet.search("z", k=5)] == ["7003"]
    assert [p.barcode for p in off_parquet.search("ox", k=5)] == ["7001", "7002"]
    assert [p.barcode for p in off_parquet.search("ox", k=1)] == ["7001"]

    off_parquet.clear_search_cache()
    batched = off_parquet.search_many(["z", "ox", "zest"], k=5)
    assert [p.barcode for p in batched["z"]] == ["7003"]
    assert [p.barcode for p in batched["ox"]] == ["7001", "7002"]
    assert [p.barcode for p in batched["zest"]] == ["7003"]


def test_multilanguage_matching_and_unit_separator_isolation(monkeypatch, tmp_path):
    nutr = [{"name": "energy-kcal", "100g": 200.0}]
    records = [
        (
            [
                {"lang": "fr", "text": "Lait Entier"},
                {"lang": "es", "text": "Leche Entera"},
                {"lang": "en", "text": "Whole Milk"},
            ],
            "DairyCo",
            "8001",
            nutr,
        ),
    ]
    parquet_file = tmp_path / "multilang.parquet"
    _write_custom_parquet(parquet_file, records)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)

    for q in ("lait entier", "leche entera", "whole milk"):
        res = off_parquet.search(q, k=5)
        assert [p.barcode for p in res] == ["8001"]
        assert res[0].name == "Whole Milk"

    # Cross-language boundary must not match across the unit separator.
    assert off_parquet.search("entier leche", k=5) == []
    assert off_parquet.search("entera whole", k=5) == []


def test_escape_fts5_phrase_preserves_ordinary_text_and_escapes_quotes():
    """Ordinary text and non-quote punctuation pass through unchanged inside FTS5 quotes."""
    for plain in (
        "rolled oats",
        "bar|baz",
        "whole wheat",
        "organic brown sugar",
        "omega-3 | fish: oil (raw)",
    ):
        escaped = off_parquet._escape_fts5_phrase(plain)
        assert escaped == f'"{plain}"'
        assert escaped[1:-1] == plain
    assert off_parquet._escape_fts5_phrase('12" pizza') == '"12"" pizza"'
    assert off_parquet._escape_fts5_phrase('chef "gold" sauce') == '"chef ""gold"" sauce"'


def test_batch_query_uses_sqlite_fts5_sidecar_and_handles_large_batches(monkeypatch, tmp_path):
    """search_many queries the SQLite FTS5 sidecar without DuckDB scans and handles large/metachar batches."""
    parquet_file = tmp_path / "rich.parquet"
    _write_rich_parquet(parquet_file)

    real_con = duckdb.connect(":memory:")
    counting_con = _CountingConnection(real_con)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.setattr(off_parquet, "_connection", lambda: counting_con)
    monkeypatch.delenv("OFF_INDEX_PATH", raising=False)

    special_misses = ['12" pizza', "bar|baz", "a+b[c](d)*", "NOT spice OR mild"]
    padding_misses = [f"nonexistent_item_{i:03d}" for i in range(250)]
    queries = ["broccoli", "carrots", "brown sugar", *special_misses, *padding_misses]
    assert sum(len(q) for q in queries) > 4096
    try:
        expected = {q: off_parquet.search(q, k=4) for q in ("broccoli", "carrots", "brown sugar")}
        assert counting_con.execute_count == 1

        off_parquet.clear_search_cache()
        batched = off_parquet.search_many(queries, k=4)
        assert counting_con.execute_count == 1
        assert {q: batched[q] for q in expected} == expected
        assert all(batched[q.strip().lower()] == [] for q in special_misses)
        assert all(batched[q] == [] for q in padding_misses)
    finally:
        real_con.close()


def test_fts5_quotes_and_boolean_operators_match_literally(monkeypatch, tmp_path):
    nutr = [{"name": "energy-kcal", "100g": 180.0}]
    records = [
        ([{"lang": "en", "text": 'Chef "Gold" Sauce'}], "BrandA", "9001", nutr),
        ([{"lang": "en", "text": "Mac AND Cheese"}], "BrandB", "9002", nutr),
        ([{"lang": "en", "text": "NOT Spicy OR Mild"}], "BrandC", "9003", nutr),
        ([{"lang": "en", "text": "NEAR East Pilaf"}], "BrandD", "9004", nutr),
        ([{"lang": "en", "text": "Omega-3: Fish Oil"}], "BrandE", "9005", nutr),
    ]
    parquet_file = tmp_path / "fts_special.parquet"
    _write_custom_parquet(parquet_file, records)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)

    queries = [
        'chef "gold"',
        "mac and cheese",
        "not spicy or",
        "near east",
        "omega-3: fish",
    ]
    expected = {
        'chef "gold"': ["9001"],
        "mac and cheese": ["9002"],
        "not spicy or": ["9003"],
        "near east": ["9004"],
        "omega-3: fish": ["9005"],
    }
    single = {q: [p.barcode for p in off_parquet.search(q, k=5)] for q in queries}
    off_parquet.clear_search_cache()
    batched = {q: [p.barcode for p in ps] for q, ps in off_parquet.search_many(queries, k=5).items()}
    assert single == expected
    assert batched == expected


def test_off_index_path_override_dir_and_file(monkeypatch, tmp_path):
    parquet_file = tmp_path / "food.parquet"
    _write_sample_parquet(parquet_file)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)

    index_dir = tmp_path / "custom_index_dir"
    monkeypatch.setenv("OFF_INDEX_PATH", str(index_dir))
    assert [p.barcode for p in off_parquet.search("chicken", k=5)] == ["1001"]
    assert not parquet_file.with_name(f"{parquet_file.name}.fts5.sqlite").exists()
    assert len(list(index_dir.glob("*.fts5.sqlite"))) == 1

    explicit_file = tmp_path / "explicit" / "custom.sqlite"
    monkeypatch.setenv("OFF_INDEX_PATH", str(explicit_file))
    off_parquet.clear_search_cache()
    assert [p.barcode for p in off_parquet.search("rice", k=5)] == ["1002"]
    assert explicit_file.is_file()


def test_readonly_parquet_dir_falls_back_to_tempdir(monkeypatch, tmp_path):
    ro_dir = tmp_path / "readonly_data"
    ro_dir.mkdir()
    parquet_file = ro_dir / "food.parquet"
    _write_sample_parquet(parquet_file)

    fallback_root = tmp_path / "fallback_tmp"
    fallback_root.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(fallback_root))
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.delenv("OFF_INDEX_PATH", raising=False)

    real_con = duckdb.connect(":memory:")
    counting_con = _CountingConnection(real_con)
    monkeypatch.setattr(off_parquet, "_connection", lambda: counting_con)

    ro_dir.chmod(0o555)
    try:
        first = off_parquet.search("chicken", k=5)
        assert [p.barcode for p in first] == ["1001"]
        assert counting_con.execute_count == 1
        assert not (ro_dir / f"{parquet_file.name}.fts5.sqlite").exists()
        assert len(list((fallback_root / "assay_off_index").glob("*.fts5.sqlite"))) == 1

        # Subsequent cache-miss lookup reuses fallback sidecar without rebuilding.
        off_parquet.clear_search_cache()
        off_parquet._close_thread_connection()
        second = off_parquet.search("rice", k=5)
        assert [p.barcode for p in second] == ["1002"]
        assert counting_con.execute_count == 1
    finally:
        ro_dir.chmod(0o755)
        real_con.close()


def test_atomic_concurrent_first_run_sidecar_build(monkeypatch, tmp_path):
    parquet_file = tmp_path / "rich.parquet"
    _write_rich_parquet(parquet_file)

    real_con = duckdb.connect(":memory:")
    counting_con = _CountingConnection(real_con)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.setattr(off_parquet, "_connection", lambda: counting_con)
    monkeypatch.delenv("OFF_INDEX_PATH", raising=False)

    num_threads = 8
    barrier = threading.Barrier(num_threads)

    def _worker() -> list[str]:
        try:
            barrier.wait(timeout=5)
            return [p.barcode for p in off_parquet.search("broccoli", k=5)]
        finally:
            off_parquet._close_thread_connection()

    try:
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            futures = [pool.submit(_worker) for _ in range(num_threads)]
            results = [f.result(timeout=15) for f in futures]

        assert counting_con.execute_count == 1
        assert results == [["2002"]] * num_threads
        assert list(tmp_path.glob("*.tmp")) == []
    finally:
        real_con.close()


def _build_reference_rows(parquet_path: Path) -> list[tuple]:
    """Reference SQLite rows computed via the legacy Python parser for parity assertions."""
    con = duckdb.connect(":memory:")
    try:
        raw_rows = con.execute(off_parquet._BUILD_PARQUET_FALLBACK_SQL, [str(parquet_path)]).fetchall()
    finally:
        con.close()
    parsed_with_sort_key: list[tuple[tuple[bool, str, str, bool, str], tuple]] = []
    for raw in raw_rows:
        parsed = off_parquet._parse_build_row(raw)
        if parsed is None:
            continue
        _product_name, brands, code, _nutriments = raw
        name = parsed[0]
        sort_key = (
            code is None,
            "" if code is None else str(code),
            name,
            brands is None,
            "" if brands is None else str(brands),
        )
        parsed_with_sort_key.append((sort_key, parsed))
    parsed_with_sort_key.sort(key=lambda item: item[0])
    return [row for _, row in parsed_with_sort_key]


def _read_sidecar_product_rows(sidecar_path: Path) -> list[tuple]:
    with sqlite3.connect(off_parquet._sqlite_ro_uri(sidecar_path), uri=True) as con:
        return con.execute(
            """
            SELECT
                name, brand, barcode, kcal_100g, protein_g_100g, carbs_g_100g, fat_g_100g, search_text
            FROM products
            ORDER BY id
            """
        ).fetchall()


def test_duckdb_pushdown_parity_for_duplicate_and_non_numeric_nutriments(monkeypatch, tmp_path):
    parquet_file = tmp_path / "str_nutr.parquet"
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            """
            CREATE TABLE items (
                product_name STRUCT(lang VARCHAR, text VARCHAR)[],
                brands VARCHAR,
                code VARCHAR,
                nutriments STRUCT(name VARCHAR, "100g" VARCHAR)[]
            )
            """
        )
        records = [
            # Duplicate macros + trailing non-numeric and NULL entries: last valid numeric must win.
            (
                [{"lang": "en", "text": "Trail Mix Crunch"}],
                "TrailCo",
                "4001",
                [
                    {"name": "energy-kcal", "100g": "120.0"},
                    {"name": "energy-kcal", "100g": "not-a-number"},
                    {"name": "energy-kcal", "100g": "485.5"},
                    {"name": "energy-kcal", "100g": None},
                    {"name": "energy-kcal", "100g": "N/A"},
                    {"name": "proteins", "100g": "bad"},
                    {"name": "proteins", "100g": "12.5"},
                    {"name": "proteins", "100g": "14.2"},
                    {"name": "carbohydrates", "100g": "45.0"},
                    {"name": "carbohydrates", "100g": ""},
                    {"name": "fat", "100g": "28.4"},
                    {"name": "sodium", "100g": "0.5"},
                ],
            ),
            # Only non-numeric energy-kcal -> defaults to 0.0 -> filtered out.
            (
                [{"lang": "en", "text": "Invalid Kcal Snack"}],
                "BadCo",
                "4002",
                [
                    {"name": "energy-kcal", "100g": "unknown"},
                    {"name": "proteins", "100g": "5.0"},
                ],
            ),
            # Positive kcal overwritten later by 0 -> last valid numeric is 0 -> filtered out.
            (
                [{"lang": "en", "text": "Overwritten Zero Kcal"}],
                "ZeroCo",
                "4003",
                [
                    {"name": "energy-kcal", "100g": "200.0"},
                    {"name": "energy-kcal", "100g": "0"},
                ],
            ),
            # Negative kcal -> filtered out.
            (
                [{"lang": "en", "text": "Negative Kcal"}],
                "NegCo",
                "4004",
                [
                    {"name": "energy-kcal", "100g": "-5.0"},
                ],
            ),
            # Missing non-kcal macros default to 0.0.
            (
                [{"lang": "en", "text": "Pure Sugar Cubes"}],
                "  \t \n ",
                "4005",
                [
                    {"name": "energy-kcal", "100g": "399"},
                ],
            ),
        ]
        con.executemany("INSERT INTO items VALUES (?, ?, ?, ?)", records)
        con.table("items").write_parquet(str(parquet_file))
    finally:
        con.close()

    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.delenv("OFF_INDEX_PATH", raising=False)

    res = off_parquet.search("trail mix", k=5)
    assert len(res) == 1
    assert (res[0].kcal_100g, res[0].protein_g_100g, res[0].carbs_g_100g, res[0].fat_g_100g) == (
        485.5,
        14.2,
        45.0,
        28.4,
    )

    sidecar = parquet_file.with_name(f"{parquet_file.name}.fts5.sqlite")
    assert _read_sidecar_product_rows(sidecar) == _build_reference_rows(parquet_file)
    assert [p.brand for p in off_parquet.search("sugar cubes", k=5)] == [" -- "]
    assert off_parquet.search("invalid kcal", k=5) == []
    assert off_parquet.search("overwritten zero", k=5) == []
    assert off_parquet.search("negative kcal", k=5) == []


def test_duckdb_pushdown_parity_for_multilang_fallbacks_and_null_barcodes(monkeypatch, tmp_path):
    nutr = [
        {"name": "energy-kcal", "100g": 150.0},
        {"name": "proteins", "100g": 8.0},
        {"name": "carbohydrates", "100g": 15.0},
        {"name": "fat", "100g": 4.0},
    ]
    records = [
        # 'en' beats 'main' and earlier languages; skips empty/NULL 'en' text; trims tab/newline.
        (
            [
                {"lang": "fr", "text": "Poulet Grille"},
                {"lang": "main", "text": "Main Chicken"},
                {"lang": "en", "text": ""},
                {"lang": "en", "text": None},
                {"lang": "en", "text": "\t Grilled Chicken \n"},
                {"lang": "en", "text": "Second English Name"},
            ],
            "  Acme Foods \t",
            "5001",
            nutr,
        ),
        # No 'en' -> 'main' beats earlier non-en entries.
        (
            [
                {"lang": "fr", "text": "Riz Complet"},
                {"lang": "main", "text": "Main Whole Rice"},
                {"lang": "es", "text": "Arroz Integral"},
            ],
            None,
            "5002",
            nutr,
        ),
        # Neither 'en' nor 'main' -> first non-empty text wins.
        (
            [
                {"lang": "de", "text": ""},
                {"lang": "de", "text": "Haferflocken"},
                {"lang": "fr", "text": "Flocons"},
            ],
            "",
            None,
            nutr,
        ),
        # Whitespace-only 'en' entry is chosen by _extract_name and stripped to "" -> excluded.
        (
            [
                {"lang": "en", "text": "   \t "},
                {"lang": "fr", "text": "Filtered Whitespace EN"},
            ],
            "SkipCo",
            "5004",
            nutr,
        ),
        # All empty/NULL text entries -> excluded.
        (
            [
                {"lang": "en", "text": ""},
                {"lang": "main", "text": None},
            ],
            "EmptyCo",
            "5005",
            nutr,
        ),
    ]
    parquet_file = tmp_path / "multilang_parity.parquet"
    _write_custom_parquet(parquet_file, records)

    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.delenv("OFF_INDEX_PATH", raising=False)

    assert [p.name for p in off_parquet.search("poulet", k=5)] == ["Grilled Chicken"]
    assert [p.name for p in off_parquet.search("arroz", k=5)] == ["Main Whole Rice"]
    assert [(p.barcode, p.name, p.brand) for p in off_parquet.search("haferflocken", k=5)] == [
        ("", "Haferflocken", " -- ")
    ]
    assert off_parquet.search("filtered whitespace", k=5) == []

    sidecar = parquet_file.with_name(f"{parquet_file.name}.fts5.sqlite")
    rows = _read_sidecar_product_rows(sidecar)
    assert rows == _build_reference_rows(parquet_file)
    # NULL barcode sorted last before coercion to "".
    assert [r[2] for r in rows] == ["5001", "5002", ""]


def test_varchar_product_name_schema_and_deterministic_tie_breaking(monkeypatch, tmp_path):
    nutr = [
        {"name": "energy-kcal", "100g": 210.0},
        {"name": "proteins", "100g": 9.0},
        {"name": "carbohydrates", "100g": 22.0},
        {"name": "fat", "100g": 7.0},
    ]
    records = [
        ("  Oatmeal Bar  ", "BrandC", "1001", nutr),
        ("Oatmeal Bar", "BrandA", "1001", nutr),
        ("Oatmeal Cookie", "BrandB", "1001", nutr),
        ("Oatmeal NullCode", "", None, nutr),
        ("   \t\n ", "SkipCo", "1002", nutr),
        ("Zero Kcal Oatmeal", "DietCo", "1003", [{"name": "energy-kcal", "100g": 0.0}]),
    ]

    def _write_varchar_parquet(path: Path, rows: list[tuple]) -> None:
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                """
                CREATE TABLE items (
                    product_name VARCHAR,
                    brands VARCHAR,
                    code VARCHAR,
                    nutriments STRUCT(name VARCHAR, "100g" DOUBLE)[]
                )
                """
            )
            con.executemany("INSERT INTO items VALUES (?, ?, ?, ?)", rows)
            con.table("items").write_parquet(str(path))
        finally:
            con.close()

    fwd_path = tmp_path / "varchar_fwd.parquet"
    rev_path = tmp_path / "varchar_rev.parquet"
    _write_varchar_parquet(fwd_path, records)
    _write_varchar_parquet(rev_path, list(reversed(records)))

    monkeypatch.delenv("OFF_INDEX_PATH", raising=False)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", fwd_path)
    fwd_res = off_parquet.search("oatmeal", k=10)

    monkeypatch.setattr(off_parquet, "PARQUET_PATH", rev_path)
    off_parquet.clear_search_cache()
    rev_res = off_parquet.search("oatmeal", k=10)

    assert fwd_res == rev_res
    assert [(p.barcode, p.name, p.brand) for p in fwd_res] == [
        ("1001", "Oatmeal Bar", "BrandA"),
        ("1001", "Oatmeal Bar", "BrandC"),
        ("1001", "Oatmeal Cookie", "BrandB"),
        ("", "Oatmeal NullCode", " -- "),
    ]
    sidecar = fwd_path.with_name(f"{fwd_path.name}.fts5.sqlite")
    assert _read_sidecar_product_rows(sidecar) == _build_reference_rows(fwd_path)


def test_build_query_pushes_scalar_extraction_and_kcal_filter_into_duckdb(monkeypatch, tmp_path):
    parquet_file = tmp_path / "rich.parquet"
    _write_rich_parquet(parquet_file)

    executed_sql: list[str] = []
    fetched_rows: list[tuple] = []

    class _CapturingResult:
        def __init__(self, inner) -> None:
            self._inner = inner

        def fetchmany(self, size: int):
            batch = self._inner.fetchmany(size)
            fetched_rows.extend(batch)
            return batch

    class _CapturingConnection:
        def __init__(self, real_con: duckdb.DuckDBPyConnection) -> None:
            self._real_con = real_con

        def read_parquet(self, path: str):
            return self._real_con.read_parquet(path)

        def execute(self, sql: str, params=None):
            executed_sql.append(sql)
            return _CapturingResult(self._real_con.execute(sql, params))

    real_con = duckdb.connect(":memory:")
    capturing_con = _CapturingConnection(real_con)
    monkeypatch.setattr(off_parquet, "PARQUET_PATH", parquet_file)
    monkeypatch.setattr(off_parquet, "_connection", lambda: capturing_con)
    monkeypatch.delenv("OFF_INDEX_PATH", raising=False)

    try:
        assert len(off_parquet.search("broccoli", k=5)) == 1
    finally:
        real_con.close()

    assert len(executed_sql) == 1
    sql = executed_sql[0]
    assert "kcal_100g > 0" in sql
    assert "SELECT product_name, brands, code, nutriments" not in sql
    assert fetched_rows
    # Every row returned by DuckDB is a flat 8-column scalar tuple with kcal > 0 (no nested lists/dicts).
    for row in fetched_rows:
        assert len(row) == 8
        assert all(not isinstance(val, (list, dict)) for val in row)
        assert row[3] > 0
