"""Parquet-backed Open Food Facts retriever (DuckDB).

Same shape as off_retriever.py (search -> list[Product]) but reads from
the local 6.9GB OFF parquet snapshot (HuggingFace
openfoodfacts/product-database, food split, ~4.47M products) via
DuckDB. Order-of-magnitude faster than the API path and reproducible
across eval runs (no live data drift).

Schema notes (verified 2026-05-08):
  - `product_name` is `list[struct{lang, text}]` (multi-lang)  --  pick 'en' / 'main' / first
  - `nutriments` is `list[struct{name, '100g', serving, unit, ...}]`   --  pivot by name
  - `brands` is a string
  - `code` is a string (barcode)
  - Many rows have `nutriments=NULL` (no nutrient data)  --  filter those out

Set OFF_PARQUET_PATH env var to override the default location.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

import duckdb
from off_retriever import Product

log = logging.getLogger("assay.nutrition.off_parquet")

# Default location: `suites/nutrition/data/food.parquet`
# (gitignored  --  pull via `datasets.load_dataset('openfoodfacts/product-database', split='food').to_parquet(...)`)
DEFAULT_PARQUET_PATH = Path(__file__).resolve().parent / "data" / "food.parquet"
PARQUET_PATH = Path(os.getenv("OFF_PARQUET_PATH", str(DEFAULT_PARQUET_PATH)))

# Module-level connection cache. DuckDB can read parquet directly with
# zero import cost; we just hold the connection so per-query setup is
# negligible.
_con: duckdb.DuckDBPyConnection | None = None
# One DuckDB connection must not run two statements at once, and concurrent
# cache misses can race, so every use of `_con` holds this lock.
_con_lock = threading.Lock()

# Bounded in-memory LRU cache for repeated ingredient lookups across eval rows.
SEARCH_CACHE_MAXSIZE = 1024
_search_cache: OrderedDict[tuple[str, str, int], tuple[Product, ...]] = OrderedDict()
_cache_lock = threading.Lock()
_cache_hits = 0
_cache_misses = 0


def _connection() -> duckdb.DuckDBPyConnection:
    """Lazy-init in-memory DuckDB; configure for parquet. Singleton."""
    global _con
    with _con_lock:
        if _con is None:
            _con = duckdb.connect(":memory:")
            # No need to import; DuckDB's read_parquet is built-in.
        return _con


def _extract_name(name_field) -> str:
    """`product_name` is list[struct{lang, text}]. Prefer 'en' -> 'main' -> first."""
    if name_field is None:
        return ""
    if isinstance(name_field, str):
        return name_field
    if isinstance(name_field, list):
        en = main = first = ""
        for entry in name_field:
            if not isinstance(entry, dict):
                continue
            lang = entry.get("lang") or ""
            text = entry.get("text") or ""
            if not text:
                continue
            if lang == "en" and not en:
                en = text
            elif lang == "main" and not main:
                main = text
            if not first:
                first = text
        return en or main or first
    return ""


def _pivot_nutriments(nutriments) -> dict[str, float]:
    """`nutriments` is list[struct]. Pivot by `name` -> 100g value."""
    out: dict[str, float] = {}
    if not isinstance(nutriments, list):
        return out
    for n in nutriments:
        if not isinstance(n, dict):
            continue
        nm = n.get("name") or ""
        v100g = n.get("100g")
        if v100g is None or not isinstance(nm, str):
            continue
        try:
            out[nm] = float(v100g)
        except (TypeError, ValueError):
            continue
    return out


def _cache_get(key: tuple[str, str, int]) -> tuple[Product, ...] | None:
    global _cache_hits, _cache_misses
    with _cache_lock:
        value = _search_cache.get(key)
        if value is not None:
            _search_cache.move_to_end(key)
            _cache_hits += 1
            return value
        _cache_misses += 1
        return None


def _cache_put(key: tuple[str, str, int], value: tuple[Product, ...]) -> None:
    with _cache_lock:
        _search_cache[key] = value
        _search_cache.move_to_end(key)
        while len(_search_cache) > SEARCH_CACHE_MAXSIZE:
            _search_cache.popitem(last=False)


def _ensure_parquet_exists() -> bool:
    """Verify `PARQUET_PATH` exists; raise unless `OFF_PARQUET_OPTIONAL=1`."""
    if PARQUET_PATH.exists():
        return True
    # Hard-fail rather than silently degrading: a RAG eval that runs
    # against zero candidates produces a misleading "RAG works"
    # signal. Caller must explicitly opt out with OFF_PARQUET_OPTIONAL=1
    # if they want the silent-fallback path (e.g. unit tests that
    # don't depend on retrieved candidates).
    if os.getenv("OFF_PARQUET_OPTIONAL") == "1":
        log.warning("parquet not found at %s; returning empty results (OFF_PARQUET_OPTIONAL=1)", PARQUET_PATH)
        return False
    raise FileNotFoundError(
        f"OFF parquet missing at {PARQUET_PATH}. RAG evaluation requires the "
        f"6.9GB Open Food Facts `openfoodfacts/product-database` `food` split "
        f"parquet (set OFF_PARQUET_PATH or see `suites/nutrition/README.md`), "
        f"or set OFF_PARQUET_OPTIONAL=1 to silently degrade."
    )


def _parse_rows(rows, k: int) -> tuple[Product, ...]:
    products: list[Product] = []
    for product_name_field, brands, code, nutriments in rows:
        name = _extract_name(product_name_field).strip()
        if not name:
            continue
        nutr = _pivot_nutriments(nutriments)
        kcal = nutr.get("energy-kcal", 0.0)
        if kcal <= 0:
            continue
        products.append(
            Product(
                name=name,
                brand=(brands or "").strip() or " -- ",
                barcode=str(code or ""),
                kcal_100g=kcal,
                protein_g_100g=nutr.get("proteins", 0.0),
                carbs_g_100g=nutr.get("carbohydrates", 0.0),
                fat_g_100g=nutr.get("fat", 0.0),
            )
        )
        if len(products) >= k:
            break
    return tuple(products)


def _execute_single_query(parquet_path: str, normalized_query: str, k: int) -> tuple[Product, ...]:
    con = _connection()
    # Evaluate the product_name text predicate before checking nutriments so
    # nested nutriment arrays are only inspected for name-matched rows.
    # Checks every text element in product_name (preserving multi-language
    # fallback when English is not in slot 1) without casting struct wrappers.
    sql = """
        SELECT product_name, brands, code, nutriments
        FROM read_parquet(?)
        WHERE product_name IS NOT NULL
          AND len(product_name) > 0
          AND list_bool_or(list_transform(product_name, x -> contains(lower(coalesce(x.text, '')), ?)))
          AND nutriments IS NOT NULL
          AND len(nutriments) > 0
        ORDER BY code, product_name, brands
        LIMIT ?
    """
    # Pull a buffer larger than k, since some rows will fail nutrient
    # extraction. ~3x is generally enough.
    with _con_lock:
        rows = con.execute(sql, [parquet_path, normalized_query, k * 3]).fetchall()
    return _parse_rows(rows, k)


_RE2_ESCAPE_TABLE = str.maketrans({ch: f"\\{ch}" for ch in r".\+*?()|[]{}^$"})
# Cap the RE2 alternation pattern length so huge ad-hoc batches fall back to
# the contains prefilter instead of risking RE2 compilation limits.
_MAX_RE2_PATTERN_LEN = 65_536

# Materialize name_matched before checking nutriments so DuckDB does not
# push the nested nutriments filter into the full parquet scan, and defer
# projecting nutriments until after QUALIFY trims to k * 3 rows per query.
_BATCH_QUERY_RE2_SQL = """
    WITH name_matched AS MATERIALIZED (
        SELECT
            row_number() OVER () AS row_id,
            product_name,
            list_transform(product_name, x -> lower(coalesce(x.text, ''))) AS lower_texts,
            brands,
            code,
            nutriments
        FROM read_parquet(?)
        WHERE product_name IS NOT NULL
          AND len(product_name) > 0
          AND list_bool_or(list_transform(
              product_name,
              x -> regexp_matches(lower(coalesce(x.text, '')), ?)
          ))
    ),
    queries AS (
        SELECT
            unnest(?::INTEGER[]) AS q_idx,
            unnest(?::VARCHAR[]) AS q
    ),
    top_matches AS (
        SELECT
            q.q_idx,
            m.row_id,
            m.product_name,
            m.brands,
            m.code
        FROM name_matched m
        JOIN queries q
          ON list_bool_or(list_transform(
              m.lower_texts,
              t -> contains(t, q.q)
          ))
        WHERE m.nutriments IS NOT NULL
          AND len(m.nutriments) > 0
        QUALIFY row_number() OVER (PARTITION BY q.q_idx ORDER BY m.code, m.product_name, m.brands) <= ?
    )
    SELECT
        t.q_idx,
        t.product_name,
        t.brands,
        t.code,
        m.nutriments
    FROM top_matches t
    JOIN name_matched m ON m.row_id = t.row_id
    ORDER BY t.q_idx, t.code, t.product_name, t.brands
"""

_BATCH_QUERY_CONTAINS_SQL = """
    WITH name_matched AS MATERIALIZED (
        SELECT
            row_number() OVER () AS row_id,
            product_name,
            list_transform(product_name, x -> lower(coalesce(x.text, ''))) AS lower_texts,
            brands,
            code,
            nutriments
        FROM read_parquet(?)
        WHERE product_name IS NOT NULL
          AND len(product_name) > 0
          AND list_bool_or(list_transform(
              list_transform(product_name, x -> lower(coalesce(x.text, ''))),
              t -> list_bool_or(list_transform(?::VARCHAR[], q -> contains(t, q)))
          ))
    ),
    queries AS (
        SELECT
            unnest(?::INTEGER[]) AS q_idx,
            unnest(?::VARCHAR[]) AS q
    ),
    top_matches AS (
        SELECT
            q.q_idx,
            m.row_id,
            m.product_name,
            m.brands,
            m.code
        FROM name_matched m
        JOIN queries q
          ON list_bool_or(list_transform(
              m.lower_texts,
              t -> contains(t, q.q)
          ))
        WHERE m.nutriments IS NOT NULL
          AND len(m.nutriments) > 0
        QUALIFY row_number() OVER (PARTITION BY q.q_idx ORDER BY m.code, m.product_name, m.brands) <= ?
    )
    SELECT
        t.q_idx,
        t.product_name,
        t.brands,
        t.code,
        m.nutriments
    FROM top_matches t
    JOIN name_matched m ON m.row_id = t.row_id
    ORDER BY t.q_idx, t.code, t.product_name, t.brands
"""


def _build_re2_alternation(normalized_queries: Sequence[str]) -> str:
    """Escape RE2 metacharacters in each normalized query and join with `|`."""
    return "|".join(q.translate(_RE2_ESCAPE_TABLE) for q in normalized_queries)


def _execute_batch_query(
    parquet_path: str, normalized_queries: Sequence[str], k: int
) -> dict[str, tuple[Product, ...]]:
    con = _connection()
    query_list = list(normalized_queries)
    q_indices = list(range(len(query_list)))
    row_limit = k * 3
    re2_pattern = _build_re2_alternation(query_list)

    contains_params: list[object] = [parquet_path, query_list, q_indices, query_list, row_limit]
    if len(re2_pattern) <= _MAX_RE2_PATTERN_LEN:
        re2_params: list[object] = [parquet_path, re2_pattern, q_indices, query_list, row_limit]
        with _con_lock:
            try:
                rows = con.execute(_BATCH_QUERY_RE2_SQL, re2_params).fetchall()
            except duckdb.InvalidInputException as exc:
                log.warning(
                    "RE2 batch prefilter failed (%s); falling back to contains prefilter",
                    exc,
                )
                rows = con.execute(_BATCH_QUERY_CONTAINS_SQL, contains_params).fetchall()
    else:
        log.warning(
            "RE2 batch pattern length %d exceeds limit %d; falling back to contains prefilter",
            len(re2_pattern),
            _MAX_RE2_PATTERN_LEN,
        )
        with _con_lock:
            rows = con.execute(_BATCH_QUERY_CONTAINS_SQL, contains_params).fetchall()

    grouped: list[list[tuple]] = [[] for _ in normalized_queries]
    for q_idx, product_name_field, brands, code, nutriments in rows:
        grouped[q_idx].append((product_name_field, brands, code, nutriments))

    return {q: _parse_rows(grouped[idx], k) for idx, q in enumerate(normalized_queries)}


def _search_cached(parquet_path: str, normalized_query: str, k: int) -> tuple[Product, ...]:
    key = (parquet_path, normalized_query, k)
    cached = _cache_get(key)
    if cached is not None:
        return cached
    result = _execute_single_query(parquet_path, normalized_query, k)
    _cache_put(key, result)
    return result


def clear_search_cache() -> None:
    """Clear the in-memory parquet lookup cache."""
    global _cache_hits, _cache_misses
    with _cache_lock:
        _search_cache.clear()
        _cache_hits = 0
        _cache_misses = 0


def search_cache_info() -> functools._CacheInfo:
    """Return LRU cache statistics for parquet lookups."""
    with _cache_lock:
        return functools._CacheInfo(_cache_hits, _cache_misses, SEARCH_CACHE_MAXSIZE, len(_search_cache))


def search(query: str, *, k: int = 20, retries: int = 0) -> list[Product]:
    """Search OFF parquet for products matching `query` (case-insensitive
    substring on product_name text elements). Returns up to `k` parsed
    Product records.

    Filters:
      - product_name not empty and has a text element matching `query`
      - nutriments IS NOT NULL and non-empty
      - energy-kcal per-100g > 0

    Note: `retries` arg kept for interface parity with off_retriever.search;
    DuckDB queries are local + don't fail transiently.
    """
    normalized = query.strip().lower()
    if not normalized:
        return []
    if not _ensure_parquet_exists():
        return []
    if k <= 0:
        return []

    return list(_search_cached(str(PARQUET_PATH), normalized, k))


def search_many(queries: Sequence[str], *, k: int = 20) -> dict[str, list[Product]]:
    """Batch-search OFF parquet for multiple queries in a single DuckDB scan.

    Normalizes each query with `query.strip().lower()`, serves cached entries
    from the bounded lookup cache, scans `PARQUET_PATH` once under `_con_lock`
    for all remaining uncached queries, populates the cache with immutable
    `tuple[Product, ...]` values, and returns fresh `list[Product]` copies
    keyed by normalized query.
    """
    normalized_queries: list[str] = []
    seen: set[str] = set()
    for query in queries:
        normalized = query.strip().lower()
        if normalized and normalized not in seen:
            normalized_queries.append(normalized)
            seen.add(normalized)
    if not normalized_queries:
        return {}
    if not _ensure_parquet_exists():
        return {q: [] for q in normalized_queries}
    if k <= 0:
        return {q: [] for q in normalized_queries}

    parquet_path = str(PARQUET_PATH)
    results: dict[str, list[Product]] = {}
    uncached: list[str] = []
    for q in normalized_queries:
        cached = _cache_get((parquet_path, q, k))
        if cached is not None:
            results[q] = list(cached)
        else:
            uncached.append(q)

    if len(uncached) == 1:
        q = uncached[0]
        parsed = _execute_single_query(parquet_path, q, k)
        _cache_put((parquet_path, q, k), parsed)
        results[q] = list(parsed)
    elif len(uncached) > 1:
        batched = _execute_batch_query(parquet_path, uncached, k)
        for q in uncached:
            parsed = batched.get(q, ())
            _cache_put((parquet_path, q, k), parsed)
            results[q] = list(parsed)

    return results


if __name__ == "__main__":
    import time

    logging.basicConfig(level=logging.INFO)
    print(f"parquet: {PARQUET_PATH} (exists={PARQUET_PATH.exists()})")
    for q in ["chicken", "rice", "yogurt", "salmon", "broccoli"]:
        t0 = time.time()
        products = search(q, k=5)
        elapsed = time.time() - t0
        print(f"\n=== {q!r} -> {len(products)} products in {elapsed * 1000:.0f}ms ===")
        for p in products:
            print(f"  {p.to_prompt_line()}")
