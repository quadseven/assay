"""Parquet-backed Open Food Facts retriever with SQLite FTS5 trigram sidecar.

Same shape as off_retriever.py (search -> list[Product]) backed by the local
OFF parquet snapshot (HuggingFace openfoodfacts/product-database, food split,
~4.47M products). On first query (or when source parquet size/mtime changes),
valid rows are streamed from DuckDB into a compact SQLite FTS5 trigram sidecar
index and published atomically. Lookups then run against per-thread read-only
SQLite connections without scanning the parquet file or serializing on a single
DuckDB connection lock.

Schema notes (verified 2026-05-08):
  - `product_name` is `list[struct{lang, text}]` (multi-lang)  --  pick 'en' / 'main' / first
  - `nutriments` is `list[struct{name, '100g', serving, unit, ...}]`   --  pivot by name
  - `brands` is a string
  - `code` is a string (barcode)
  - Many rows have `nutriments=NULL` (no nutrient data)  --  filter those out

Set OFF_PARQUET_PATH env var to override the default parquet location.
Set OFF_INDEX_PATH env var to override the sidecar index directory or file path.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import hashlib
import logging
import os
import sqlite3
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb
from off_retriever import Product

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

log = logging.getLogger("assay.nutrition.off_parquet")

# Default location: `suites/nutrition/data/food.parquet`
# (gitignored  --  pull via `datasets.load_dataset('openfoodfacts/product-database', split='food').to_parquet(...)`)
DEFAULT_PARQUET_PATH = Path(__file__).resolve().parent / "data" / "food.parquet"
PARQUET_PATH = Path(os.getenv("OFF_PARQUET_PATH", str(DEFAULT_PARQUET_PATH)))

_INDEX_SCHEMA_VERSION = "1"
_SEARCH_TEXT_SEP = "\x1f"
_BUILD_BATCH_SIZE = 10_000
_SQLITE_FILE_SUFFIXES = frozenset({".sqlite", ".sqlite3", ".db"})
_READONLY_ERRNOS = frozenset({errno.EACCES, errno.EROFS, errno.EPERM})

# Module-level DuckDB connection cache used only when building the sidecar index.
_con: duckdb.DuckDBPyConnection | None = None
_con_lock = threading.Lock()
_build_lock = threading.Lock()

# Per-thread read-only SQLite connection state.
_thread_local = threading.local()

# Bounded in-memory LRU cache for repeated ingredient lookups across eval rows.
SEARCH_CACHE_MAXSIZE = 1024
_search_cache: OrderedDict[tuple[str, int, int, str, int], tuple[Product, ...]] = OrderedDict()
_cache_lock = threading.Lock()
_cache_hits = 0
_cache_misses = 0

_ASCII_WHITESPACE_SQL = "' ' || chr(9) || chr(10) || chr(11) || chr(12) || chr(13)"


def _macro_extract_sql(macro_name: str) -> str:
    return (
        "COALESCE("
        "try_cast("
        "list_filter("
        "nutriments, "
        f"n -> n.name = '{macro_name}' AND try_cast(n.\"100g\" AS DOUBLE) IS NOT NULL"
        ')[-1]."100g" '
        "AS DOUBLE"
        "), "
        "0.0"
        ")"
    )


def _build_scalar_parquet_sql(name_expr: str, search_text_expr: str, name_nonempty_pred: str) -> str:
    return f"""
    WITH extracted AS (
        SELECT
            COALESCE(trim({name_expr}, {_ASCII_WHITESPACE_SQL}), '') AS name,
            COALESCE(
                NULLIF(trim(CAST(brands AS VARCHAR), {_ASCII_WHITESPACE_SQL}), ''),
                ' -- '
            ) AS brand,
            code,
            brands,
            {_macro_extract_sql("energy-kcal")} AS kcal_100g,
            {_macro_extract_sql("proteins")} AS protein_g_100g,
            {_macro_extract_sql("carbohydrates")} AS carbs_g_100g,
            {_macro_extract_sql("fat")} AS fat_g_100g,
            COALESCE({search_text_expr}, '') AS search_text
        FROM read_parquet(?)
        WHERE product_name IS NOT NULL
          AND {name_nonempty_pred}
          AND nutriments IS NOT NULL
          AND len(nutriments) > 0
    )
    SELECT
        name,
        brand,
        COALESCE(CAST(code AS VARCHAR), '') AS barcode,
        kcal_100g,
        protein_g_100g,
        carbs_g_100g,
        fat_g_100g,
        search_text
    FROM extracted
    WHERE name <> ''
      AND search_text <> ''
      AND kcal_100g > 0
    ORDER BY code NULLS LAST, name, brands
"""


_BUILD_PARQUET_SQL = _build_scalar_parquet_sql(
    name_expr=(
        "COALESCE("
        "list_filter(product_name, x -> x.lang = 'en' AND x.text IS NOT NULL AND x.text <> '')[1].text, "
        "list_filter(product_name, x -> x.lang = 'main' AND x.text IS NOT NULL AND x.text <> '')[1].text, "
        "list_filter(product_name, x -> x.text IS NOT NULL AND x.text <> '')[1].text"
        ")"
    ),
    search_text_expr=(
        "array_to_string("
        "list_transform("
        "list_filter(product_name, x -> x.text IS NOT NULL AND x.text <> ''), "
        "x -> lower(x.text)"
        "), "
        "chr(31)"
        ")"
    ),
    name_nonempty_pred="len(product_name) > 0",
)

_BUILD_PARQUET_VARCHAR_SQL = _build_scalar_parquet_sql(
    name_expr="product_name",
    search_text_expr="lower(product_name)",
    name_nonempty_pred="length(product_name) > 0",
)

_BUILD_PARQUET_FALLBACK_SQL = """
    SELECT product_name, brands, code, nutriments
    FROM read_parquet(?)
    WHERE product_name IS NOT NULL
      AND len(product_name) > 0
      AND nutriments IS NOT NULL
      AND len(nutriments) > 0
    ORDER BY code NULLS LAST, product_name, brands
"""

_CREATE_META_SQL = """
    CREATE TABLE meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
"""

_CREATE_PRODUCTS_SQL = """
    CREATE TABLE products (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        brand TEXT NOT NULL,
        barcode TEXT NOT NULL,
        kcal_100g REAL NOT NULL,
        protein_g_100g REAL NOT NULL,
        carbs_g_100g REAL NOT NULL,
        fat_g_100g REAL NOT NULL,
        search_text TEXT NOT NULL
    )
"""

_CREATE_FTS_SQL = """
    CREATE VIRTUAL TABLE products_fts USING fts5(
        search_text,
        content='products',
        content_rowid='id',
        tokenize='trigram'
    )
"""

_INSERT_PRODUCT_SQL = """
    INSERT INTO products (
        name, brand, barcode, kcal_100g, protein_g_100g, carbs_g_100g, fat_g_100g, search_text
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""

_FTS_QUERY_SQL = """
    SELECT
        p.name,
        p.brand,
        p.barcode,
        p.kcal_100g,
        p.protein_g_100g,
        p.carbs_g_100g,
        p.fat_g_100g
    FROM products_fts
    JOIN products p ON p.id = products_fts.rowid
    WHERE products_fts.search_text MATCH ?
      AND instr(p.search_text, ?) > 0
    ORDER BY products_fts.rowid
    LIMIT ?
"""

_SHORT_QUERY_SQL = """
    SELECT
        name,
        brand,
        barcode,
        kcal_100g,
        protein_g_100g,
        carbs_g_100g,
        fat_g_100g
    FROM products
    WHERE instr(search_text, ?) > 0
    ORDER BY id
    LIMIT ?
"""


@dataclass
class _ThreadIndexConn:
    con: sqlite3.Connection
    parquet_path: str
    source_size: int
    source_mtime_ns: int
    sidecar_path: Path
    sidecar_ino: int
    sidecar_mtime_ns: int


def _connection() -> duckdb.DuckDBPyConnection:
    """Lazy-init in-memory DuckDB; configure for parquet. Singleton."""
    global _con
    with _con_lock:
        if _con is None:
            _con = duckdb.connect(":memory:")
        return _con


def _extract_name(name_field) -> str:
    """`product_name` is list[struct{lang, text}]. Prefer 'en' -> 'main' -> first."""
    if isinstance(name_field, str):
        return name_field
    if not isinstance(name_field, list):
        return ""
    by_lang: dict[str, str] = {}
    first = ""
    for entry in name_field:
        text = entry.get("text") if isinstance(entry, dict) else None
        if not text:
            continue
        first = first or text
        lang = entry.get("lang") or ""
        if lang in ("en", "main"):
            by_lang.setdefault(lang, text)
    return by_lang.get("en") or by_lang.get("main") or first


def _extract_search_text(name_field) -> str:
    """Join all non-empty lowercase `product_name` text entries with a unit separator."""
    if name_field is None:
        return ""
    if isinstance(name_field, str):
        return name_field.lower()
    if not isinstance(name_field, list):
        return ""
    parts: list[str] = []
    for entry in name_field:
        if not isinstance(entry, dict):
            continue
        text = entry.get("text") or ""
        if text:
            parts.append(text.lower())
    return _SEARCH_TEXT_SEP.join(parts)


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


def _parse_build_row(row: tuple) -> tuple[str, str, str, float, float, float, float, str] | None:
    """Convert a DuckDB parquet row into a flattened SQLite product row, or None if filtered."""
    product_name_field, brands, code, nutriments = row
    name = _extract_name(product_name_field).strip()
    if not name:
        return None
    search_text = _extract_search_text(product_name_field)
    if not search_text:
        return None
    nutr = _pivot_nutriments(nutriments)
    kcal = nutr.get("energy-kcal", 0.0)
    if kcal <= 0:
        return None
    return (
        name,
        (brands or "").strip() or " -- ",
        str(code or ""),
        kcal,
        nutr.get("proteins", 0.0),
        nutr.get("carbohydrates", 0.0),
        nutr.get("fat", 0.0),
        search_text,
    )


def _parquet_digest(parquet_path: Path) -> str:
    return hashlib.sha256(str(parquet_path.resolve()).encode("utf-8")).hexdigest()[:16]


def _derive_sidecar_paths(parquet_path: Path) -> tuple[Path, Path | None]:
    """Return `(primary, fallback)` sidecar paths for `parquet_path`."""
    override = os.getenv("OFF_INDEX_PATH", "").strip()
    digest = _parquet_digest(parquet_path)
    hashed_name = f"{parquet_path.stem}.{digest}.fts5.sqlite"
    if override:
        override_path = Path(override)
        if override_path.is_dir() or override_path.suffix.lower() not in _SQLITE_FILE_SUFFIXES:
            return override_path / hashed_name, None
        return override_path, None
    primary = parquet_path.with_name(f"{parquet_path.name}.fts5.sqlite")
    fallback = Path(tempfile.gettempdir()) / "assay_off_index" / hashed_name
    return primary, fallback


def _sqlite_ro_uri(sidecar_path: Path) -> str:
    """Build a properly URI-encoded read-only SQLite URI for `sidecar_path`."""
    return f"{sidecar_path.resolve().as_uri()}?mode=ro"


def _read_sidecar_meta(sidecar_path: Path) -> dict[str, str] | None:
    if not sidecar_path.is_file():
        return None
    con: sqlite3.Connection | None = None
    try:
        con = sqlite3.connect(_sqlite_ro_uri(sidecar_path), uri=True)
        rows = con.execute("SELECT key, value FROM meta").fetchall()
        return {str(k): str(v) for k, v in rows}
    except (sqlite3.Error, OSError) as exc:
        log.debug("Failed to read sidecar metadata from %s: %s", sidecar_path, exc)
        return None
    finally:
        if con is not None:
            con.close()


def _is_sidecar_valid(sidecar_path: Path, source_stat: os.stat_result) -> bool:
    meta = _read_sidecar_meta(sidecar_path)
    if meta is None:
        return False
    return (
        meta.get("schema_version") == _INDEX_SCHEMA_VERSION
        and meta.get("source_size") == str(source_stat.st_size)
        and meta.get("source_mtime_ns") == str(source_stat.st_mtime_ns)
    )


@contextlib.contextmanager
def _sidecar_file_lock(target_path: Path) -> Iterator[None]:
    """Acquire an advisory inter-process lock beside `target_path` when supported."""
    if fcntl is None:
        yield
        return
    lock_path = target_path.with_name(f"{target_path.name}.lock")
    with lock_path.open("a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _list_struct_fields(dtype: object) -> set[str] | None:
    """Return struct field names if `dtype` is a DuckDB `LIST<STRUCT<...>>`, else None."""
    if getattr(dtype, "id", None) != "list":
        return None
    children = getattr(dtype, "children", None) or ()
    if not children:
        return None
    elem_type = children[0][1]
    if getattr(elem_type, "id", None) != "struct":
        return None
    return {field_name for field_name, _ in getattr(elem_type, "children", ())}


def _inspect_parquet_build_mode(duck_con: duckdb.DuckDBPyConnection, parquet_path: Path) -> str:
    """Inspect `product_name` and `nutriments` Parquet column types without running a row scan."""
    if hasattr(duck_con, "read_parquet"):
        rel = duck_con.read_parquet(str(parquet_path))
        col_types = dict(zip(rel.columns, rel.types, strict=True))
    else:
        with duckdb.connect(":memory:") as schema_con:
            rel = schema_con.read_parquet(str(parquet_path))
            col_types = dict(zip(rel.columns, rel.types, strict=True))

    nutriments_fields = _list_struct_fields(col_types.get("nutriments"))
    if nutriments_fields is None or not {"name", "100g"}.issubset(nutriments_fields):
        return "fallback"

    product_name_type = col_types.get("product_name")
    product_name_fields = _list_struct_fields(product_name_type)
    if product_name_fields is not None and {"lang", "text"}.issubset(product_name_fields):
        return "list_struct"
    if getattr(product_name_type, "id", None) == "varchar":
        return "varchar"
    return "fallback"


def _stream_parquet_to_sqlite(parquet_path: Path, sqlite_con: sqlite3.Connection) -> None:
    """Stream valid rows from DuckDB `read_parquet(?)` into `sqlite_con` and build FTS5."""
    sqlite_con.execute("PRAGMA journal_mode = OFF")
    sqlite_con.execute("PRAGMA synchronous = OFF")
    sqlite_con.execute("PRAGMA temp_store = MEMORY")
    sqlite_con.execute(_CREATE_META_SQL)
    sqlite_con.execute(_CREATE_PRODUCTS_SQL)
    sqlite_con.execute(_CREATE_FTS_SQL)

    duck_con = _connection()
    with _con_lock:
        build_mode = _inspect_parquet_build_mode(duck_con, parquet_path)
        if build_mode == "list_struct":
            build_sql = _BUILD_PARQUET_SQL
            pushdown = True
        elif build_mode == "varchar":
            build_sql = _BUILD_PARQUET_VARCHAR_SQL
            pushdown = True
        else:
            build_sql = _BUILD_PARQUET_FALLBACK_SQL
            pushdown = False

        # DuckDB execute() returns duck_con itself (not a separate cursor), so do not close it.
        result = duck_con.execute(build_sql, [str(parquet_path)])
        while True:
            batch = result.fetchmany(_BUILD_BATCH_SIZE)
            if not batch:
                break
            if pushdown:
                sqlite_con.executemany(_INSERT_PRODUCT_SQL, batch)
            else:
                parsed_batch = [row for raw in batch if (row := _parse_build_row(raw)) is not None]
                if parsed_batch:
                    sqlite_con.executemany(_INSERT_PRODUCT_SQL, parsed_batch)

    sqlite_con.execute("INSERT INTO products_fts(products_fts) VALUES('rebuild')")


def _write_sidecar_meta(sqlite_con: sqlite3.Connection, source_stat: os.stat_result) -> None:
    sqlite_con.executemany(
        "INSERT INTO meta (key, value) VALUES (?, ?)",
        [
            ("schema_version", _INDEX_SCHEMA_VERSION),
            ("source_size", str(source_stat.st_size)),
            ("source_mtime_ns", str(source_stat.st_mtime_ns)),
        ],
    )


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        log.debug("Failed to remove temporary sidecar %s: %s", path, exc)


def _build_sidecar_file(parquet_path: Path, target_path: Path, source_stat: os.stat_result) -> None:
    """Build and atomically publish the SQLite sidecar at `target_path`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with _build_lock, _sidecar_file_lock(target_path):
        if _is_sidecar_valid(target_path, source_stat):
            return
        with tempfile.NamedTemporaryFile(
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
        sqlite_con: sqlite3.Connection | None = None
        published = False
        try:
            sqlite_con = sqlite3.connect(str(tmp_path))
            _stream_parquet_to_sqlite(parquet_path, sqlite_con)
            _write_sidecar_meta(sqlite_con, source_stat)
            sqlite_con.commit()
            sqlite_con.close()
            sqlite_con = None
            os.replace(tmp_path, target_path)
            published = True
        finally:
            if sqlite_con is not None:
                sqlite_con.close()
            if not published:
                _unlink_quietly(tmp_path)


def _ensure_sidecar(parquet_path: Path, source_stat: os.stat_result) -> Path:
    """Return a valid sidecar path for `parquet_path`, building lazily if missing or stale."""
    primary, fallback = _derive_sidecar_paths(parquet_path)
    if _is_sidecar_valid(primary, source_stat):
        return primary
    if fallback is not None and _is_sidecar_valid(fallback, source_stat):
        return fallback
    try:
        _build_sidecar_file(parquet_path, primary, source_stat)
        return primary
    except OSError as exc:
        if fallback is None or exc.errno not in _READONLY_ERRNOS:
            raise
        log.debug(
            "Primary sidecar dir %s is not writable (%s); falling back to %s",
            primary.parent,
            exc,
            fallback,
        )
        _build_sidecar_file(parquet_path, fallback, source_stat)
        return fallback


def _close_thread_connection() -> None:
    entry: _ThreadIndexConn | None = getattr(_thread_local, "index_conn", None)
    if entry is not None:
        entry.con.close()
        _thread_local.index_conn = None


def _thread_conn_matches(
    entry: _ThreadIndexConn,
    parquet_path: Path,
    source_stat: os.stat_result,
    allowed_paths: tuple[Path, Path | None],
) -> bool:
    if (
        entry.parquet_path != str(parquet_path)
        or entry.source_size != source_stat.st_size
        or entry.source_mtime_ns != source_stat.st_mtime_ns
        or entry.sidecar_path not in allowed_paths
    ):
        return False
    try:
        sidecar_stat = entry.sidecar_path.stat()
    except OSError:
        return False
    return sidecar_stat.st_ino == entry.sidecar_ino and sidecar_stat.st_mtime_ns == entry.sidecar_mtime_ns


def _get_read_connection(parquet_path: Path, source_stat: os.stat_result) -> sqlite3.Connection:
    """Return this thread's read-only SQLite connection, reopening if source or sidecar changed."""
    allowed_paths = _derive_sidecar_paths(parquet_path)
    entry: _ThreadIndexConn | None = getattr(_thread_local, "index_conn", None)
    if entry is not None and _thread_conn_matches(entry, parquet_path, source_stat, allowed_paths):
        return entry.con

    _close_thread_connection()
    sidecar_path = _ensure_sidecar(parquet_path, source_stat)
    sidecar_stat = sidecar_path.stat()
    con = sqlite3.connect(_sqlite_ro_uri(sidecar_path), uri=True)
    _thread_local.index_conn = _ThreadIndexConn(
        con=con,
        parquet_path=str(parquet_path),
        source_size=source_stat.st_size,
        source_mtime_ns=source_stat.st_mtime_ns,
        sidecar_path=sidecar_path,
        sidecar_ino=sidecar_stat.st_ino,
        sidecar_mtime_ns=sidecar_stat.st_mtime_ns,
    )
    return con


def _escape_fts5_phrase(normalized_query: str) -> str:
    """Wrap `normalized_query` as a double-quoted FTS5 phrase literal."""
    return '"' + normalized_query.replace('"', '""') + '"'


def _rows_to_products(rows: Sequence[tuple]) -> tuple[Product, ...]:
    return tuple(
        Product(
            name=name,
            brand=brand,
            barcode=barcode,
            kcal_100g=kcal,
            protein_g_100g=protein,
            carbs_g_100g=carbs,
            fat_g_100g=fat,
        )
        for name, brand, barcode, kcal, protein, carbs, fat in rows
    )


def _query_sqlite(con: sqlite3.Connection, normalized_query: str, k: int) -> tuple[Product, ...]:
    """Query the SQLite sidecar using FTS5 trigram for >= 3 chars or `instr` for 1-2 chars."""
    if len(normalized_query) >= 3 and "\x00" not in normalized_query:
        fts_phrase = _escape_fts5_phrase(normalized_query)
        rows = con.execute(_FTS_QUERY_SQL, (fts_phrase, normalized_query, k)).fetchall()
    else:
        rows = con.execute(_SHORT_QUERY_SQL, (normalized_query, k)).fetchall()
    return _rows_to_products(rows)


def _cache_get(key: tuple[str, int, int, str, int]) -> tuple[Product, ...] | None:
    global _cache_hits, _cache_misses
    with _cache_lock:
        value = _search_cache.get(key)
        if value is not None:
            _search_cache.move_to_end(key)
            _cache_hits += 1
            return value
        _cache_misses += 1
        return None


def _cache_put(key: tuple[str, int, int, str, int], value: tuple[Product, ...]) -> None:
    with _cache_lock:
        _search_cache[key] = value
        _search_cache.move_to_end(key)
        while len(_search_cache) > SEARCH_CACHE_MAXSIZE:
            _search_cache.popitem(last=False)


def _stat_parquet() -> os.stat_result | None:
    """Stat `PARQUET_PATH`; raise FileNotFoundError unless `OFF_PARQUET_OPTIONAL=1`."""
    try:
        return PARQUET_PATH.stat()
    except FileNotFoundError:
        # Hard-fail rather than silently degrading: a RAG eval that runs
        # against zero candidates produces a misleading "RAG works"
        # signal. Caller must explicitly opt out with OFF_PARQUET_OPTIONAL=1
        # if they want the silent-fallback path (e.g. unit tests that
        # don't depend on retrieved candidates).
        if os.getenv("OFF_PARQUET_OPTIONAL") == "1":
            log.warning(
                "parquet not found at %s; returning empty results (OFF_PARQUET_OPTIONAL=1)", PARQUET_PATH
            )
            return None
        raise FileNotFoundError(
            f"OFF parquet missing at {PARQUET_PATH}. RAG evaluation requires the "
            f"6.9GB Open Food Facts `openfoodfacts/product-database` `food` split "
            f"parquet (set OFF_PARQUET_PATH or see `suites/nutrition/README.md`), "
            f"or set OFF_PARQUET_OPTIONAL=1 to silently degrade."
        ) from None


def _execute_single_query(
    parquet_path: str,
    normalized_query: str,
    k: int,
    source_stat: os.stat_result | None = None,
) -> tuple[Product, ...]:
    path = Path(parquet_path)
    stat = source_stat if source_stat is not None else path.stat()
    con = _get_read_connection(path, stat)
    return _query_sqlite(con, normalized_query, k)


def _execute_batch_query(
    parquet_path: str,
    normalized_queries: Sequence[str],
    k: int,
    source_stat: os.stat_result | None = None,
) -> dict[str, tuple[Product, ...]]:
    path = Path(parquet_path)
    stat = source_stat if source_stat is not None else path.stat()
    con = _get_read_connection(path, stat)
    return {q: _query_sqlite(con, q, k) for q in normalized_queries}


def _search_cached(
    parquet_path: str,
    normalized_query: str,
    k: int,
    source_stat: os.stat_result | None = None,
) -> tuple[Product, ...]:
    stat = source_stat if source_stat is not None else Path(parquet_path).stat()
    key = (parquet_path, stat.st_size, stat.st_mtime_ns, normalized_query, k)
    cached = _cache_get(key)
    if cached is not None:
        return cached
    result = _execute_single_query(parquet_path, normalized_query, k, stat)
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
    local sidecar queries don't fail transiently.
    """
    normalized = query.strip().lower()
    if not normalized:
        return []
    source_stat = _stat_parquet()
    if source_stat is None or k <= 0:
        return []

    return list(_search_cached(str(PARQUET_PATH), normalized, k, source_stat))


def search_many(queries: Sequence[str], *, k: int = 20) -> dict[str, list[Product]]:
    """Batch-search OFF parquet for multiple queries via the SQLite FTS5 sidecar.

    Normalizes each query with `query.strip().lower()`, serves cached entries
    from the bounded lookup cache, resolves remaining uncached queries against
    this thread's read-only SQLite sidecar connection, populates the cache with
    immutable `tuple[Product, ...]` values, and returns fresh `list[Product]`
    copies keyed by normalized query.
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
    source_stat = _stat_parquet()
    if source_stat is None or k <= 0:
        return {q: [] for q in normalized_queries}

    parquet_path = str(PARQUET_PATH)
    results: dict[str, list[Product]] = {}
    uncached: list[str] = []
    for q in normalized_queries:
        key = (parquet_path, source_stat.st_size, source_stat.st_mtime_ns, q, k)
        cached = _cache_get(key)
        if cached is not None:
            results[q] = list(cached)
        else:
            uncached.append(q)

    if len(uncached) == 1:
        q = uncached[0]
        parsed = _execute_single_query(parquet_path, q, k, source_stat)
        _cache_put((parquet_path, source_stat.st_size, source_stat.st_mtime_ns, q, k), parsed)
        results[q] = list(parsed)
    elif len(uncached) > 1:
        batched = _execute_batch_query(parquet_path, uncached, k, source_stat)
        for q in uncached:
            parsed = batched.get(q, ())
            _cache_put((parquet_path, source_stat.st_size, source_stat.st_mtime_ns, q, k), parsed)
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
