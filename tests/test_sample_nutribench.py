"""Unit tests for the stratified NutriBench sampler.

NOTE: `eval_prompts_nutribench.csv` is verbatim third-party benchmark data
and is hash-locked by its sidecar. It contains non-ASCII characters (curly
apostrophes) on purpose. Do NOT "fix" them -- `test_csv_matches_sidecar_metadata`
below is what catches you if you do.

Stratification invariants below come from the original sampler review.

Stratification invariants:
  - >=6 distinct countries
  - both 'metric' AND 'natural' serving styles present
  - same seed -> same row hashes (deterministic)
  - different seed -> at least some hashes differ
"""

from __future__ import annotations

from pathlib import Path

import pytest

# `suites/nutrition/scripts` is on sys.path via [tool.pytest.ini_options]
# pythonpath in pyproject.toml -- the same directories promptfoo resolves
# providers against, so tests and real runs import the identical modules.
_SUITE = Path(__file__).resolve().parent.parent / "suites" / "nutrition"
_DATA = _SUITE / "data" / "nutribench" / "v2" / "*.parquet"


@pytest.fixture(scope="module")
def parquet_glob() -> str:
    """Skip these tests if NutriBench parquets aren't available locally."""
    import glob

    if not glob.glob(str(_DATA)):
        pytest.skip("NutriBench v2 parquet not present (gitignored ~2MB dataset)")
    return str(_DATA)


def test_sampler_default_layout(parquet_glob):
    """30 rows, >=6 distinct countries, both serving styles."""
    from sample_nutribench import sample

    rows, metadata = sample(seed=17, total_rows=30, source_glob=parquet_glob)
    assert len(rows) == 30
    assert metadata["seed"] == 17
    assert metadata["total_rows"] == 30

    countries = {r["country"] for r in rows}
    assert len(countries) >= 6, f"Need >=6 countries, got {len(countries)}: {countries}"

    serving = {r["serving_type"] for r in rows}
    assert serving == {"metric", "natural"}, f"Need both serving styles, got {serving}"


def test_sampler_deterministic_same_seed(parquet_glob):
    """Same seed -> same row_hashes (cross-run reproducibility)."""
    from sample_nutribench import sample

    _, m1 = sample(seed=42, total_rows=30, source_glob=parquet_glob)
    _, m2 = sample(seed=42, total_rows=30, source_glob=parquet_glob)
    assert m1["row_hashes"] == m2["row_hashes"]


def test_sampler_different_seed_differs(parquet_glob):
    """Different seed -> at least some hashes differ (stratified, not full
    overlap). Same total + plan but different ordering of rows in each
    stratum."""
    from sample_nutribench import sample

    _, m1 = sample(seed=17, total_rows=30, source_glob=parquet_glob)
    _, m2 = sample(seed=42, total_rows=30, source_glob=parquet_glob)
    h1 = set(m1["row_hashes"])
    h2 = set(m2["row_hashes"])
    overlap = h1 & h2
    assert len(overlap) < 30, "Different seeds produced identical sample"


def test_sampler_seed_17_first_hash_locked(parquet_glob):
    """Cross-machine determinism anchor (codex review internal ref 453 round 1, B):
    seed=17 always produces the same first-row hash. If duckdb's MD5
    ordering ever changes across versions, this fires. Update
    EXPECTED_SEED_17_FIRST_HASH only when the canonical fixture
    intentionally moves."""
    from sample_nutribench import EXPECTED_SEED_17_FIRST_HASH, sample

    _, metadata = sample(seed=17, total_rows=30, source_glob=parquet_glob)
    assert metadata["row_hashes"][0] == EXPECTED_SEED_17_FIRST_HASH


def test_csv_matches_sidecar_metadata():
    """Live drift check (codex review internal ref 453 round 1, C): the checked-in
    CSV must match the row_hashes in the sidecar JSON. Detects
    accidental edits to either file. Runs even without the parquet  --
    just reads the two checked-in artifacts."""
    import json

    from sample_nutribench import hashes_for_csv

    csv_path = _SUITE / "eval_prompts_nutribench.csv"
    metadata_path = _SUITE / "eval_prompts_nutribench.metadata.json"
    if not csv_path.exists() or not metadata_path.exists():
        pytest.skip("checked-in CSV or sidecar missing")

    expected = json.loads(metadata_path.read_text())["row_hashes"]
    actual = hashes_for_csv(csv_path)
    assert actual == expected, (
        f"Drift detected between {csv_path.name} and {metadata_path.name}. "
        f"Re-run suites/nutrition/scripts/sample_nutribench.py with the recorded seed."
    )


def test_sampler_rejects_unsupported_total_rows(parquet_glob):
    """Codex review internal ref 453 round 1, D: small/non-canonical totals could
    yield negative usa_natural counts or fewer than 6 distinct
    countries. Sampler now rejects values not in SUPPORTED_TOTAL_ROWS."""
    from sample_nutribench import sample

    with pytest.raises(ValueError, match="not a supported total"):
        sample(seed=17, total_rows=12, source_glob=parquet_glob)


def _write_synthetic_nutribench_parquet(path: Path) -> None:
    """Write a minimal NutriBench-shaped parquet fixture using DuckDB."""
    import duckdb

    rows: list[tuple[str, float, float, float, float, str, str]] = []
    for country in ("BRA", "CAN", "DEU", "FRA", "GBR", "JPN", "ZMB"):
        for idx in range(5):
            rows.append(
                (
                    f"{country} meal {idx}",
                    300.0 + idx * 10,
                    20.0 + idx,
                    30.0 + idx,
                    10.0 + idx,
                    country,
                    "metric",
                )
            )
    for serving_type in ("metric", "natural"):
        for idx in range(5):
            rows.append(
                (
                    f"USA {serving_type} meal {idx}",
                    400.0 + idx * 10,
                    25.0 + idx,
                    40.0 + idx,
                    12.0 + idx,
                    "USA",
                    serving_type,
                )
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE meals (
            meal_description VARCHAR,
            energy DOUBLE,
            protein DOUBLE,
            carb DOUBLE,
            fat DOUBLE,
            country VARCHAR,
            serving_type VARCHAR
        )
        """
    )
    con.executemany("INSERT INTO meals VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute("COPY meals TO ? (FORMAT PARQUET)", [str(path)])


def test_sampler_source_glob_blocks_sql_injection(tmp_path: Path):
    """Quote-breaking source_glob with an injected COPY statement must not
    execute SQL or create the canary file."""
    import duckdb
    from sample_nutribench import sample

    dummy_parquet = tmp_path / "dummy.parquet"
    _write_synthetic_nutribench_parquet(dummy_parquet)
    canary_file = tmp_path / "sqli_canary.csv"

    injected_glob = (
        f"{dummy_parquet}') WHERE 1=0 GROUP BY country); "  # noqa: S608 -- intentional SQLi test payload
        f"COPY (SELECT 'SQLI_CANARY_MARKER') TO '{canary_file}'; "
        f"SELECT country FROM (SELECT country, COUNT(*) as n FROM read_parquet('{dummy_parquet}"
    )

    with pytest.raises(duckdb.IOException):
        sample(seed=17, total_rows=30, source_glob=injected_glob)

    assert not canary_file.exists()


def test_sampler_handles_single_quote_in_source_glob_path(tmp_path: Path):
    """Legitimate paths containing single quotes/apostrophes work safely."""
    from sample_nutribench import sample

    quoted_dir = tmp_path / "chef's_data"
    parquet_path = quoted_dir / "train.parquet"
    _write_synthetic_nutribench_parquet(parquet_path)

    rows, metadata = sample(seed=17, total_rows=30, source_glob=str(quoted_dir / "*.parquet"))
    assert len(rows) == 30
    assert metadata["seed"] == 17
    assert metadata["total_rows"] == 30
    assert len({r["country"] for r in rows}) == 7
    assert {r["serving_type"] for r in rows} == {"metric", "natural"}


def test_sampler_synthetic_determinism_matches_literal_md5(tmp_path: Path):
    """Parameterized CONCAT(..., ?) with str(seed) produces the exact same
    deterministic ordering and hashes as literal interpolation."""
    import duckdb
    from sample_nutribench import sample

    parquet_path = tmp_path / "train.parquet"
    _write_synthetic_nutribench_parquet(parquet_path)

    rows_a, meta_a = sample(seed=17, total_rows=30, source_glob=str(parquet_path))
    rows_b, meta_b = sample(seed=17, total_rows=30, source_glob=str(parquet_path))
    assert meta_a["row_hashes"] == meta_b["row_hashes"]

    # Confirm DuckDB computes identical MD5 for CONCAT(val, ?) with str(seed)
    # vs literal CONCAT(val, '17').
    con = duckdb.connect()
    literal_md5 = con.execute("SELECT MD5(CONCAT('ZMB', '17'))").fetchone()[0]
    param_md5 = con.execute("SELECT MD5(CONCAT('ZMB', ?))", [str(17)]).fetchone()[0]
    assert param_md5 == literal_md5
    assert len(rows_a) == 30
