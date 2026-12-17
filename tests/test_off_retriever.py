"""Tests for Open Food Facts product parsing.

These run with no network and no 6.9GB parquet: `_parse_product` is the pure
boundary between whatever the OFF API returns and what gets injected into a
model prompt. The RAG arm's headline result (RAG made accuracy worse) depends
on candidates being formatted the way the runs actually formatted them.
"""

from __future__ import annotations

from off_retriever import Product, _coerce_float, _parse_product


def _raw(**over):
    base = {
        "product_name": "Greek Yogurt",
        "brands": "Fage",
        "code": "5201054000000",
        "nutriments": {
            "energy-kcal_100g": 97,
            "proteins_100g": 9.0,
            "carbohydrates_100g": 4.0,
            "fat_100g": 5.0,
        },
    }
    base.update(over)
    return base


def test_parses_a_well_formed_product():
    p = _parse_product(_raw())
    assert p == Product(
        name="Greek Yogurt",
        brand="Fage",
        barcode="5201054000000",
        kcal_100g=97.0,
        protein_g_100g=9.0,
        carbs_g_100g=4.0,
        fat_g_100g=5.0,
    )


def test_product_without_a_name_is_dropped():
    assert _parse_product(_raw(product_name="")) is None
    assert _parse_product(_raw(product_name="   ")) is None


def test_product_without_usable_energy_is_dropped():
    # A candidate with no kcal teaches the model nothing and costs context.
    assert _parse_product(_raw(nutriments={"energy-kcal_100g": 0})) is None
    assert _parse_product(_raw(nutriments={})) is None


def test_english_name_is_used_as_a_fallback():
    raw = _raw(product_name="")
    raw["product_name_en"] = "Plain Yogurt"
    assert _parse_product(raw).name == "Plain Yogurt"


def test_list_valued_name_takes_the_first_entry():
    # Search-A-Licious returns some fields as lists where the v2 API returned
    # scalars; parsing must survive both shapes.
    assert _parse_product(_raw(product_name=["Skyr", "Skyr Nature"])).name == "Skyr"


def test_list_valued_brands_are_joined():
    assert _parse_product(_raw(brands=["Fage", "Total"])).brand == "Fage, Total"


def test_missing_brand_degrades_to_a_placeholder_not_a_crash():
    assert _parse_product(_raw(brands=None)).brand.strip() == "--"
    assert _parse_product(_raw(brands=[])).brand.strip() == "--"


def test_barcode_falls_back_to_underscore_id():
    raw = _raw(code=None)
    raw["_id"] = "0000000000017"
    assert _parse_product(raw).barcode == "0000000000017"


def test_string_nutrients_are_coerced():
    # OFF nutrient fields arrive as str/int/float/None interchangeably.
    p = _parse_product(_raw(nutriments={"energy-kcal_100g": "97", "proteins_100g": "9.0"}))
    assert p.kcal_100g == 97.0
    assert p.protein_g_100g == 9.0
    assert p.carbs_g_100g == 0.0


def test_coerce_float_swallows_junk_rather_than_raising():
    assert _coerce_float(None) == 0.0
    assert _coerce_float("not a number") == 0.0
    assert _coerce_float([1, 2]) == 0.0
    assert _coerce_float("3.5") == 3.5


def test_prompt_line_is_single_line_and_ascii():
    # This string goes straight into the model's context window; a stray
    # newline would corrupt the candidate block's structure.
    line = _parse_product(_raw()).to_prompt_line()
    assert "\n" not in line
    line.encode("ascii")
    assert "5201054000000" in line
    assert "97 kcal" in line


def test_search_reuses_pooled_httpx_client_across_repeated_calls(monkeypatch):
    import httpx
    import nutribench_http
    import off_retriever

    nutribench_http.close_http_client()
    created: list[httpx.Client] = []
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(200, json={"hits": [_raw()]}, request=request)

    real_client = httpx.Client

    def make_client() -> httpx.Client:
        c = real_client(transport=httpx.MockTransport(handler))
        created.append(c)
        return c

    monkeypatch.setattr(nutribench_http.httpx, "Client", make_client)
    try:
        first = off_retriever.search("yogurt", k=5)
        second = off_retriever.search("greek yogurt", k=5)
    finally:
        nutribench_http.close_http_client()

    assert len(created) == 1
    assert len(seen_requests) == 2
    assert all(req.headers.get("User-Agent") == off_retriever.OFF_USER_AGENT for req in seen_requests)
    assert len(first) == 1 and first[0].name == "Greek Yogurt"
    assert len(second) == 1 and second[0].name == "Greek Yogurt"


def test_search_retries_transient_failure_and_returns_empty_list(monkeypatch):
    import http_client
    import httpx
    import nutribench_http
    import off_retriever

    nutribench_http.close_http_client()
    sleeps: list[float] = []
    attempts = 0
    monkeypatch.setattr(http_client.time, "sleep", sleeps.append)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("timed out", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(off_retriever, "get_http_client", lambda: client)
    try:
        result = off_retriever.search("chicken", k=5, retries=2)
    finally:
        client.close()

    assert result == []
    assert attempts == 3
    assert sleeps == [1.0, 2.0]


def test_search_does_not_retry_non_retryable_http_status_and_returns_empty_list(monkeypatch):
    import http_client
    import httpx
    import off_retriever

    sleeps: list[float] = []
    attempts = 0
    monkeypatch.setattr(http_client.time, "sleep", sleeps.append)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(404, content=b"not found", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(off_retriever, "get_http_client", lambda: client)
    try:
        result = off_retriever.search("chicken", k=5, retries=2)
    finally:
        client.close()

    assert result == []
    assert attempts == 1
    assert sleeps == []
