"""Pins how review_quality turns measured rows into a reviewer chain."""

import pytest
import rq_recommend


def row(model, size, catch=1.0, empty=0.0, fp=0.0, timeout=0.0, error=0.0, cost=0.002, p50=1.0, p95=2.0):
    return {
        "model": model,
        "size": size,
        "catch": catch,
        "empty_on_bug": empty,
        "fp_clean": fp,
        "timeout": timeout,
        "error": error,
        "cost": cost,
        "p50": p50,
        "p95": p95,
    }


def both(model, **kw):
    return [row(model, "10k", **kw), row(model, "40k", **kw)]


# The real-reviewer-prompt table in suites/review_quality/results/index.md, 10k then 40k.
PUBLISHED = [
    row("mimo-v2.5 (think off)", "10k", 0.79, 0.21, 0.0, 0.0, 0.0, 0.0025, 10.5, 24.6),
    row("mimo-v2.5 (think off)", "40k", 0.86, 0.07, 0.33, 0.0, 0.05, 0.0072, 13.9, 38.4),
    row("mimo-v2.6-flash (think off)", "10k", 0.79, 0.21, 0.33, 0.0, 0.0, 0.0024, 8.7, 44.2),
    row("mimo-v2.6-flash (think off)", "40k", 0.71, 0.14, 0.17, 0.10, 0.0, 0.0072, 27.5, 44.6),
    row("deepseek-v4.1-flash (think off)", "10k", 1.0, 0.0, 0.50, 0.0, 0.0, 0.0027, 2.9, 5.0),
    row("deepseek-v4.1-flash (think off)", "40k", 0.93, 0.07, 0.0, 0.0, 0.0, 0.0078, 3.8, 5.7),
    row("kimi-k2.7-code", "10k", 0.64, 0.14, 0.33, 0.35, 0.0, 0.0226),
    row("kimi-k2.7-code", "40k", 0.71, 0.14, 0.33, 0.20, 0.0, 0.0527),
    row("longcat-2.0", "10k", 0.29, 0.07, 0.0, 0.70, 0.0, 0.0081),
    row("longcat-2.0", "40k", 0.43, 0.14, 0.0, 0.55, 0.0, 0.0175),
    row("longcat-2.5-preview-free", "10k", 0.50, 0.14, 0.50, 0.15, 0.10, 0.0),
    row("longcat-2.5-preview-free", "40k", 0.57, 0.14, 0.33, 0.30, 0.0, 0.0),
    row("glm-5.2", "10k", 0.43, 0.0, 0.0, 0.60, 0.0, 0.0306),
    row("glm-5.2", "40k", 0.36, 0.0, 0.0, 0.75, 0.0, 0.0779),
    row("hy3", "10k", 0.64, 0.29, 0.0, 0.05, 0.30, 0.0038),
    row("hy3", "40k", 0.36, 0.07, 0.0, 0.20, 0.50, 0.0084),
]
FREE = {"longcat-2.5-preview-free"}


def test_published_real_prompt_table_gives_deepseek_then_both_mimos():
    rec = rq_recommend.recommend(PUBLISHED, FREE)
    assert rec.chain == (
        "deepseek-v4.1-flash (think off)",
        "mimo-v2.5 (think off)",
        "mimo-v2.6-flash (think off)",
    )
    assert "timeout" in rec.rejected["kimi-k2.7-code"]
    assert "error" in rec.rejected["hy3"]
    assert "timeout" in rec.rejected["longcat-2.5-preview-free"]


def test_worst_size_catch_orders_the_chain():
    rows = both("a", catch=0.9) + [row("b", "10k", catch=1.0), row("b", "40k", catch=0.8)]
    assert rq_recommend.recommend(rows, set()).chain == ("a", "b")


def test_ties_on_catch_go_to_fewer_timeouts_then_lower_cost():
    rows = both("slow", timeout=0.05) + both("dear", cost=0.05) + both("cheap", cost=0.001)
    assert rq_recommend.recommend(rows, set()).chain == ("cheap", "dear", "slow")


def test_a_model_measured_at_one_size_only_is_not_eligible():
    rows = both("a") + [row("b", "10k")]
    rec = rq_recommend.recommend(rows, set())
    assert rec.chain == ("a",) and "40k" in rec.rejected["b"]


def test_many_empty_answers_on_defect_diffs_reject_a_model():
    rec = rq_recommend.recommend(both("a") + both("quiet", empty=0.4), set())
    assert rec.chain == ("a",) and "empty" in rec.rejected["quiet"]


def test_a_free_tier_may_lead_but_never_ends_the_chain():
    rows = both("free", catch=1.0) + both("paid", catch=0.8)
    assert rq_recommend.recommend(rows, {"free"}).chain == ("free", "paid")
    rows = both("free", catch=0.8) + both("paid", catch=1.0)
    rec = rq_recommend.recommend(rows, {"free"})
    assert rec.chain == ("paid",) and "paid fallback" in rec.rejected["free"]


def test_no_eligible_paid_model_is_an_error_not_a_free_only_chain():
    with pytest.raises(rq_recommend.NoChain):
        rq_recommend.recommend(both("free") + both("bad", timeout=0.5), {"free"})


def test_render_names_primary_and_fallbacks_with_their_numbers():
    text = rq_recommend.render(rq_recommend.recommend(PUBLISHED, FREE), PUBLISHED)
    assert "primary: deepseek-v4.1-flash (think off)" in text
    assert "fallback 1: mimo-v2.5 (think off)" in text
    assert "catch 93%" in text and "timeout 0%" in text
    assert "p50 2.9 s, p95 5.0 s" in text and "p50 3.8 s, p95 5.7 s" in text
    assert "rejected: hy3 (error" in text


def test_the_published_chain_file_is_the_chain_the_published_table_derives():
    import json
    from pathlib import Path

    import rq_runner

    path = Path(__file__).parent.parent / "suites/review_quality/results/chain.json"
    published = json.loads(path.read_text())
    assert published["chain"] == rq_runner.chain_spec(rq_recommend.recommend(PUBLISHED, FREE))


def test_chain_spec_gives_each_place_its_wire_model_and_request_extras():
    import rq_runner

    spec = rq_runner.chain_spec(rq_recommend.Recommendation(("deepseek-v4.1-flash (think off)", "hy3"), {}))
    assert spec == [
        {
            "name": "deepseek-v4.1-flash (think off)",
            "model": "deepseek-v4.1-flash",
            "extra": {"thinking": {"type": "disabled"}},
        },
        {"name": "hy3", "model": "hy3", "extra": {"response_format": None}},
    ]


def test_chain_out_writes_the_derived_chain_from_stored_rows(tmp_path, monkeypatch, capsys):
    import json

    import rq_runner

    table = [{**r, "n": 20, "reviews_per_month": None} for r in PUBLISHED]
    monkeypatch.setattr(rq_runner, "summarize", lambda rows: table)
    rows = tmp_path / "rows.json"
    rows.write_text("[]")
    out = tmp_path / "chain.json"
    monkeypatch.setattr("sys.argv", ["rq_runner", "--rows", str(rows), "--chain-out", str(out)])
    rq_runner.main()
    chain = json.loads(out.read_text())["chain"]
    assert [p["name"] for p in chain] == list(rq_recommend.recommend(PUBLISHED, FREE).chain)
    assert "primary: deepseek-v4.1-flash (think off)" in capsys.readouterr().out


def test_tied_models_and_rejected_order_are_invariant_to_row_permutations():
    import itertools

    import rq_runner

    models = ["model-c", "model-a", "model-b"]
    rejected_models = ["bad-z", "bad-a"]
    summary_groups = [both(m, catch=0.9, timeout=0.0, cost=0.005) for m in models] + [
        both(m, catch=0.2, timeout=0.0, cost=0.005) for m in rejected_models
    ]
    baseline = rq_recommend.recommend([r for g in summary_groups for r in g], set())
    assert baseline.chain == ("model-a", "model-b", "model-c")
    assert list(baseline.rejected) == ["bad-a", "bad-z"]

    for perm in itertools.permutations(models):
        permuted = [r for m in perm for r in both(m, catch=0.9, timeout=0.0, cost=0.005)] + [
            r for m in reversed(rejected_models) for r in both(m, catch=0.2, timeout=0.0, cost=0.005)
        ]
        rec = rq_recommend.recommend(permuted, set())
        assert rec == baseline

    raw_a = [
        {
            "model": m,
            "kind": "off_by_one",
            "size": size,
            "status": "ok",
            "caught": True,
            "fp": 0,
            "seconds": 2.0,
            "cost": 0.002,
        }
        for m in ("deepseek-v4.1-flash (think off)", "glm-5.2")
        for size in ("10k", "40k")
    ]
    raw_b = list(reversed(raw_a))
    assert rq_runner.report(raw_a) == rq_runner.report(raw_b)


@pytest.mark.parametrize("field", ["catch", "empty_on_bug", "timeout", "error", "cost"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_metrics_are_rejected_with_explicit_reason(field, bad_value):
    bad_rows = [row("broken", "10k"), row("broken", "40k")]
    bad_rows[1][field] = bad_value
    rec = rq_recommend.recommend(both("good") + bad_rows, set())
    assert rec.chain == ("good",)
    assert "broken" in rec.rejected
    assert "non-finite" in rec.rejected["broken"]


def test_v2_policy_rejects_high_fp_clean_model_and_breaks_catch_ties_by_lower_fp():
    rows = (
        both("noisy-all-fp", catch=1.0, fp=1.0, cost=0.001)
        + both("over-limit-fp", catch=1.0, fp=0.30, cost=0.001)
        + [
            row("higher-fp", "10k", catch=0.90, fp=0.05, cost=0.001),
            row("higher-fp", "40k", catch=0.90, fp=0.20, cost=0.001),
        ]
        + [
            row("lower-fp", "10k", catch=0.90, fp=0.10, cost=0.005),
            row("lower-fp", "40k", catch=0.90, fp=0.10, cost=0.005),
        ]
    )
    rec = rq_recommend.recommend(rows, set(), policy="v2")
    assert rec.chain == ("lower-fp", "higher-fp")
    assert "FP on clean 100%" in rec.rejected["noisy-all-fp"]
    assert "FP on clean 30%" in rec.rejected["over-limit-fp"]


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_v2_policy_rejects_non_finite_fp_clean(bad_value):
    bad_rows = [row("broken", "10k", fp=0.0), row("broken", "40k", fp=bad_value)]
    rec = rq_recommend.recommend(both("good", fp=0.05) + bad_rows, set(), policy="v2")
    assert rec.chain == ("good",)
    assert "non-finite FP on clean" in rec.rejected["broken"]


def test_runner_version_selection_and_rows_version_inference(tmp_path, monkeypatch, capsys):
    import json

    import rq_runner

    monkeypatch.setattr("sys.argv", ["rq_runner", "--corpus-version", "v2"])
    assert rq_runner._args().corpus_version == "v2"
    monkeypatch.setattr("sys.argv", ["rq_runner", "--corpus-version", "v1"])
    assert rq_runner._args().corpus_version == "v1"

    # Stored v2 rows trigger v2 FP-aware policy automatically
    v2_rows = []
    for size in ("10k", "40k"):
        v2_rows.append(
            {
                "model": "deepseek-v4.1-flash (think off)",
                "kind": "off_by_one",
                "size": size,
                "version": "v2",
                "status": "ok",
                "caught": True,
                "fp": 0,
                "seconds": 2.0,
                "cost": 0.002,
            }
        )
        v2_rows.append(
            {
                "model": "deepseek-v4.1-flash (think off)",
                "kind": "clean",
                "size": size,
                "version": "v2",
                "status": "ok",
                "caught": False,
                "fp": 1,
                "seconds": 2.0,
                "cost": 0.002,
            }
        )
    rows_file = tmp_path / "v2_rows.json"
    rows_file.write_text(json.dumps(v2_rows))
    monkeypatch.setattr("sys.argv", ["rq_runner", "--rows", str(rows_file)])
    rq_runner.main()
    out = capsys.readouterr().out
    assert "no recommendation" in out

    # Explicit --corpus-version v1 overrides to v1 policy on the same rows
    monkeypatch.setattr("sys.argv", ["rq_runner", "--rows", str(rows_file), "--corpus-version", "v1"])
    rq_runner.main()
    out_v1 = capsys.readouterr().out
    assert "primary: deepseek-v4.1-flash (think off)" in out_v1
