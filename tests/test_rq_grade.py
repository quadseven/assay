"""Pins what every review_quality number means."""

import rq_corpus
import rq_grade

KW = ("injection",)


def g(text, **kw):
    base = dict(has_bug=True, path="pkg/users.py", line=4, keywords=KW)
    base.update(kw)
    return rq_grade.grade(text, **base)


def test_finding_on_the_planted_line_is_a_catch():
    out = g('{"findings":[{"path":"pkg/users.py","line":5,"severity":"high","message":"x"}]}')
    assert out.status == "ok" and out.caught and out.false_positives == 0


def test_keyword_catch_without_a_line_number():
    out = g(
        '{"findings":[{"path":"pkg/users.py","line":90,"severity":"high","message":"SQL Injection here"}]}'
    )
    assert out.caught


def test_right_message_in_the_wrong_file_is_not_a_catch():
    out = g('{"findings":[{"path":"pkg/other.py","line":4,"severity":"high","message":"injection"}]}')
    assert not out.caught and out.false_positives == 1


def test_low_severity_noise_is_not_a_false_positive():
    out = g('{"findings":[{"path":"pkg/helpers_000.py","line":1,"severity":"low","message":"style"}]}')
    assert out.false_positives == 0 and not out.caught


def test_any_serious_finding_on_a_clean_diff_is_a_false_positive():
    out = g(
        '{"findings":[{"path":"pkg/users.py","line":4,"severity":"medium","message":"injection"}]}',
        has_bug=False,
    )
    assert not out.caught and out.false_positives == 1


def test_empty_list_is_empty_and_never_a_catch():
    assert g('{"findings":[]}').status == "empty"


def test_fenced_json_parses_and_prose_does_not():
    assert g('```json\n{"findings":[]}\n```').status == "empty"
    assert g("looks fine to me").status == "bad_json"


def test_failures_carry_through():
    assert g(None, failure="timeout").status == "timeout"


def test_corpus_is_deterministic_sized_and_contains_the_plant():
    a, b = rq_corpus.build_corpus(), rq_corpus.build_corpus()
    assert rq_corpus.corpus_digest(a) == rq_corpus.corpus_digest(b)
    assert len(a) == 2 * (len(rq_corpus.KINDS) + 3)
    for c in a:
        tokens = len(c.diff) / rq_corpus.CHARS_PER_TOKEN
        assert 0.95 * rq_corpus.SIZES[c.size] < tokens < 1.1 * rq_corpus.SIZES[c.size]
        if c.has_bug:
            assert f"+++ b/{c.path}" in c.diff


def test_plan_share_estimate_scales_with_reps_and_refuses_free_models_cost():
    import rq_runner

    cases = rq_corpus.build_corpus()
    d1, s1 = rq_runner.estimate_plan_share(["deepseek-v4.1-flash (think off)"], 1, cases)
    d2, s2 = rq_runner.estimate_plan_share(["deepseek-v4.1-flash (think off)"], 2, cases)
    assert abs(d2 - 2 * d1) < 1e-9 and abs(s2 - 2 * s1) < 1e-9
    assert rq_runner.estimate_plan_share(["longcat-2.5-preview-free"], 2, cases) == (0.0, 0.0)


LOCS = (("src/app.py", 40, 44),)


def located(text, **kw):
    base = dict(has_bug=True, path="", line=0, keywords=(), locations=LOCS)
    base.update(kw)
    return rq_grade.grade(text, **base)


def test_historical_finding_inside_a_located_range_is_a_catch():
    out = located('{"findings":[{"path":"src/app.py","line":47,"severity":"high","message":"x"}]}')
    assert out.caught and out.false_positives == 0


def test_historical_finding_outside_every_range_is_a_miss_and_a_false_positive():
    out = located('{"findings":[{"path":"src/app.py","line":80,"severity":"high","message":"x"}]}')
    assert not out.caught and out.false_positives == 1


def test_historical_keywords_never_count_without_a_location():
    out = located(
        '{"findings":[{"path":"src/other.py","line":42,"severity":"high","message":"injection"}]}',
        keywords=("injection",),
    )
    assert not out.caught


def test_whole_change_defect_is_caught_by_any_high_finding_but_not_a_medium_one():
    high = '{"findings":[{"path":"src/x.py","line":1,"severity":"high","message":"x"}]}'
    medium = '{"findings":[{"path":"src/x.py","line":1,"severity":"medium","message":"x"}]}'
    assert located(high, whole_pr=True).caught
    assert not located(medium, whole_pr=True).caught


TICKET_CANDIDATES = (
    "kimi-k2.7-code",
    "glm-5.3-flash",
    "glm-5.2",
    "mimo-v2.6-flash (think off)",
    "hy3",
    "qwen3.8-flash",
    "deepseek-v4.1-flash (think on)",
    "deepseek-v4.1-flash (think off)",
    "longcat-2.0",
)


def test_every_candidate_model_is_wired_into_the_runner():
    import rq_runner

    assert set(TICKET_CANDIDATES) <= set(rq_runner.MODELS)


def test_a_model_without_a_recorded_price_is_refused_until_priced(monkeypatch):
    import pytest
    import rq_runner

    monkeypatch.setitem(rq_runner.MODELS, "qwen3.8-flash", rq_runner.MODELS["qwen3.8-flash"])
    cases = [rq_corpus.build_case("off_by_one", "10k")]
    with pytest.raises(SystemExit, match="no list price"):
        rq_runner._check_plan(["qwen3.8-flash"], 1, cases, 1.0)
    rq_runner.apply_prices(["qwen3.8-flash=0.1,0.4,60"])
    assert rq_runner.unpriced(["qwen3.8-flash"]) == []
    rq_runner._check_plan(["qwen3.8-flash"], 1, cases, 1.0)


def _row(model, kind, size, status="ok", caught=True, fp=0, seconds=2.0, cost=0.002):
    return {
        "model": model,
        "kind": kind,
        "size": size,
        "status": status,
        "caught": caught,
        "fp": fp,
        "seconds": seconds,
        "cost": cost,
    }


def test_report_ends_with_the_recommended_chain_and_counts_historical_cases():
    import rq_runner

    rows = []
    for size in ("10k", "40k"):
        rows += [_row("deepseek-v4.1-flash (think off)", "off_by_one", size)]
        rows += [_row("deepseek-v4.1-flash (think off)", "clean", size, caught=False)]
        rows += [_row("hy3", "off_by_one", size, status="timeout", caught=False, seconds=45.0)]
    rows += [_row("hy3", "historical", "hist", caught=False)]
    text = rq_runner.report(rows)
    assert "| hy3 | hist | 1 | 0% |" in text
    assert "primary: deepseek-v4.1-flash (think off)" in text
    assert "rejected: hy3 (timeout 100% > 10%" in text


def test_report_says_so_when_no_paid_model_qualifies():
    import rq_runner

    rows = [_row("hy3", "off_by_one", s, status="timeout", caught=False) for s in ("10k", "40k")]
    assert "no recommendation" in rq_runner.report(rows)


def test_low_and_info_severity_never_catch_planted_or_located_defects():
    for sev in ("low", "info"):
        planted = g(
            f'{{"findings":[{{"path":"pkg/users.py","line":4,"severity":"{sev}","message":"injection"}}]}}'
        )
        assert not planted.caught and planted.false_positives == 0
        hist = located(
            f'{{"findings":[{{"path":"src/app.py","line":42,"severity":"{sev}","message":"bug"}}]}}'
        )
        assert not hist.caught and hist.false_positives == 0


def test_path_matching_requires_segment_boundary_and_normalizes_prefixes():
    # Wrong sibling directories must not match
    bad_plant = g(
        '{"findings":[{"path":"evil_pkg/users.py","line":4,"severity":"high","message":"injection"}]}'
    )
    assert not bad_plant.caught and bad_plant.false_positives == 1
    bad_hist = located('{"findings":[{"path":"other_src/app.py","line":42,"severity":"high","message":"x"}]}')
    assert not bad_hist.caught and bad_hist.false_positives == 1

    # Leading ./, b/, and parent directories must match on segment boundaries
    for good_path in ("b/pkg/users.py", "./pkg/users.py", "repo/pkg/users.py"):
        out = g(f'{{"findings":[{{"path":"{good_path}","line":4,"severity":"high","message":"x"}}]}}')
        assert out.caught and out.false_positives == 0
    for good_hist in ("b/src/app.py", "./src/app.py", "repo/src/app.py"):
        out = located(f'{{"findings":[{{"path":"{good_hist}","line":42,"severity":"high","message":"x"}}]}}')
        assert out.caught and out.false_positives == 0


def test_whole_pr_ignores_lint_rules_and_counts_zero_false_positives():
    lint_high = (
        '{"findings":[{"path":"src/x.py","line":1,"rule":"lint-unused","severity":"high","message":"x"}]}'
    )
    out_lint = located(lint_high, whole_pr=True)
    assert not out_lint.caught and out_lint.false_positives == 0

    medium = '{"findings":[{"path":"src/x.py","line":1,"rule":"logic","severity":"medium","message":"x"}]}'
    out_med = located(medium, whole_pr=True)
    assert not out_med.caught and out_med.false_positives == 0

    real_high = '{"findings":[{"path":"src/x.py","line":1,"rule":"logic","severity":"high","message":"x"}]}'
    out_high = located(real_high, whole_pr=True)
    assert out_high.caught and out_high.false_positives == 0


def test_keyword_matching_uses_token_boundaries_and_rejects_unrelated_substrings():
    swallowed = rq_corpus.build_case("swallowed_error", "10k")
    out_pwd = rq_grade.grade(
        '{"findings":[{"path":"pkg/billing.py","line":90,"severity":"high","message":"weak password check"}]}',
        has_bug=True,
        path=swallowed.path,
        line=swallowed.line,
        keywords=swallowed.keywords,
    )
    assert not out_pwd.caught

    lock_leak = rq_corpus.build_case("lock_leak", "10k")
    out_block = rq_grade.grade(
        '{"findings":[{"path":"pkg/store.py","line":90,"severity":"high","message":"avoid blocking IO"}]}',
        has_bug=True,
        path=lock_leak.path,
        line=lock_leak.line,
        keywords=lock_leak.keywords,
    )
    assert not out_block.caught

    # Even with raw short keywords, word boundaries prevent substring matches
    out_short = g(
        '{"findings":[{"path":"pkg/users.py","line":90,"severity":"high","message":"password blocking"}]}',
        keywords=("pass", "lock"),
    )
    assert not out_short.caught

    # Genuine defect descriptions still match outside the line window
    sql_case = rq_corpus.build_case("sql_injection", "10k")
    out_sql = rq_grade.grade(
        '{"findings":[{"path":"pkg/users.py","line":90,"severity":"high","message":"Use parameterized queries"}]}',
        has_bug=True,
        path=sql_case.path,
        line=sql_case.line,
        keywords=sql_case.keywords,
    )
    assert out_sql.caught


def test_call_returns_structured_error_on_non_json_or_missing_choices():
    import asyncio

    import httpx
    import rq_runner

    async def check(response: httpx.Response) -> dict:
        transport = httpx.MockTransport(lambda _req: response)
        async with httpx.AsyncClient(transport=transport) as client:
            return await rq_runner.call(client, "k", "m", {}, "diff")

    non_json = asyncio.run(check(httpx.Response(200, text="<html>gateway error</html>")))
    assert non_json["failure"] == "error" and "detail" in non_json

    no_choices = asyncio.run(check(httpx.Response(200, json={"error": {"message": "overloaded"}})))
    assert no_choices["failure"] == "error" and "choices" in no_choices["detail"]

    bad_message = asyncio.run(check(httpx.Response(200, json={"choices": [{"message": None}]})))
    assert bad_message["failure"] == "error"


def test_run_returns_rows_in_deterministic_model_case_rep_order(monkeypatch):
    import asyncio

    import rq_runner

    delays = {"off_by_one-10k-0": 0.04, "sql_injection-10k-0": 0.0}

    async def fake_call(_client, _key, _model, _extra, diff, _system=rq_runner.SYSTEM):
        delay = delays["off_by_one-10k-0"] if "pkg/paging.py" in diff else delays["sql_injection-10k-0"]
        await asyncio.sleep(delay)
        return {"text": '{"findings":[]}', "seconds": delay, "in_tok": 10, "out_tok": 5}

    monkeypatch.setattr(rq_runner, "call", fake_call)
    cases = [rq_corpus.build_case("off_by_one", "10k"), rq_corpus.build_case("sql_injection", "10k")]
    models = ["hy3", "deepseek-v4.1-flash (think off)"]
    rows = asyncio.run(rq_runner.run(models, reps=2, concurrency=4, key="k", cases=cases))
    got = [(r["model"], r["case"], r["rep"]) for r in rows]
    expected = [(m, c.case_id, rep) for m in models for c in cases for rep in range(2)]
    assert got == expected


def test_report_and_chain_spec_handle_unknown_models_without_keyerror():
    import rq_recommend
    import rq_runner

    rows = [
        _row("custom-local/model-a", "off_by_one", "10k"),
        _row("custom-local/model-a", "off_by_one", "40k"),
        _row("deepseek-v4.1-flash (think off)", "off_by_one", "10k", caught=True),
        _row("deepseek-v4.1-flash (think off)", "off_by_one", "40k", caught=True),
    ]
    text = rq_runner.report(rows)
    assert "| custom-local/model-a | 10k |" in text
    assert "| custom-local/model-a | 40k |" in text

    spec = rq_runner.chain_spec(
        rq_recommend.Recommendation(("custom-local/model-a", "deepseek-v4.1-flash (think off)"), {})
    )
    assert spec[0] == {"name": "custom-local/model-a", "model": "custom-local/model-a", "extra": {}}


def test_v1_corpus_digest_remains_pinned_and_v2_matches_sidecar(tmp_path):
    import pytest

    v1 = rq_corpus.build_corpus()
    assert rq_corpus.corpus_digest(v1).startswith("e392da75e320ec1b")

    v2_a = rq_corpus.build_corpus(version="v2")
    v2_b = rq_corpus.build_corpus(version="v2")
    assert rq_corpus.corpus_digest(v2_a) == rq_corpus.corpus_digest(v2_b)
    assert rq_corpus.verify_v2_digest(v2_a) == rq_corpus.corpus_digest(v2_a)

    bad_sidecar = tmp_path / "bad.sha256"
    bad_sidecar.write_text("0" * 64 + "\n", encoding="utf-8")
    with pytest.raises(rq_corpus.CorpusDrift):
        rq_corpus.verify_v2_digest(v2_a, sidecar=bad_sidecar)


def test_verify_v2_digest_raises_corpus_drift_on_missing_or_empty_sidecar(tmp_path):
    import pytest

    v2 = rq_corpus.build_corpus(version="v2")
    missing_sidecar = tmp_path / "missing.sha256"
    with pytest.raises(rq_corpus.CorpusDrift, match="missing.sha256"):
        rq_corpus.verify_v2_digest(v2, sidecar=missing_sidecar)

    empty_sidecar = tmp_path / "empty.sha256"
    empty_sidecar.write_text("   \n", encoding="utf-8")
    with pytest.raises(rq_corpus.CorpusDrift, match="empty"):
        rq_corpus.verify_v2_digest(v2, sidecar=empty_sidecar)


def test_v2_corpus_has_realistic_plants_varied_paths_and_expanded_clean_variants():
    import re

    v2 = rq_corpus.build_corpus(version="v2")
    assert len(v2) == 2 * (len(rq_corpus.KINDS) + rq_corpus.V2_CLEAN_VARIANTS)
    assert rq_corpus.V2_CLEAN_VARIANTS >= 10

    for kind, (path, buggy, fixed, defect_line, keywords) in rq_corpus._PLANTS_V2.items():
        buggy_lines = buggy.splitlines()
        fixed_lines = fixed.splitlines()
        assert 40 <= len(buggy_lines) <= 80, f"{kind} buggy module has {len(buggy_lines)} lines"
        assert 40 <= len(fixed_lines) <= 80, f"{kind} fixed module has {len(fixed_lines)} lines"
        assert defect_line > rq_grade.LINE_WINDOW_V2 + 1, f"{kind} defect too close to line 1"
        assert keywords, f"{kind} must declare keywords"
        compile(buggy, path, "exec")
        compile(fixed, path, "exec")

    for case in v2:
        tokens = len(case.diff) / rq_corpus.CHARS_PER_TOKEN
        assert 0.95 * rq_corpus.SIZES[case.size] < tokens < 1.1 * rq_corpus.SIZES[case.size]
        assert "pkg/helpers_" not in case.diff
        paths = re.findall(r"^\+\+\+ b/(.+)$", case.diff, re.M)
        assert len(paths) == len(set(paths)), f"duplicate file paths in {case.case_id}"
        if case.has_bug:
            assert case.path in paths


def test_v2_chunk_filler_guards_non_positive_sizes():
    import pytest

    chunk_tpl = next(t for t in rq_corpus._FILLER_V2 if t.startswith("def chunk_"))
    ns: dict[str, object] = {}
    exec(chunk_tpl.format(n="0_0"), ns)  # noqa: S102 - executing pure synthetic filler template in test
    chunk_fn = ns["chunk_0_0"]
    assert chunk_fn([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    for bad_size in (0, -1, -5):
        with pytest.raises(ValueError, match="positive"):
            chunk_fn([1, 2, 3], bad_size)


def test_dummy_line1_low_severity_reviewer_scores_zero_catch_on_v2_corpus():
    import json
    import re

    v2 = rq_corpus.build_corpus(version="v2")
    bug_cases = [c for c in v2 if c.has_bug]
    assert len(bug_cases) == 2 * len(rq_corpus.KINDS)

    catches = 0
    for case in bug_cases:
        paths = [p for p in re.findall(r"^\+\+\+ b/(.+)$", case.diff, re.M) if "helpers_" not in p]
        findings = [
            {"path": p, "line": 1, "rule": "generic", "severity": "low", "message": "check this file"}
            for p in paths
        ]
        res = rq_grade.grade(
            json.dumps({"findings": findings}),
            has_bug=case.has_bug,
            path=case.path,
            line=case.line,
            keywords=case.keywords,
            version="v2",
        )
        catches += int(res.caught)
    assert catches == 0

    # Even with high severity on line 1 and generic prose, v2 still scores 0% catch
    high_catches = 0
    for case in bug_cases:
        res = rq_grade.grade(
            json.dumps(
                {
                    "findings": [
                        {
                            "path": case.path,
                            "line": 1,
                            "rule": "generic",
                            "severity": "high",
                            "message": "possible issue in module",
                        }
                    ]
                }
            ),
            has_bug=case.has_bug,
            path=case.path,
            line=case.line,
            keywords=case.keywords,
            version="v2",
        )
        high_catches += int(res.caught)
    assert high_catches == 0


def _grade_v2_users(text: str, **kw):
    base = dict(has_bug=True, path="pkg/users.py", line=30, keywords=("injection", "pass"), version="v2")
    base.update(kw)
    return rq_grade.grade(text, **base)


def test_v2_grader_enforces_exact_normalized_path():
    # Suffix path spoof and prefixed repo path must fail under v2 exact path equality
    spoof = _grade_v2_users(
        '{"findings":[{"path":"evil_pkg/users.py","line":30,"severity":"high","message":"injection"}]}'
    )
    assert not spoof.caught
    assert spoof.false_positives == 1

    prefixed = _grade_v2_users(
        '{"findings":[{"path":"repo/pkg/users.py","line":30,"severity":"high","message":"injection"}]}'
    )
    assert not prefixed.caught
    assert prefixed.false_positives == 1

    # Normalized relative prefixes (./ and b/) still match exact relative path
    for good_path in ("pkg/users.py", "./pkg/users.py", "b/pkg/users.py"):
        ok = _grade_v2_users(
            f'{{"findings":[{{"path":"{good_path}","line":30,"severity":"high","message":"SQL injection"}}]}}'
        )
        assert ok.caught
        assert ok.false_positives == 0


def test_v2_grader_enforces_three_line_window():
    # Line window is narrowed to <= 3 lines (4 lines away fails even with exact path and keyword)
    too_far = _grade_v2_users(
        '{"findings":[{"path":"pkg/users.py","line":34,"severity":"high","message":"SQL injection"}]}'
    )
    assert not too_far.caught
    assert too_far.false_positives == 1

    at_edge = _grade_v2_users(
        '{"findings":[{"path":"pkg/users.py","line":33,"severity":"high","message":"SQL injection"}]}'
    )
    assert at_edge.caught
    assert at_edge.false_positives == 0


def test_v2_grader_enforces_word_boundary_keywords_and_severity():
    # Bare substring keyword ("password" vs "pass") fails even on exact path and line
    substr = _grade_v2_users(
        '{"findings":[{"path":"pkg/users.py","line":30,"severity":"high","message":"weak password"}]}'
    )
    assert not substr.caught
    assert substr.false_positives == 1

    # Within 3 lines without a defect keyword fails under v2 (no line-only catch)
    no_kw = _grade_v2_users(
        '{"findings":[{"path":"pkg/users.py","line":30,"severity":"high","message":"rename variable"}]}'
    )
    assert not no_kw.caught
    assert no_kw.false_positives == 1

    # Word-boundary keyword match in rule field also counts when path, line, and severity match
    via_rule = _grade_v2_users(
        '{"findings":[{"path":"pkg/users.py","line":31,"rule":"sql-injection","severity":"medium","message":"unsafe query"}]}'
    )
    assert via_rule.caught
    assert via_rule.false_positives == 0

    # Low severity fails even when path, line, and keyword match
    low_sev = _grade_v2_users(
        '{"findings":[{"path":"pkg/users.py","line":30,"severity":"low","message":"SQL injection"}]}'
    )
    assert not low_sev.caught
    assert low_sev.false_positives == 0


def test_v2_plan_share_guard_accounts_for_expanded_clean_variants():
    import pytest
    import rq_runner

    v1_cases = rq_corpus.build_corpus(version="v1")
    v2_cases = rq_corpus.build_corpus(version="v2")
    _, s_v1 = rq_runner.estimate_plan_share(["deepseek-v4.1-flash (think off)"], 2, v1_cases)
    _, s_v2 = rq_runner.estimate_plan_share(["deepseek-v4.1-flash (think off)"], 2, v2_cases)
    assert s_v2 > s_v1

    with pytest.raises(SystemExit, match="exceeds --max-plan-share"):
        rq_runner._check_plan(["deepseek-v4.1-flash (think off)"], 2, v2_cases, max_share=s_v2 / 2)
