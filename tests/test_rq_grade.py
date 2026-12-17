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


def _grade_v2_users(text: str, **kw) -> rq_grade.Graded:
    base = dict(has_bug=True, path="pkg/users.py", line=30, keywords=("injection", "pass"), version="v2")
    base.update(kw)
    return rq_grade.grade(text, **base)


def test_v1_default_behavior_remains_unchanged():
    line_only = g('{"findings":[{"path":"repo/pkg/users.py","line":10,"severity":"high","message":"x"}]}')
    kw_only = g('{"findings":[{"path":"pkg/users.py","line":90,"severity":"high","message":"injection"}]}')
    assert line_only.caught
    assert kw_only.caught


def test_grade_rejects_invalid_version():
    import pytest

    for bad_version in ("v3", "", "V2"):
        with pytest.raises(ValueError, match="unknown grade version"):
            g('{"findings":[]}', version=bad_version)


def test_v2_exact_normalized_path_accepts_diff_prefixes():
    for good_path in (
        "pkg/users.py",
        "./pkg/users.py",
        "a/pkg/users.py",
        "b/pkg/users.py",
        "pkg\\\\users.py",
    ):
        out = _grade_v2_users(
            f'{{"findings":[{{"path":"{good_path}","line":30,"severity":"high","message":"SQL injection"}}]}}'
        )
        assert out.caught
        assert out.false_positives == 0


def test_v2_exact_normalized_path_rejects_spoofs_and_extra_prefixes():
    for bad_path in ("evil_pkg/users.py", "repo/pkg/users.py"):
        out = _grade_v2_users(
            f'{{"findings":[{{"path":"{bad_path}","line":30,"severity":"high","message":"SQL injection"}}]}}'
        )
        assert not out.caught
        assert out.false_positives == 1


def test_v2_line_window_boundary():
    assert rq_grade.LINE_WINDOW_V2 == 3
    for ok_line in (27, 30, 33):
        out = _grade_v2_users(
            f'{{"findings":[{{"path":"pkg/users.py","line":{ok_line},"severity":"high","message":"SQL injection"}}]}}'
        )
        assert out.caught
    for bad_line in (26, 34):
        out = _grade_v2_users(
            f'{{"findings":[{{"path":"pkg/users.py","line":{bad_line},"severity":"high","message":"SQL injection"}}]}}'
        )
        assert not out.caught
        assert out.false_positives == 1


def test_v2_rejects_missing_or_non_int_line():
    payloads = (
        '{"findings":[{"path":"pkg/users.py","severity":"high","message":"SQL injection"}]}',
        '{"findings":[{"path":"pkg/users.py","line":null,"severity":"high","message":"SQL injection"}]}',
        '{"findings":[{"path":"pkg/users.py","line":"thirty","severity":"high","message":"SQL injection"}]}',
        '{"findings":[{"path":"pkg/users.py","line":true,"severity":"high","message":"SQL injection"}]}',
        '{"findings":[{"path":"pkg/users.py","line":30.5,"severity":"high","message":"SQL injection"}]}',
    )
    for payload in payloads:
        out = _grade_v2_users(payload)
        assert not out.caught
        assert out.false_positives == 1


def test_v2_word_boundary_keywords_reject_substrings_and_line_only():
    substr = _grade_v2_users(
        '{"findings":[{"path":"pkg/users.py","line":30,"severity":"high","message":"weak password"}]}'
    )
    no_kw = _grade_v2_users(
        '{"findings":[{"path":"pkg/users.py","line":30,"severity":"high","message":"rename variable"}]}'
    )
    assert not substr.caught
    assert substr.false_positives == 1
    assert not no_kw.caught
    assert no_kw.false_positives == 1


def test_v2_word_boundary_keywords_accept_message_or_rule():
    via_msg = _grade_v2_users(
        '{"findings":[{"path":"pkg/users.py","line":30,"severity":"high","message":"bare pass hides error"}]}'
    )
    via_rule = _grade_v2_users(
        '{"findings":[{"path":"pkg/users.py","line":31,"rule":"sql-injection","severity":"medium","message":"unsafe query"}]}'
    )
    assert via_msg.caught
    assert via_msg.false_positives == 0
    assert via_rule.caught
    assert via_rule.false_positives == 0


def test_v2_enforces_serious_severity():
    for sev in ("low", "info"):
        out = _grade_v2_users(
            f'{{"findings":[{{"path":"pkg/users.py","line":30,"severity":"{sev}","message":"SQL injection"}}]}}'
        )
        assert not out.caught
        assert out.false_positives == 0
    for sev in ("high", "critical"):
        out = _grade_v2_users(
            f'{{"findings":[{{"path":"pkg/users.py","line":30,"severity":"{sev}","message":"SQL injection"}}]}}'
        )
        assert out.caught
        assert out.false_positives == 0


def test_warm_runs_probes_concurrently_up_to_limit(monkeypatch):
    import asyncio

    import rq_runner

    models = ["hy3", "glm-5.2", "kimi-k2.7-code", "longcat-2.0"]
    in_flight = 0
    peak = 0
    probed: list[str] = []
    gate = asyncio.Event()

    async def fake_call(_client, _key, model, _extra, _diff, _system=rq_runner.SYSTEM):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        probed.append(model)
        if peak >= 2:
            gate.set()
        try:
            await asyncio.wait_for(gate.wait(), timeout=2.0)
            await asyncio.sleep(0.01)
        finally:
            in_flight -= 1
        return {"text": '{"findings":[]}', "seconds": 0.01, "in_tok": 1, "out_tok": 1}

    monkeypatch.setattr(rq_runner, "call", fake_call)
    asyncio.run(rq_runner._warm(models, "k", rq_runner.SYSTEM, concurrency=2))
    assert 1 < peak <= 2
    assert set(probed) == set(models)


def test_warm_runs_probes_serially_when_concurrency_is_one(monkeypatch):
    import asyncio

    import rq_runner

    models = ["hy3", "glm-5.2", "kimi-k2.7-code"]
    in_flight = 0
    peak = 0
    probed: list[str] = []

    async def fake_call(_client, _key, model, _extra, _diff, _system=rq_runner.SYSTEM):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        probed.append(model)
        try:
            await asyncio.sleep(0.01)
        finally:
            in_flight -= 1
        return {"text": '{"findings":[]}', "seconds": 0.01, "in_tok": 1, "out_tok": 1}

    monkeypatch.setattr(rq_runner, "call", fake_call)
    asyncio.run(rq_runner._warm(models, "k", rq_runner.SYSTEM, concurrency=1))
    assert peak == 1
    assert probed == models


def test_warm_rejects_non_positive_concurrency():
    import asyncio

    import pytest
    import rq_runner

    for bad in (0, -1):
        with pytest.raises(ValueError, match="concurrency must be >= 1"):
            asyncio.run(rq_runner._warm(["hy3"], "k", rq_runner.SYSTEM, concurrency=bad))


def test_args_validates_concurrency(monkeypatch):
    import sys

    import pytest
    import rq_runner

    monkeypatch.setattr(sys, "argv", ["rq_runner.py"])
    assert rq_runner._args().concurrency == 4

    monkeypatch.setattr(sys, "argv", ["rq_runner.py", "--concurrency", "2"])
    assert rq_runner._args().concurrency == 2

    for bad in ("0", "-1"):
        monkeypatch.setattr(sys, "argv", ["rq_runner.py", "--concurrency", bad])
        with pytest.raises(SystemExit) as exc_info:
            rq_runner._args()
        assert exc_info.value.code != 0


def test_main_passes_concurrency_to_warm(monkeypatch):
    import sys

    import httpx
    import rq_runner

    seen: list[tuple[list[str], int, bool, bool]] = []

    async def fake_warm(names, _key, _system, concurrency=4, *, client=None, sem=None):
        seen.append((list(names), concurrency, isinstance(client, httpx.AsyncClient), sem is not None))

    async def fake_call(_client, _key, _model, _extra, _diff, _system=rq_runner.SYSTEM):
        return {"text": '{"findings":[]}', "seconds": 0.01, "in_tok": 1, "out_tok": 1}

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-key")
    monkeypatch.setattr(
        sys, "argv", ["rq_runner.py", "--models", "hy3", "--reps", "1", "--warmup", "--concurrency", "3"]
    )
    monkeypatch.setattr(rq_runner, "_warm", fake_warm)
    monkeypatch.setattr(rq_runner, "call", fake_call)
    monkeypatch.setattr(rq_runner, "_check_plan", lambda *_args: None)
    rq_runner.main()
    assert seen == [(["hy3"], 3, True, True)]


def test_run_rejects_non_positive_concurrency():
    import asyncio

    import pytest
    import rq_runner

    cases = [rq_corpus.build_case("off_by_one", "10k")]
    for bad in (0, -1):
        with pytest.raises(ValueError, match="concurrency must be >= 1"):
            asyncio.run(rq_runner.run(["hy3"], reps=1, concurrency=bad, key="k", cases=cases))


def test_run_warmup_reuses_single_client_and_completes_before_scored_calls(monkeypatch):
    import asyncio
    import itertools

    import httpx
    import rq_runner

    clients_created: list[httpx.AsyncClient] = []
    real_async_client = httpx.AsyncClient

    class TrackingAsyncClient(real_async_client):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            clients_created.append(self)

    models = ["hy3", "glm-5.2", "kimi-k2.7-code"]
    cases = [rq_corpus.build_case("sql_injection", "10k"), rq_corpus.build_case("lock_leak", "10k")]
    probe_diff = rq_corpus.build_case("off_by_one", "10k").diff

    events: list[str] = []
    seen_clients: list[httpx.AsyncClient] = []
    warm_active = 0
    scored_started_during_warm = False

    async def fake_call(client, _key, _model, _extra, diff, _system=rq_runner.SYSTEM):
        nonlocal warm_active, scored_started_during_warm
        seen_clients.append(client)
        if diff == probe_diff:
            warm_active += 1
            events.append("warm_start")
            try:
                await asyncio.sleep(0.02)
            finally:
                events.append("warm_end")
                warm_active -= 1
        else:
            scored_started_during_warm = scored_started_during_warm or warm_active > 0
            events.append("scored_start")
            await asyncio.sleep(0.005)
        return {"text": '{"findings":[]}', "seconds": 0.01, "in_tok": 10, "out_tok": 5}

    monkeypatch.setattr(httpx, "AsyncClient", TrackingAsyncClient)
    monkeypatch.setattr(rq_runner, "call", fake_call)

    rows = asyncio.run(rq_runner.run(models, reps=2, concurrency=4, key="k", cases=cases, warmup=True))

    assert len(clients_created) == 1
    assert len(seen_clients) == len(models) + len(models) * len(cases) * 2
    assert set(seen_clients) == {clients_created[0]}
    assert not scored_started_during_warm

    last_warm_end = len(events) - 1 - events[::-1].index("warm_end")
    first_scored_start = events.index("scored_start")
    assert last_warm_end < first_scored_start

    got = [(r["model"], r["case"], r["rep"]) for r in rows]
    expected = [(m, c.case_id, rep) for m, c, rep in itertools.product(models, cases, range(2))]
    assert got == expected


def test_run_warmup_bounds_concurrency_at_four_and_one(monkeypatch):
    import asyncio

    import rq_runner

    models = [
        "hy3",
        "glm-5.2",
        "glm-5.3-flash",
        "kimi-k2.7-code",
        "longcat-2.0",
        "mimo-v2.5 (think off)",
    ]
    cases = [rq_corpus.build_case("sql_injection", "10k")]
    probe_diff = rq_corpus.build_case("off_by_one", "10k").diff

    # concurrency=4: warmup runs concurrently up to cap of 4
    in_flight = 0
    peak_warm = 0
    probed: list[str] = []
    gate = asyncio.Event()

    async def fake_call_four(_client, _key, model, _extra, diff, _system=rq_runner.SYSTEM):
        nonlocal in_flight, peak_warm
        if diff == probe_diff:
            in_flight += 1
            peak_warm = max(peak_warm, in_flight)
            probed.append(model)
            if peak_warm >= 4:
                gate.set()
            try:
                await asyncio.wait_for(gate.wait(), timeout=2.0)
                await asyncio.sleep(0.01)
            finally:
                in_flight -= 1
        return {"text": '{"findings":[]}', "seconds": 0.01, "in_tok": 1, "out_tok": 1}

    monkeypatch.setattr(rq_runner, "call", fake_call_four)
    asyncio.run(rq_runner.run(models, reps=1, concurrency=4, key="k", cases=cases, warmup=True))
    assert peak_warm == 4
    assert len(probed) == len(models)

    # concurrency=1: warmup runs strictly sequentially (shared-GPU behavior)
    in_flight = 0
    peak_warm = 0
    probed_serial: list[str] = []

    async def fake_call_one(_client, _key, model, _extra, diff, _system=rq_runner.SYSTEM):
        nonlocal in_flight, peak_warm
        if diff == probe_diff:
            in_flight += 1
            peak_warm = max(peak_warm, in_flight)
            probed_serial.append(model)
            try:
                await asyncio.sleep(0.005)
            finally:
                in_flight -= 1
        return {"text": '{"findings":[]}', "seconds": 0.01, "in_tok": 1, "out_tok": 1}

    monkeypatch.setattr(rq_runner, "call", fake_call_one)
    asyncio.run(rq_runner.run(models[:4], reps=1, concurrency=1, key="k", cases=cases, warmup=True))
    assert peak_warm == 1
    assert probed_serial == [rq_runner.MODELS[m][0] for m in models[:4]]


def test_run_warmup_probe_failure_does_not_abort_other_probes_or_scored_calls(monkeypatch, capsys):
    import asyncio
    import json

    import httpx
    import rq_runner

    seen_models: list[str] = []
    failed_once = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal failed_once
        payload = json.loads(request.content.decode())
        model = payload["model"]
        seen_models.append(model)
        if model == "hy3" and not failed_once:
            failed_once = True
            raise httpx.ConnectError("simulated cold warmup failure", request=request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"findings":[]}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    class MockTransportClient(real_async_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", MockTransportClient)
    cases = [rq_corpus.build_case("sql_injection", "10k")]
    models = ["hy3", "glm-5.2", "kimi-k2.7-code"]

    rows = asyncio.run(rq_runner.run(models, reps=1, concurrency=4, key="k", cases=cases, warmup=True))
    stderr = capsys.readouterr().err
    assert "hy3" in stderr
    assert "ConnectError" in stderr
    assert len(rows) == len(models)
    assert all(r["status"] == "empty" for r in rows)
    # 3 warmup calls + 3 scored calls = 6 total requests
    assert len(seen_models) == 6
    assert seen_models.count("hy3") == 2
    assert seen_models.count("glm-5.2") == 2
    assert seen_models.count("kimi-k2.7-code") == 2


def test_run_warmup_isolates_uncaught_probe_exception(monkeypatch, capsys):
    import asyncio
    import json

    import httpx
    import rq_runner

    probe_diff = rq_corpus.build_case("off_by_one", "10k").diff
    seen: list[tuple[str, bool]] = []
    clients_created: list[httpx.AsyncClient] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        model = payload["model"]
        is_probe = payload["messages"][1]["content"] == probe_diff
        seen.append((model, is_probe))
        if is_probe and model == "hy3":
            raise RuntimeError("simulated transport crash")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"findings":[]}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    class TrackingMockClient(real_async_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)
            clients_created.append(self)

    monkeypatch.setattr(httpx, "AsyncClient", TrackingMockClient)
    models = ["hy3", "glm-5.2", "kimi-k2.7-code"]
    cases = [rq_corpus.build_case("sql_injection", "10k")]

    rows = asyncio.run(rq_runner.run(models, reps=1, concurrency=4, key="k", cases=cases, warmup=True))
    stderr = capsys.readouterr().err
    assert "hy3" in stderr
    assert "RuntimeError" in stderr
    assert "simulated transport crash" in stderr
    assert "Traceback (most recent call last):" in stderr
    assert len(clients_created) == 1
    assert len(rows) == len(models)
    assert all(r["status"] == "empty" for r in rows)
    expected_models = [rq_runner.MODELS[m][0] for m in models]
    probes = [m for m, is_probe in seen if is_probe]
    scored = [m for m, is_probe in seen if not is_probe]
    assert set(probes) == set(expected_models) and len(probes) == len(expected_models)
    assert set(scored) == set(expected_models) and len(scored) == len(expected_models)


def test_warm_reraises_non_exception_base_exception(monkeypatch):
    import asyncio

    import pytest
    import rq_runner

    async def cancelling_call(_client, _key, _model, _extra, _diff, _system=rq_runner.SYSTEM):
        raise asyncio.CancelledError("cancelled warmup")

    monkeypatch.setattr(rq_runner, "call", cancelling_call)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(rq_runner._warm(["hy3"], "k", rq_runner.SYSTEM, concurrency=1))


def test_main_warmup_uses_single_event_loop_single_client_and_deterministic_order(monkeypatch, tmp_path):
    import asyncio
    import json
    import sys

    import httpx
    import rq_runner

    loop_calls = 0
    real_asyncio_run = asyncio.run

    def counting_run(coro):
        nonlocal loop_calls
        loop_calls += 1
        return real_asyncio_run(coro)

    clients_created: list[httpx.AsyncClient] = []
    real_async_client = httpx.AsyncClient

    class TrackingAsyncClient(real_async_client):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            clients_created.append(self)

    seen_clients: list[httpx.AsyncClient] = []

    async def fake_call(client, _key, model, _extra, diff, _system=rq_runner.SYSTEM):
        seen_clients.append(client)
        delay = 0.02 if model == "hy3" else 0.0
        await asyncio.sleep(delay)
        return {"text": '{"findings":[]}', "seconds": delay, "in_tok": 10, "out_tok": 5}

    out_dir = tmp_path / "run_out"
    models = ["hy3", "glm-5.2"]
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-key")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rq_runner.py",
            "--models",
            ",".join(models),
            "--reps",
            "2",
            "--sizes",
            "10k",
            "--concurrency",
            "4",
            "--warmup",
            "--out",
            str(out_dir),
        ],
    )
    monkeypatch.setattr(asyncio, "run", counting_run)
    monkeypatch.setattr(httpx, "AsyncClient", TrackingAsyncClient)
    monkeypatch.setattr(rq_runner, "call", fake_call)
    monkeypatch.setattr(rq_runner, "_check_plan", lambda *_args: None)

    rq_runner.main()

    assert loop_calls == 1
    assert len(clients_created) == 1
    assert all(c is clients_created[0] for c in seen_clients)

    cases_10k = [c for c in rq_corpus.build_corpus() if c.size == "10k"]
    assert len(seen_clients) == len(models) + len(models) * len(cases_10k) * 2

    rows = json.loads((out_dir / "rows.json").read_text())
    got = [(r["model"], r["case"], r["rep"]) for r in rows]
    expected = [(m, c.case_id, rep) for m in models for c in cases_10k for rep in range(2)]
    assert got == expected


def test_summarize_excludes_transport_errors_and_timeouts_from_bug_denominators():
    """Exclude error/timeout rows from bug quality denominators while keeping bad_json and split columns."""
    import pytest
    import rq_runner

    rows = [
        _row("hy3", "off_by_one", "10k", status="ok", caught=True, seconds=2.0, cost=0.002),
        _row("hy3", "sql_injection", "10k", status="ok", caught=True, seconds=4.0, cost=0.004),
        _row("hy3", "lock_leak", "10k", status="bad_json", caught=False, seconds=3.0, cost=0.003),
        _row("hy3", "off_by_one", "10k", status="error", caught=False, seconds=0.5, cost=0.0),
        _row("hy3", "sql_injection", "10k", status="timeout", caught=False, seconds=45.0, cost=0.0),
    ]
    summary = rq_runner.summarize(rows)
    assert len(summary) == 1
    s = summary[0]
    assert s["n"] == 5
    assert s["catch"] == pytest.approx(2 / 3)
    assert s["empty_on_bug"] == pytest.approx(0.0)
    assert s["bad_json"] == pytest.approx(1 / 5)
    assert s["transport_error"] == pytest.approx(1 / 5)
    assert s["timeout"] == pytest.approx(1 / 5)
    assert s["cost"] == pytest.approx(0.003)
    assert "error" not in s

    table = rq_runner.render(summary)
    assert "| bad_json | transport_error |" in table
    assert "| 67% | 0% | - | 20% | 20% | 20% |" in table


def test_summarize_excludes_clean_timeouts_and_v2_rejects_all_timeout_clean():
    """Exclude timeout rows from fp_clean denominator and reject all-timeout clean rows under v2."""
    import math

    import pytest
    import rq_recommend
    import rq_runner

    partial = [
        _row("glm-5.2", "clean", "10k", status="ok", caught=False, fp=1),
        _row("glm-5.2", "clean", "10k", status="timeout", caught=False, fp=0, seconds=45.0, cost=0.0),
    ]
    assert rq_runner.summarize(partial)[0]["fp_clean"] == pytest.approx(1.0)

    all_timeout_clean = []
    for size in ("10k", "40k"):
        all_timeout_clean.append(_row("glm-5.2", "off_by_one", size, status="ok", caught=True))
        all_timeout_clean.append(_row("glm-5.2", "clean", size, status="ok", caught=False, fp=0))
        all_timeout_clean.append(_row("hy3", "off_by_one", size, status="ok", caught=True))
        all_timeout_clean.append(
            _row("hy3", "clean", size, status="timeout", caught=False, fp=0, seconds=45.0, cost=0.0)
        )
    summary = rq_runner.summarize(all_timeout_clean)
    hy3_rows = [s for s in summary if s["model"] == "hy3"]
    assert all(math.isnan(s["fp_clean"]) for s in hy3_rows)

    rec = rq_recommend.recommend(summary, set(), policy="v2")
    assert rec.chain == ("glm-5.2",)
    assert "non-finite FP on clean" in rec.rejected["hy3"]


def test_call_retries_transient_429_502_and_transport_error_with_retry_after():
    """Retry transient 429/502 and ConnectError with Retry-After capping and fast injectable sleep."""
    import asyncio

    import httpx
    import rq_runner

    ok_payload = {
        "choices": [{"message": {"content": '{"findings":[]}'}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    responses = [
        httpx.Response(429, headers={"Retry-After": "1.5"}),
        httpx.Response(502, text="bad gateway"),
        httpx.Response(200, json=ok_payload),
    ]
    attempts = 0
    sleeps: list[float] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        resp = responses[attempts]
        attempts += 1
        return resp

    async def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def run_case() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await rq_runner.call(client, "k", "m", {}, "diff", sleep_fn=record_sleep)

    result = asyncio.run(run_case())
    assert result["text"] == '{"findings":[]}'
    assert attempts == 3
    assert sleeps == [1.5, 1.0]


def test_call_retries_connect_error_and_caps_retry_after_and_exhausts_bounded():
    """Recover from ConnectError, cap oversized Retry-After, and return error after max_attempts."""
    import asyncio

    import httpx
    import rq_runner

    ok_payload = {
        "choices": [{"message": {"content": '{"findings":[]}'}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
    }
    calls_a = 0
    sleeps_a: list[float] = []

    def connect_then_ok(req: httpx.Request) -> httpx.Response:
        nonlocal calls_a
        calls_a += 1
        if calls_a == 1:
            raise httpx.ConnectError("reset", request=req)
        return httpx.Response(200, json=ok_payload)

    async def sleep_a(delay: float) -> None:
        sleeps_a.append(delay)

    async def run_connect() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(connect_then_ok)) as client:
            return await rq_runner.call(client, "k", "m", {}, "diff", sleep_fn=sleep_a)

    assert asyncio.run(run_connect())["text"] == '{"findings":[]}'
    assert calls_a == 2
    assert sleeps_a == [0.5]

    calls_b = 0
    sleeps_b: list[float] = []

    def always_502(_req: httpx.Request) -> httpx.Response:
        nonlocal calls_b
        calls_b += 1
        headers = {"Retry-After": "999"} if calls_b == 1 else {}
        return httpx.Response(502, headers=headers)

    async def sleep_b(delay: float) -> None:
        sleeps_b.append(delay)

    async def run_exhaust() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(always_502)) as client:
            return await rq_runner.call(client, "k", "m", {}, "diff", sleep_fn=sleep_b)

    exhausted = asyncio.run(run_exhaust())
    assert exhausted["failure"] == "error"
    assert exhausted["detail"] == "HTTP 502"
    assert calls_b == rq_runner.RETRY_MAX_ATTEMPTS
    assert sleeps_b == [rq_runner.RETRY_MAX_DELAY_S, 1.0, 2.0]


def test_call_does_not_retry_client_4xx_or_timeout():
    """Never retry non-429 4xx client errors or httpx.TimeoutException."""
    import asyncio

    import httpx
    import rq_runner

    for code in (400, 401, 403, 404):
        attempts = 0
        sleeps: list[float] = []

        def handler(_req: httpx.Request, status_code: int = code) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(status_code)

        async def record_sleep(delay: float, bucket: list[float] = sleeps) -> None:
            bucket.append(delay)

        async def run_4xx(fn=handler, sfn=record_sleep) -> dict:
            async with httpx.AsyncClient(transport=httpx.MockTransport(fn)) as client:
                return await rq_runner.call(client, "k", "m", {}, "diff", sleep_fn=sfn)

        out = asyncio.run(run_4xx())
        assert out["failure"] == "error"
        assert out["detail"] == f"HTTP {code}"
        assert attempts == 1
        assert sleeps == []

    timeout_attempts = 0
    timeout_sleeps: list[float] = []

    def timeout_handler(req: httpx.Request) -> httpx.Response:
        nonlocal timeout_attempts
        timeout_attempts += 1
        raise httpx.ReadTimeout("timed out", request=req)

    async def record_timeout_sleep(delay: float) -> None:
        timeout_sleeps.append(delay)

    async def run_timeout() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
            return await rq_runner.call(client, "k", "m", {}, "diff", sleep_fn=record_timeout_sleep)

    timed = asyncio.run(run_timeout())
    assert timed["failure"] == "timeout"
    assert timeout_attempts == 1
    assert timeout_sleeps == []


def test_rows_mode_refuses_chain_out_and_exits_one_on_transport_error(tmp_path, monkeypatch, capsys):
    """Fail closed in --rows mode when any row has status=='error' without overwriting --chain-out."""
    import json
    import sys

    import rq_runner

    clean_rows = [
        _row("glm-5.2", "off_by_one", "10k"),
        _row("glm-5.2", "clean", "10k", caught=False),
        _row("glm-5.2", "off_by_one", "40k"),
        _row("glm-5.2", "clean", "40k", caught=False),
    ]
    errored_rows = [*clean_rows, _row("hy3", "off_by_one", "10k", status="error", caught=False, cost=0.0)]

    rows_file = tmp_path / "rows.json"
    rows_file.write_text(json.dumps(errored_rows), encoding="utf-8")
    existing_chain = tmp_path / "chain.json"
    sentinel = '{"chain": ["keep"]}\n'
    existing_chain.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        sys, "argv", ["rq_runner.py", "--rows", str(rows_file), "--chain-out", str(existing_chain)]
    )
    assert rq_runner.main() == 1
    assert "refusing to write --chain-out" in capsys.readouterr().err
    assert existing_chain.read_text(encoding="utf-8") == sentinel

    fresh_chain = tmp_path / "fresh_chain.json"
    rows_file.write_text(json.dumps(clean_rows), encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["rq_runner.py", "--rows", str(rows_file), "--chain-out", str(fresh_chain)]
    )
    assert rq_runner.main() == 0
    assert json.loads(fresh_chain.read_text(encoding="utf-8"))["chain"][0]["name"] == "glm-5.2"


def test_live_mode_refuses_chain_out_writes_out_diagnostics_and_exits_one(tmp_path, monkeypatch, capsys):
    """Fail closed in live mode on transport errors while still writing --out diagnostic files."""
    import json
    import sys

    import rq_runner

    mini_cases = [
        rq_corpus.build_case("off_by_one", "10k"),
        rq_corpus.build_case("off_by_one", "40k"),
    ]
    monkeypatch.setattr(rq_runner, "load_corpus", lambda _ver, _sizes: mini_cases)
    monkeypatch.setattr(rq_runner, "_check_plan", lambda *_args: None)
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-key")

    async def fake_call(_client, _key, model, _extra, _diff, _system=rq_runner.SYSTEM):
        if model == "hy3":
            return {"failure": "error", "detail": "HTTP 502", "seconds": 0.5}
        payload = {
            "findings": [{"path": "pkg/paging.py", "line": 4, "severity": "high", "message": "off by one"}]
        }
        return {"text": json.dumps(payload), "seconds": 1.0, "in_tok": 100, "out_tok": 20}

    monkeypatch.setattr(rq_runner, "call", fake_call)
    out_dir = tmp_path / "diag_out"
    chain_out = tmp_path / "chain.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rq_runner.py",
            "--models",
            "glm-5.2,hy3",
            "--reps",
            "1",
            "--out",
            str(out_dir),
            "--chain-out",
            str(chain_out),
        ],
    )
    assert rq_runner.main() == 1
    assert "refusing to write --chain-out" in capsys.readouterr().err
    assert not chain_out.exists()
    assert (out_dir / "rows.json").exists()
    assert (out_dir / "summary.md").exists()
