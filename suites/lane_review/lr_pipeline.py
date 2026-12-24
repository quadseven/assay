"""Replay Elder's whole review, model included, on the lane corpus.

    python suites/lane_review/lr_runner.py --grug ../grug --pipeline

`--grug` alone replays the deterministic checks. `--pipeline` drives the
checkout's own `dispatch_code_review`, the entry point production calls,
with each fixture standing in for the pull request: the model review, the
judge, verify and refute gates, the deep pass when it escalates, the
deterministic checks and every filter between them. What it captures is the
evaluation dispatch hands to `plan_publish` last, which is what the check
run would have shown.

Models: the routes come from the checkout's own production manifest
(`k8s/consumer-deployment.yaml`), so the chain order, depth, deep sampling
and disabled backends match what is deployed. Only keyless routes run: the
inference gateway's free provider pool and the GPU hosts behind it. Keyed
tiers (OpenRouter, Poolside, OpenCode Go) get an empty key and are skipped,
so no paid key is ever read. The gateway address is not in this repository:
set `LR_GATEWAY_URL`.

Isolation: no GitHub, database or cloud call leaves the process. Every
HTTP request to any host but the gateway fails as a connection error, which
dispatch already treats as "context unavailable" and reviews without.

Load: replay calls are sent at batch priority, so the gateway serves live
reviews first, and `--workers` (default 2) bounds how many fixtures are
reviewed at once. The GPU hosts run one generation at a time; a full
corpus takes hours. `--sample N` replays a fixed sample of N damaging and N
good fixtures.

Cache: model call outcomes are stored under `--cache` (default
`.cache/lane_review`, not committed) using schema v2 keyed by
`(scope, tier, config, messages, occurrence)`. `scope` is the active fixture
ID (so concurrent workers never share or race on occurrence counters), `tier`
is the backend and route, `config` uses `_config_fingerprint` (model and
sampling settings), `messages` is the exact prompt list sent, and
`occurrence` counts prior calls for that `(scope, digest)` pair. HTTP error
statuses and `httpx` transport errors are cached and replayed so a rerun
walks the chain exactly as the first run did without calling a model;
`_replayable()` excludes non-`httpx` `RequestError` subclasses from caching
and replay so those local failures run again on their own.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter  # noqa: F401 - re-exported for replay tests
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from checkpoint import (  # noqa: E402
    _DEFAULT_SCOPE,
    ReplyCache,
    _config_fingerprint,
)
from provenance import (  # noqa: E402
    DecodingConfig,
    apply_ollama_decoding,
    apply_openai_decoding,
    degrade_decoding_config,
    detect_unsupported_decoding_params,
    make_decoding_config,
)

if TYPE_CHECKING:
    import lr_score

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = HERE.parents[1] / ".cache" / "lane_review"
_REF_RE = re.compile(r"\bISSUE-(\d+)\b")
_ENV_RE = re.compile(r"-\s*\{name:\s*(GRUG_[A-Z0-9_]+),\s*value:\s*\"?([^\"}]*?)\"?\s*\}")
# Production settings that shape the model review. Everything else in the
# manifest (secrets, stores, workers, telemetry) is left out.
_ROUTING_PREFIXES = ("GRUG_REVIEW_", "GRUG_DEEP_", "GRUG_CLOUD_", "GRUG_CAVE_")
_ROUTING_NAMES = frozenset(
    {
        "GRUG_DISABLED_BACKENDS",
        "GRUG_OPENROUTER_REVIEW_MODEL",
        "GRUG_STAGED_REVIEW_BUDGET_S",
    }
)
# The gateway serves `interactive` callers (live reviews) first; the GPU
# hosts run one generation at a time, so replay must never jump that queue.
_BATCH_HEADERS = {"X-Spark-Priority": "batch", "X-Spark-Caller": "assay-lane-review"}
_HEAD = "f" * 40
_BASE = "b" * 40
_RANDOM_METHODS = (
    "random",
    "uniform",
    "randint",
    "randrange",
    "choice",
    "choices",
    "sample",
    "shuffle",
)


def _fixture_seed(seed: int, fixture_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{fixture_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def restore_refs(text: str) -> str:
    return _REF_RE.sub(r"#\1", text or "")


def production_env(grug: Path, gateway_url: str) -> dict[str, str]:
    """The review-routing env of the checkout's production manifest, with
    the in-cluster gateway address replaced by `gateway_url`."""
    manifest = (grug / "k8s" / "consumer-deployment.yaml").read_text()
    env = {
        name: value
        for name, value in _ENV_RE.findall(manifest)
        if (name.startswith(_ROUTING_PREFIXES) or name in _ROUTING_NAMES) and not name.endswith("_SSM")
    }
    env["GRUG_CAVE_GATEWAY_URL"] = gateway_url.rstrip("/")
    return env


def _outcome(resp, config) -> dict:
    """What to store for one HTTP answer."""
    if resp.status_code == 200:
        try:
            body = resp.json()
        except ValueError:
            return {"status": 200, "text": resp.text[:20_000]}
        return {"body": body, "model": str(body.get("model") or config.model)}
    return {"status": resp.status_code, "text": resp.text[:2_000]}


def _replayable(row: dict) -> bool:
    """A stored error can be raised again only as an httpx class. Another
    `RequestError` subclass (a local rate limiter's) is raised by this
    process on its own, so the call is made again, not replayed."""
    import httpx

    return "error" not in row or isinstance(getattr(httpx, row["error"], None), type)


def _replayed(row: dict, url: str):
    """The stored outcome as the call returns or raises it."""
    import httpx

    request = httpx.Request("POST", url)
    if "body" in row:
        return httpx.Response(200, json=row["body"], request=request)
    if "error" in row:
        error = getattr(httpx, row["error"], httpx.ConnectError)
        raise error(f"replayed {row['error']}", request=request)
    return httpx.Response(row["status"], text=row["text"], request=request)


def _added_contents(fixture: dict) -> dict[str, str]:
    """Head text of files the capped diff adds in full."""
    added = {f["path"] for f in fixture["files"] if f["status"] == "added"}
    out: dict[str, str] = {}
    for block in re.split(r"(?m)^(?=diff --git )", fixture["diff"]):
        m = re.match(r"diff --git a/(.+?) b/(.+?)\n", block)
        if not m or m.group(2) not in added or "\\ truncated:" in block:
            continue
        body = block.split("\n@@", 1)
        if len(body) < 2:
            continue
        lines = [
            ln[1:] for ln in ("@@" + body[1]).splitlines() if ln.startswith("+") and not ln.startswith("+++")
        ]
        out[m.group(2)] = "\n".join(lines) + "\n"
    return out


def _issue(linked: dict) -> dict:
    """The linked issue as GitHub would return it: its criteria as boxes,
    and the health marker the station writes on a health finding."""
    boxes = "\n".join(
        f"- [{'x' if c['state'] != 'open' else ' '}] {restore_refs(c['text'])}"
        for c in linked.get("criteria", [])
    )
    marker = "<!-- loom:health key=replay -->\n> health finding\n" if linked.get("health") else ""
    return {
        "title": restore_refs(linked.get("title", "")),
        "body": f"{marker}## Acceptance criteria\n\n{boxes}\n",
    }


class _Run:
    """One fixture's stand-in pull request and what dispatch published."""

    def __init__(self, number: int, fixture: dict, seed: int = 0) -> None:
        self.number = number
        self.fixture = fixture
        self.seed = seed
        self._rng_lock = threading.Lock()
        self.rng = random.Random(  # noqa: S311 - deterministic replay sampling, not security
            _fixture_seed(seed, fixture["id"])
        )
        self.added = _added_contents(fixture)
        self.base = {
            (f.get("previous_path") or f["path"]): "\n" * f["base_lines"]
            for f in fixture["files"]
            if f.get("base_lines")
        }
        self.issues = {li["number"]: _issue(li) for li in fixture.get("linked", [])}
        self._lock = threading.Lock()
        self.published: list = []
        self.result: dict = {}

    def payload(self) -> dict:
        repo = self.fixture["repo"].split("/", 1)[-1]
        return {
            "action": "opened",
            "installation": {"id": 1},
            "repository": {"id": 1, "name": repo, "owner": {"login": "example"}, "private": True},
            "pull_request": {
                "number": self.number,
                "head": {"sha": _HEAD},
                "base": {"sha": _BASE},
                "title": restore_refs(self.fixture["title"]),
                "body": restore_refs(self.fixture["body"]),
                "user": {"login": "lane-bot"},
                "labels": [],
            },
        }


_FALLBACK_STATUS_CODES = frozenset({400, 422})
_MAX_DECODING_ATTEMPTS = 3


class _DecodingHolder:
    """Thread-safe holder for the effective DecodingConfig across replay workers."""

    def __init__(self, initial: DecodingConfig) -> None:
        self._lock = threading.Lock()
        self._value = initial

    def get(self) -> DecodingConfig:
        with self._lock:
            return self._value

    def degrade(self, status_code: int, error_text: str) -> bool:
        rejected = detect_unsupported_decoding_params(status_code, error_text)
        if not rejected:
            return False
        with self._lock:
            current = self._value
            active = {
                name
                for name in rejected
                if (name == "seed" and current.seed_applied)
                or (name == "temperature" and current.temperature_applied)
            }
            if not active:
                return False
            summary = f"HTTP {status_code}: {error_text[:200]}"
            self._value = degrade_decoding_config(current, unsupported_params=active, reason=summary)
            return True


def _apply_decoding_to_config(config: object, decoding: DecodingConfig) -> object:
    """Apply effective decoding controls to dataclass backend configs that expose them."""
    if not dataclasses.is_dataclass(config) or isinstance(config, type):
        return config
    field_names = {f.name for f in dataclasses.fields(config)}
    updates: dict[str, object] = {}
    if "temperature" in field_names:
        updates["temperature"] = decoding.temperature if decoding.temperature_applied else None
    if "seed" in field_names:
        updates["seed"] = decoding.seed if decoding.seed_applied else None
    return dataclasses.replace(config, **updates) if updates else config


def _digest_config(config: object, decoding: DecodingConfig | None) -> object:
    """Include effective decoding controls in the config passed to ReplyCache.digest."""
    if decoding is None:
        return config
    fp = dict(_config_fingerprint(config))
    if decoding.temperature_applied:
        fp["temperature"] = decoding.temperature
    else:
        fp.pop("temperature", None)
    if decoding.seed_applied and decoding.seed is not None:
        fp["seed"] = decoding.seed
    else:
        fp.pop("seed", None)
    return fp


def _inject_httpx_decoding(request, decoding: DecodingConfig):
    """Return an httpx.Request with decoding controls injected into JSON POST bodies."""
    import httpx

    if request.method.upper() != "POST" or not request.content:
        return request
    try:
        parsed = json.loads(request.content)
    except (UnicodeDecodeError, ValueError):
        return request
    if not isinstance(parsed, dict):
        return request
    if request.url.path.endswith(("/api/chat", "/api/generate")):
        patched = apply_ollama_decoding(parsed, decoding)
    else:
        patched = apply_openai_decoding(parsed, decoding)
    encoded = json.dumps(patched, separators=(",", ":")).encode("utf-8")
    headers = httpx.Headers(request.headers)
    headers["content-length"] = str(len(encoded))
    return httpx.Request(
        method=request.method,
        url=request.url,
        headers=headers,
        content=encoded,
        extensions=request.extensions,
    )


def _make_cached_call(
    real_call,
    cache: ReplyCache,
    decoding_holder: _DecodingHolder | None = None,
):
    import httpx

    def _invoke_with_fallback(config, messages, cancel_event):
        for _ in range(_MAX_DECODING_ATTEMPTS):
            active = decoding_holder.get() if decoding_holder is not None else None
            call_cfg = _apply_decoding_to_config(config, active) if active is not None else config
            call_cfg = dataclasses.replace(
                call_cfg, extra_headers={**call_cfg.extra_headers, **_BATCH_HEADERS}
            )
            resp = real_call(call_cfg, messages, cancel_event=cancel_event)
            if (
                decoding_holder is not None
                and resp.status_code in _FALLBACK_STATUS_CODES
                and decoding_holder.degrade(resp.status_code, resp.text)
            ):
                continue
            return resp, call_cfg
        return resp, call_cfg

    def cached_call(config, messages, cancel_event=None):
        tier = f"{config.backend.value}:{urlparse(config.url).path}"
        run = getattr(_CURRENT, "run", None)
        scope = run.fixture["id"] if run is not None else _DEFAULT_SCOPE
        effective = decoding_holder.get() if decoding_holder is not None else None
        digest = cache.digest(tier, messages, _digest_config(config, effective))
        key, row = cache.reserve(digest, scope=scope)
        if row is not None and _replayable(row):
            return _replayed(row, config.url)
        try:
            resp, final_cfg = _invoke_with_fallback(config, messages, cancel_event)
        except httpx.RequestError as e:
            _trace(tier, type(e).__name__)
            if row is None and _replayable({"error": type(e).__name__}):
                cache.put(key, {"error": type(e).__name__})
            raise
        # Anything else (an unconfigured tier, a local rate limiter) is
        # decided in this process and happens again on its own.
        _trace(tier, f"{resp.status_code} {resp.text[:200]}")
        if row is None:
            cache.put(key, _outcome(resp, final_cfg))
        return resp

    return cached_call


def _make_seeded_random(seed: int):
    fallback_rng = random.Random(seed)  # noqa: S311 - deterministic replay sampling, not security
    fallback_lock = threading.Lock()

    def _seeded_random(method_name: str):
        def _call(*args, **kwargs):
            run = getattr(_CURRENT, "run", None)
            if run is not None:
                with run._rng_lock:
                    return getattr(run.rng, method_name)(*args, **kwargs)
            with fallback_lock:
                return getattr(fallback_rng, method_name)(*args, **kwargs)

        return _call

    return _seeded_random


def _lookup_run(runs: dict[int, _Run], number: int, lock: threading.Lock | None) -> _Run:
    if lock is None:
        return runs[number]
    with lock:
        return runs[number]


def _http_isolation_patches(
    gateway_host: str,
    *,
    decoding_holder: _DecodingHolder | None = None,
) -> list[tuple[object, str, object]]:
    import httpx

    real_send = httpx.Client.send

    def guarded_send(self, request, *a, **k):
        if request.url.host != gateway_host:
            raise httpx.ConnectError(f"replay: {request.url.host} is offline", request=request)
        if decoding_holder is None:
            return real_send(self, request, *a, **k)
        for _ in range(_MAX_DECODING_ATTEMPTS):
            outbound = _inject_httpx_decoding(request, decoding_holder.get())
            resp = real_send(self, outbound, *a, **k)
            if resp.status_code in _FALLBACK_STATUS_CODES and decoding_holder.degrade(
                resp.status_code, resp.text
            ):
                continue
            return resp
        return resp

    return [(httpx.Client, "send", guarded_send)]


def _llm_cache_patches(
    cache: ReplyCache,
    *,
    decoding_holder: _DecodingHolder | None = None,
) -> list[tuple[object, str, object]]:
    import llm_client

    cached_call = _make_cached_call(llm_client._call_backend, cache, decoding_holder=decoding_holder)
    return [
        (llm_client, "_call_backend", cached_call),
        (llm_client, "_load_poolside_key", lambda: ""),
        (llm_client, "_load_openrouter_key", lambda: ""),
        (llm_client, "_load_opencode_go_key", lambda: ""),
    ]


def _github_and_store_patches(
    runs: dict[int, _Run],
    *,
    runs_lock: threading.Lock | None = None,
) -> list[tuple[object, str, object]]:
    import github_app_auth
    from adapters import install_store
    from personas import review_publish
    from personas.code_reviewer import dispatch as cr

    def run_of(number) -> _Run:
        return _lookup_run(runs, int(number), runs_lock)

    def fetch_diff(_token, _owner, _repo, number, **_k):
        run = getattr(_CURRENT, "run", None)
        if run is not None:
            return run.fixture["diff"]
        return run_of(number).fixture["diff"]

    def fetch_contents(_token, _owner, _repo, paths, ref, *_a, **_k):
        # No PR number reaches this call: the fixture is the one this
        # worker thread is reviewing.
        run = _CURRENT.run
        source = run.added if ref == _HEAD else run.base
        return {p: source[p] for p in paths if p in source}

    def issue_fetcher(**_k):
        run = _CURRENT.run
        return lambda number: run.issues[int(number)]

    real_plan = cr.plan_publish

    def recording_plan(evaluation, **k):
        run = _CURRENT.run
        with run._lock:
            run.published.append(evaluation)
        return real_plan(evaluation, **k)

    return [
        (github_app_auth, "get_install_token", lambda *_a, **_k: "replay"),
        (cr, "with_install_token_retry", lambda _i, fn: fn("replay")),
        (review_publish, "with_install_token_retry", lambda _i, fn: fn("replay")),
        (cr, "fetch_pr_diff", fetch_diff),
        (cr, "fetch_file_contents", fetch_contents),
        (cr, "build_issue_details_fetcher", issue_fetcher),
        (cr, "post_check_run", lambda *_a, **_k: {"id": 1}),
        (cr, "post_review", lambda *_a, **_k: {"id": 2}),
        (cr, "plan_publish", recording_plan),
        (review_publish, "ThreadPoolExecutor", _ContextThreadPoolExecutor),
        (cr, "ThreadPoolExecutor", _ContextThreadPoolExecutor),
        (install_store, "get_elder_last_reviewed", lambda **_k: None),
        (install_store, "put_elder_last_reviewed", lambda **_k: None),
    ]


def _random_patches(seed: int) -> list[tuple[object, str, object]]:
    from personas.code_reviewer import dispatch as cr

    seeded_random = _make_seeded_random(seed)
    patches: list[tuple[object, str, object]] = [
        (random, name, seeded_random(name)) for name in _RANDOM_METHODS
    ]
    if getattr(cr, "random", None) is random.random:
        patches.append((cr, "random", seeded_random("random")))
    return patches


def _enter_patches(stack: contextlib.ExitStack, patches: Iterable[tuple[object, str, object]]) -> None:
    for obj, name, value in patches:
        prev = getattr(obj, name)
        setattr(obj, name, value)
        stack.callback(setattr, obj, name, prev)


@contextlib.contextmanager
def _patched(
    gateway_host: str,
    runs: dict[int, _Run],
    cache: ReplyCache,
    *,
    seed: int = 0,
    runs_lock: threading.Lock | None = None,
    decoding_holder: _DecodingHolder | None = None,
) -> Iterator[None]:
    """Stand the fixtures in for GitHub, keep every other host offline, and
    route model calls through the cache."""
    groups = (
        _http_isolation_patches(gateway_host, decoding_holder=decoding_holder),
        _llm_cache_patches(cache, decoding_holder=decoding_holder),
        _github_and_store_patches(runs, runs_lock=runs_lock),
        _random_patches(seed),
    )
    with contextlib.ExitStack() as stack:
        for patches in groups:
            _enter_patches(stack, patches)
        yield


_CURRENT = threading.local()
_MISSING = object()


class _ContextThreadPoolExecutor(ThreadPoolExecutor):
    """ThreadPoolExecutor that propagates `_CURRENT.run` to worker threads."""

    def submit(self, fn, /, *args, **kwargs):
        run = getattr(_CURRENT, "run", _MISSING)

        def _wrapped():
            prev = getattr(_CURRENT, "run", _MISSING)
            if run is _MISSING:
                if hasattr(_CURRENT, "run"):
                    del _CURRENT.run
            else:
                _CURRENT.run = run
            try:
                return fn(*args, **kwargs)
            finally:
                if prev is _MISSING:
                    if hasattr(_CURRENT, "run"):
                        del _CURRENT.run
                else:
                    _CURRENT.run = prev

        return super().submit(_wrapped)


def _trace(tier: str, what: str) -> None:
    if os.environ.get("LR_DEBUG"):
        print(f"LRDBG {tier} {what}", file=sys.stderr)


@dataclasses.dataclass(frozen=True)
class Review:
    """What the checkout's review published for one fixture: the findings
    as the reviewer built them (file, line, severity, rule, message), or the
    reason there is no usable review. `seconds` is the wall time of the
    dispatch call."""

    fixture_id: str
    findings: tuple = ()
    error: str = ""
    seconds: int | None = None


def _review_detail(run: _Run) -> Review:
    from personas.code_reviewer import dispatch as cr
    from personas.review_publish import is_real_degradation

    fixture = run.fixture
    _CURRENT.run = run
    started = time.monotonic()
    try:
        run.result = cr.dispatch_code_review(run.payload(), blocking=True)
    except Exception as e:  # noqa: BLE001 - one bad fixture must not hide the rest
        return Review(fixture["id"], error=f"{type(e).__name__}: {e}")
    finally:
        if hasattr(_CURRENT, "run"):
            del _CURRENT.run
    seconds = round(time.monotonic() - started)
    if not run.published:
        return Review(fixture["id"], error=f"nothing published: {run.result}", seconds=seconds)
    final = run.published[-1]
    if is_real_degradation(final.degraded_reason):
        return Review(fixture["id"], error=f"degraded: {final.degraded_reason}", seconds=seconds)
    return Review(fixture["id"], findings=tuple(final.findings), seconds=seconds)


def _review(run: _Run) -> lr_score.Verdict:
    import lr_score

    review = _review_detail(run)
    fixture = run.fixture
    return lr_score.Verdict(
        fixture["id"],
        fixture["label"],
        tuple(fixture.get("classes", ())),
        tuple((f.rule_name, lr_score.normalize_severity(f.severity)) for f in review.findings),
        error=review.error,
    )


@contextlib.contextmanager
def _prepared(grug: Path, gateway_url: str) -> Iterator[None]:
    saved_env = dict(os.environ)
    saved_path = list(sys.path)
    try:
        os.environ.update(production_env(grug, gateway_url))
        # No real cloud credential may be used, even by accident.
        for var in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_SESSION_TOKEN", "AWS_CONFIG_FILE"):
            os.environ.pop(var, None)
        os.environ.update(
            {
                "AWS_ACCESS_KEY_ID": "replay",
                "AWS_SECRET_ACCESS_KEY": "replay",
                "AWS_DEFAULT_REGION": "us-east-1",
            }
        )
        os.environ.pop("GRUG_DATABASE_URL", None)
        shared = str(grug.resolve() / "services" / "_shared")
        if shared not in sys.path:
            sys.path.insert(0, shared)
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        sys.path[:] = saved_path


def _drive(
    grug: Path,
    corpus: Iterable[dict],
    gateway_url: str,
    cache_dir: Path,
    workers: int,
    review,
    seed: int | None = 0,
    decoding: DecodingConfig | None = None,
):
    runs: dict[int, _Run] = {}
    runs_lock = threading.Lock()
    host = urlparse(gateway_url).hostname or ""
    effective_decoding = (
        decoding if decoding is not None else make_decoding_config(seed=0 if seed is None else seed)
    )
    rng_seed = (
        effective_decoding.seed if effective_decoding.seed is not None else (0 if seed is None else seed)
    )
    decoding_holder = _DecodingHolder(effective_decoding)
    with (
        _prepared(grug, gateway_url),
        ReplyCache(cache_dir / "replies.jsonl") as cache,
        _patched(
            host,
            runs,
            cache,
            seed=rng_seed,
            runs_lock=runs_lock,
            decoding_holder=decoding_holder,
        ),
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        futures = []
        for idx, fixture in enumerate(corpus, start=1):
            pr_number = int(fixture["pr_number"]) if fixture.get("pr_number") is not None else idx
            run = _Run(pr_number, fixture, seed=rng_seed)
            with runs_lock:
                runs[pr_number] = run
            futures.append(pool.submit(review, run))
        results = [future.result() for future in futures]
        cache.decoding = decoding_holder.get()
        return results, cache


def replay_pipeline(
    grug: Path,
    corpus: Iterable[dict],
    *,
    gateway_url: str,
    cache_dir: Path,
    workers: int = 2,
    seed: int | None = 0,
    decoding: DecodingConfig | None = None,
) -> tuple[list[lr_score.Verdict], ReplyCache]:
    """Verdicts of the checkout's full review on every fixture."""
    return _drive(grug, corpus, gateway_url, cache_dir, workers, _review, seed=seed, decoding=decoding)


def replay_reviews(
    grug: Path,
    corpus: Iterable[dict],
    *,
    gateway_url: str,
    cache_dir: Path,
    workers: int = 2,
    seed: int | None = 0,
    decoding: DecodingConfig | None = None,
) -> tuple[list[Review], ReplyCache]:
    """The checkout's full review of every fixture, findings and timing kept
    (`replay_pipeline` keeps only rule and severity)."""
    return _drive(grug, corpus, gateway_url, cache_dir, workers, _review_detail, seed=seed, decoding=decoding)
