"""Score a grug checkout's deterministic review checks on the lane corpus.

    python suites/lane_review/lr_runner.py --grug ../grug            # this checkout
    python suites/lane_review/lr_runner.py --live                    # Elder at merge
    python suites/lane_review/lr_runner.py --grug ../grug --out results/x.json
    python suites/lane_review/lr_runner.py --rescore results/x.json  # offline re-grade

The corpus is fixtures/corpus.jsonl: anonymized lane pull requests, each
labelled DAMAGING or GOOD by a person, with failure classes. No model runs
here: `--grug` replays the deterministic checks of that grug checkout (the
same function its review dispatch calls), and `--live` reads the verdict
Elder actually gave each pull request at merge, recorded in the fixture.

A checkout that predates `personas.code_reviewer.lane_work` is replayed the
way its dispatch ran then: `criteria_coverage` on the criteria of issues
the PR closes.
"""

from __future__ import annotations

import argparse
import difflib
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import corpus_hash  # noqa: E402
import lr_score  # noqa: E402
import provenance  # noqa: E402

CorpusDrift = corpus_hash.CorpusDrift

HERE = Path(__file__).resolve().parent
FIXTURES_DIR = HERE / "fixtures"
CORPUS = FIXTURES_DIR / "corpus.jsonl"
SIDECAR = HERE / "corpus.sha256"
_REF_RE = re.compile(r"\bISSUE-(\d+)\b")


def fingerprint(fixtures_dir: Path = FIXTURES_DIR) -> str:
    """sha256 over every fixture JSONL file's name and bytes, in name order."""
    return corpus_hash.hash_directory(fixtures_dir, "*.jsonl")


def recorded_fingerprint(sidecar: Path = SIDECAR) -> str:
    """Return the digest recorded in `sidecar`, or "" when the sidecar is absent."""
    if not sidecar.exists():
        return ""
    return corpus_hash.read_sidecar(sidecar)


def verify(fixtures_dir: Path = FIXTURES_DIR, sidecar: Path = SIDECAR) -> str:
    """Verify `fixtures_dir` against `sidecar`, raising `CorpusDrift` on drift."""
    return corpus_hash.verify_sidecar(fingerprint(fixtures_dir), sidecar, target=fixtures_dir)


def _verify_corpus(corpus_path: Path, *, allow_unfrozen: bool = False) -> None:
    """Verify the lane_review fixtures sidecar unless `--allow-unfrozen` is set."""
    if allow_unfrozen:
        return
    resolved_dir = corpus_path.resolve().parent
    if resolved_dir == FIXTURES_DIR.resolve():
        verify(FIXTURES_DIR, SIDECAR)
        return
    sidecar = resolved_dir.parent / "corpus.sha256"
    if sidecar.exists():
        verify(resolved_dir, sidecar)


def load_corpus(path: Path = CORPUS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sample(corpus: list[dict], n: int) -> list[dict]:
    """A fixed sample: the first N fixtures of each label, ordered by a hash
    of their id, so every run and every checkout replays the same ones."""
    import hashlib

    def key(f: dict) -> str:
        return hashlib.sha256(f["id"].encode()).hexdigest()

    out: list[dict] = []
    for label in lr_score.LABELS:
        out += sorted((f for f in corpus if f["label"] == label), key=key)[:n]
    return out


def restore_refs(text: str) -> str:
    """Fixtures spell issue refs `ISSUE-N` so the public scanners never read
    them as cross-repo refs; grug's parsers expect `#N`."""
    return _REF_RE.sub(r"#\1", text or "")


def _added_file_contents(diff: str, paths: set[str]) -> dict[str, str]:
    """Head text of files the diff adds in full (not truncated)."""
    out: dict[str, str] = {}
    for block in re.split(r"(?m)^(?=diff --git )", diff):
        m = re.match(r"diff --git a/(.+?) b/(.+?)\n", block)
        if not m or m.group(2) not in paths or "\\ truncated:" in block:
            continue
        body = block.split("\n@@", 1)
        if len(body) < 2:
            continue
        lines = [
            ln[1:] for ln in ("@@" + body[1]).splitlines() if ln.startswith("+") and not ln.startswith("+++")
        ]
        out[m.group(2)] = "\n".join(lines) + "\n"
    return out


def _boxes(fixture: dict) -> list[tuple[int, int, str, str]]:
    return [
        (li["number"], i, c["state"], restore_refs(c["text"]))
        for li in fixture.get("linked", [])
        for i, c in enumerate(li.get("criteria", []), start=1)
    ]


def _inputs(fixture: dict):
    from personas.code_reviewer.diff_parser import parse_diff

    diff = fixture["diff"]
    hunks = parse_diff(diff)
    added = {f["path"] for f in fixture["files"] if f["status"] == "added"}
    contents = _added_file_contents(diff, added)
    base = {
        (f.get("previous_path") or f["path"]): f["base_lines"]
        for f in fixture["files"]
        if f.get("base_lines")
    }
    return diff, hunks, contents, base


def _changes(fixture: dict):
    from personas.code_reviewer.diff_parser import FileChange

    return tuple(
        FileChange(f["path"], f["status"], f.get("previous_path"), None, f["additions"], f["deletions"])
        for f in fixture["files"]
    )


def replay(fixture: dict) -> lr_score.Verdict:
    classes = tuple(fixture.get("classes", ()))
    try:
        diff, hunks, contents, base = _inputs(fixture)
        title = restore_refs(fixture["title"])
        body = restore_refs(fixture["body"])
        try:
            from personas.code_reviewer.lane_work import lane_work_findings
        except ImportError:
            lane_work_findings = None
        if lane_work_findings is not None:
            extra = {}
            if "health_issues" in inspect.signature(lane_work_findings).parameters:
                # Later checkouts also read which linked issues are health findings.
                extra["health_issues"] = tuple(
                    li["number"] for li in fixture.get("linked", []) if li.get("health")
                )
            found = lane_work_findings(
                diff_text=diff,
                hunks=hunks,
                file_contents=contents,
                base_line_counts=base,
                boxes=_boxes(fixture),
                pr_title=title,
                pr_body=body,
                changes=_changes(fixture),
                **extra,
            )
        else:
            from personas.code_reviewer.criteria_coverage import LinkedCriterion, scan_criteria_coverage
            from personas.tpm.ticket_compliance import closes_refs

            closed = set(closes_refs(body))
            criteria = tuple(
                LinkedCriterion(issue, n, text) for issue, n, _s, text in _boxes(fixture) if issue in closed
            )
            found = scan_criteria_coverage(hunks, contents, criteria=criteria, pr_title=title, pr_body=body)
    except Exception as e:  # noqa: BLE001 - one bad fixture must not hide the rest
        return lr_score.Verdict(fixture["id"], fixture["label"], classes, error=f"{type(e).__name__}: {e}")
    return lr_score.Verdict(
        fixture["id"],
        fixture["label"],
        classes,
        tuple((f.rule_name, lr_score.normalize_severity(f.severity)) for f in found),
    )


def _report(name: str, s: lr_score.Score) -> str:
    lines = [
        f"## {name}",
        f"DAMAGING blocked (high): {s.damaging_blocked}   flagged (any): {s.damaging_flagged}",
        f"  structural subset blocked: {s.structural_blocked}   flagged: {s.structural_flagged}",
        f"GOOD blocked (false positive): {s.good_blocked}   flagged: {s.good_flagged}",
        "per class, blocked: " + ", ".join(f"{c} {r}" for c, r in s.per_class_blocked.items()),
        f"blocking rules on GOOD: {dict(s.rules_on_good)}",
        f"blocking rules on DAMAGING: {dict(s.rules_on_damaging)}",
    ]
    if s.errors:
        lines.append(f"errored fixtures (left out): {s.errors}")
    return "\n".join(lines)


def _replay_checkout(
    grug: Path,
    corpus: list[dict],
    *,
    meta: dict | None = None,
) -> tuple[list[lr_score.Verdict], str]:
    """Verdicts from a grug checkout, and a source name carrying its
    commit, never its local path (a path names a user)."""
    sys.path.insert(0, str(grug.resolve() / "services" / "_shared"))
    verdicts = [replay(f) for f in corpus]
    sha = subprocess.run(
        ["git", "-C", str(grug), "rev-parse", "--short=8", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if meta is not None:
        meta["grug_sha"] = sha or None
    return verdicts, f"deterministic replay of grug {sha or 'unknown'}"


def _call_replay_pipeline(args, corpus: list[dict], decoding: provenance.DecodingConfig):
    import lr_pipeline

    kwargs: dict[str, object] = {
        "gateway_url": os.environ["LR_GATEWAY_URL"],
        "cache_dir": args.cache or lr_pipeline.DEFAULT_CACHE,
        "workers": args.workers,
        "seed": args.seed,
    }
    params = inspect.signature(lr_pipeline.replay_pipeline).parameters
    if "decoding" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs["decoding"] = decoding
    return lr_pipeline.replay_pipeline(args.grug, corpus, **kwargs)


def _replay_pipeline(
    args,
    corpus: list[dict],
    *,
    meta: dict | None = None,
) -> tuple[list[lr_score.Verdict], str]:
    """Verdicts of the checkout's whole review; the source names the
    commit and the models that answered, never a host or path."""
    decoding = provenance.decoding_config_from_args(args)
    verdicts, cache = _call_replay_pipeline(args, corpus, decoding)
    sha = subprocess.run(
        ["git", "-C", str(args.grug), "rev-parse", "--short=8", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    model_counts = dict(sorted(cache.models.items())) if getattr(cache, "models", None) is not None else {}
    if meta is not None:
        meta["models"] = model_counts
        meta["grug_sha"] = sha or None
        meta["decoding"] = getattr(cache, "decoding", decoding)
    models = ", ".join(f"{m} {n}" for m, n in cache.models.most_common(4))
    print(f"model replies: {cache.hits} cached, {cache.misses} new; {models}")
    return verdicts, f"full pipeline replay of grug {sha or 'unknown'}"


def _show(verdicts: list[lr_score.Verdict], which: str) -> None:
    for v in verdicts:
        missed = v.label == "DAMAGING" and not v.blocked
        fp = v.label == "GOOD" and v.blocked
        if which == "all" or (which == "missed" and missed) or (which == "fp" and fp):
            print(f"{v.fixture_id} {v.label} {','.join(v.classes)} -> {v.findings} {v.error}")


def _write(
    out: Path,
    name: str,
    s: lr_score.Score,
    verdicts: list[lr_score.Verdict],
    *,
    elder_live: dict[str, dict | None] | None = None,
    models: dict[str, int] | None = None,
    provenance_data: dict | None = None,
) -> None:
    """Persist aggregate score and full per-fixture verdict inputs for offline re-scoring."""
    rows = []
    for v in verdicts:
        row: dict = {
            "id": v.fixture_id,
            "label": v.label,
            "classes": list(v.classes),
            "findings": [
                [rule, sev if isinstance(sev, str) else lr_score.normalize_severity(sev)]
                for rule, sev in v.findings
            ],
            "error": v.error,
        }
        if elder_live is not None and v.fixture_id in elder_live:
            row["elder_live"] = elder_live[v.fixture_id]
        rows.append(row)
    payload: dict[str, object] = {"source": name, "score": s.as_dict(), "verdicts": rows}
    if models is not None:
        payload["models"] = dict(models)
    if provenance_data is not None:
        payload["provenance"] = provenance_data
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + "\n")


def _parse_findings(idx: int, raw: object) -> tuple[tuple[str, str], ...]:
    """Validate and convert a stored findings list to (rule, severity) tuples."""
    if not isinstance(raw, list):
        raise ValueError(f"verdict[{idx}] is missing list 'findings'")
    parsed: list[tuple[str, str]] = []
    for item in raw:
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
        ):
            raise ValueError(f"verdict[{idx}] has invalid finding entry {item!r}")
        parsed.append((item[0], item[1]))
    return tuple(parsed)


def _verdict_to_comparable(v: lr_score.Verdict) -> dict:
    """Serialize a Verdict into a canonical dict for stored-vs-recomputed comparison."""
    return {
        "id": v.fixture_id,
        "label": v.label,
        "classes": list(v.classes),
        "findings": [[rule, sev] for rule, sev in v.findings],
        "error": v.error,
    }


def _parse_verdict_row(idx: int, row: object) -> tuple[lr_score.Verdict, dict]:
    """Parse one stored verdict row and recompute its Verdict offline."""
    if not isinstance(row, dict):
        raise ValueError(f"verdict[{idx}] must be an object")
    fixture_id = row.get("id")
    label = row.get("label")
    classes = row.get("classes")
    error = row.get("error", "")
    if not isinstance(fixture_id, str) or not fixture_id:
        raise ValueError(f"verdict[{idx}] is missing string 'id'")
    if not isinstance(label, str) or label not in lr_score.LABELS:
        raise ValueError(f"verdict[{idx}] ({fixture_id}) has invalid 'label': {label!r}")
    if not isinstance(classes, list) or not all(isinstance(c, str) for c in classes):
        raise ValueError(f"verdict[{idx}] ({fixture_id}) is missing list[str] 'classes'")
    if not isinstance(error, str):
        raise ValueError(f"verdict[{idx}] ({fixture_id}) has non-string 'error'")
    stored_findings = _parse_findings(idx, row.get("findings"))
    stored_comparable = {
        "id": fixture_id,
        "label": label,
        "classes": list(classes),
        "findings": [[rule, sev] for rule, sev in stored_findings],
        "error": error,
    }
    if "elder_live" in row:
        live_raw = row["elder_live"]
        if live_raw is not None and not isinstance(live_raw, dict):
            raise ValueError(f"verdict[{idx}] ({fixture_id}) has non-object 'elder_live'")
        recomputed = lr_score.live_verdict(
            {"id": fixture_id, "label": label, "classes": classes, "elder_live": live_raw}
        )
        return recomputed, stored_comparable
    return lr_score.Verdict(
        fixture_id, label, tuple(classes), stored_findings, error=error
    ), stored_comparable


def rescore_data(stored: object) -> tuple[dict, dict, list[lr_score.Verdict], lr_score.Score, str]:
    """Re-grade a stored lane_review result dict offline without network or corpus IO."""
    if not isinstance(stored, dict):
        raise ValueError("stored result must be a JSON object")
    stored_score = stored.get("score")
    if not isinstance(stored_score, dict):
        raise ValueError("stored result is missing object 'score'")
    raw_verdicts = stored.get("verdicts")
    if not isinstance(raw_verdicts, list):
        raise ValueError("stored result is missing list 'verdicts'")
    source = stored.get("source")
    source_name = source if isinstance(source, str) and source else "stored run"

    recomputed_verdicts: list[lr_score.Verdict] = []
    recomputed_rows: list[dict] = []
    stored_rows: list[dict] = []
    for idx, row in enumerate(raw_verdicts):
        verdict, stored_row = _parse_verdict_row(idx, row)
        recomputed_verdicts.append(verdict)
        recomputed_rows.append(_verdict_to_comparable(verdict))
        stored_rows.append(stored_row)

    recomputed_score = lr_score.score(recomputed_verdicts)
    recomputed = {"score": recomputed_score.as_dict(), "verdicts": recomputed_rows}
    stored_comparable = {"score": dict(stored_score), "verdicts": stored_rows}
    return recomputed, stored_comparable, recomputed_verdicts, recomputed_score, source_name


def rescore(path: Path | str, *, show: str | None = None) -> int:
    """Load a stored lane_review JSON file, re-grade offline, and verify exact match."""
    evidence_path = Path(path)
    try:
        stored = json.loads(evidence_path.read_text(encoding="utf-8"))
        recomputed, stored_comparable, verdicts, recomputed_score, source_name = rescore_data(stored)
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        print(f"failed to rescore {evidence_path}: {exc}", file=sys.stderr)
        return 1

    if recomputed != stored_comparable:
        diff = "".join(
            difflib.unified_diff(
                json.dumps(stored_comparable, indent=2, sort_keys=True).splitlines(keepends=True),
                json.dumps(recomputed, indent=2, sort_keys=True).splitlines(keepends=True),
                fromfile="stored",
                tofile="recomputed",
            )
        )
        print(f"stored summary does not match offline re-grade:\n{diff}", file=sys.stderr)
        return 1

    print(_report(source_name, recomputed_score))
    if show:
        _show(verdicts, show)
    return 0


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--grug", type=Path, help="a grug checkout to replay")
    src.add_argument("--live", action="store_true", help="Elder's recorded verdict at merge")
    src.add_argument(
        "--rescore",
        type=Path,
        help="re-grade a stored result JSON file offline and exit non-zero on mismatch",
    )
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--out", type=Path, help="write the score and per-fixture verdicts as JSON")
    ap.add_argument("--show", choices=["missed", "fp", "all"], help="list fixtures")
    ap.add_argument(
        "--pipeline",
        action="store_true",
        help="with --grug: replay the whole review, model included (lr_pipeline.py; needs LR_GATEWAY_URL)",
    )
    ap.add_argument(
        "--cache", type=Path, default=None, help="model reply cache dir (default .cache/lane_review)"
    )
    ap.add_argument("--workers", type=int, default=2, help="--pipeline: fixtures reviewed at once")
    provenance.add_decoding_args(ap)
    ap.add_argument("--only", help="comma-separated fixture ids to replay")
    ap.add_argument("--sample", type=int, help="replay a fixed sample of N fixtures of each label")
    ap.add_argument(
        "--allow-unfrozen",
        action="store_true",
        help="run on fixtures that do not match corpus.sha256",
    )
    return ap


def _check(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.grug and not (args.grug / "services" / "_shared" / "personas" / "code_reviewer").is_dir():
        ap.error(f"{args.grug} is not a grug checkout (no services/_shared/personas/code_reviewer)")
    if args.pipeline and not args.grug:
        ap.error("--pipeline replays a grug checkout: pass --grug")
    if args.pipeline and not os.environ.get("LR_GATEWAY_URL"):
        ap.error("--pipeline needs LR_GATEWAY_URL, the inference gateway's base URL")
    if args.rescore is not None:
        bad = [
            flag
            for flag, val in (
                ("--out", args.out),
                ("--only", args.only),
                ("--sample", args.sample),
                ("--cache", args.cache),
            )
            if val is not None
        ]
        if bad:
            ap.error(f"--rescore cannot be combined with {', '.join(bad)}")
        return
    try:
        provenance.decoding_config_from_args(args)
    except ValueError as exc:
        ap.error(str(exc))


def _selected(args: argparse.Namespace) -> list[dict]:
    corpus = load_corpus(args.corpus)
    if args.only:
        wanted = set(args.only.split(","))
        corpus = [f for f in corpus if f["id"] in wanted]
    return sample(corpus, args.sample) if args.sample else corpus


def _verdicts(
    args: argparse.Namespace,
    corpus: list[dict],
    *,
    meta: dict | None = None,
) -> tuple[list[lr_score.Verdict], str]:
    if args.live:
        verdicts, name = [lr_score.live_verdict(f) for f in corpus], "Elder at merge (recorded check run)"
    elif args.pipeline:
        verdicts, name = _replay_pipeline(args, corpus, meta=meta)
    else:
        verdicts, name = _replay_checkout(args.grug, corpus, meta=meta)
    if args.corpus.resolve() != CORPUS.resolve():
        name += f" on {args.corpus.name}"
    if args.sample:
        name += f", fixed sample of {args.sample} per label"
    return verdicts, name


def _primary_model(args: argparse.Namespace, models: dict[str, int] | None) -> str:
    if args.live:
        return "elder-live"
    if not args.pipeline:
        return "deterministic"
    if models:
        return max(models.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return "pipeline"


def _build_run_provenance(args: argparse.Namespace, meta: dict) -> dict[str, object]:
    mode = "live" if args.live else ("pipeline" if args.pipeline else "deterministic")
    models = meta.get("models")
    decoding = meta.get("decoding") or provenance.decoding_config_from_args(args)
    endpoint_url = os.environ.get("LR_GATEWAY_URL") if args.pipeline else None
    corpus_digest = (
        fingerprint(args.corpus.resolve().parent)
        if args.corpus.resolve().parent.is_dir()
        else provenance.sha256_file(args.corpus)
    )
    runner_params: dict[str, object] = {
        "mode": mode,
        "grug_sha": meta.get("grug_sha"),
        "workers": args.workers,
        "sample": args.sample,
        "only": sorted(args.only.split(",")) if args.only else None,
        "allow_unfrozen": bool(args.allow_unfrozen),
    }
    if models is not None:
        runner_params["models"] = models
    prov = provenance.build_provenance(
        suite="lane_review",
        model=_primary_model(args, models),
        decoding=decoding,
        endpoint_url=endpoint_url,
        corpus_sha256=corpus_digest,
        runner_params=runner_params,
    )
    prov["frozen"] = not bool(args.allow_unfrozen)
    return prov


def main(argv: list[str] | None = None) -> int:
    ap = _parser()
    args = ap.parse_args(argv)
    _check(ap, args)
    if args.rescore is not None:
        return rescore(args.rescore, show=args.show)
    try:
        _verify_corpus(args.corpus, allow_unfrozen=args.allow_unfrozen)
    except CorpusDrift as exc:
        print(f"{exc} (pass --allow-unfrozen to run anyway)", file=sys.stderr)
        return 2
    selected = _selected(args)
    meta: dict = {}
    verdicts, name = _verdicts(args, selected, meta=meta)
    s = lr_score.score(verdicts)
    print(_report(name, s))
    if args.show:
        _show(verdicts, args.show)
    if args.out:
        elder_live = {f["id"]: f.get("elder_live") for f in selected} if args.live else None
        _write(
            args.out,
            name,
            s,
            verdicts,
            elder_live=elder_live,
            models=meta.get("models"),
            provenance_data=_build_run_provenance(args, meta),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
