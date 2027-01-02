"""A frozen slice of curated review comments for the review_quality suite.

Each row pairs a unified diff with one real review comment, its intent, and a
judgment the public record proves: acted on (the fix commit is recorded in the
sidecar's provenance) or declined (the review thread's decline reply, whose
reason the row carries; acted-on rows omit it). The cases come from merged
pull requests in public quadseven repositories only; the comment text and the
diff hunk are verbatim excerpts from those threads, and the provenance map in
the metadata sidecar names the repository, the pull request, the review-thread
comment and, for acted-on rows, the fix commit for every row id. The labels
stay pending a maintainer labeling every row: no reviewer is graded against
them until that pass has read and accepted the evidence.
A maintainer's labels live in labeled_review_comments.labels.json beside
the frozen files: the plain regeneration reads that file when it is there
and the frozen files follow from it, so a regeneration cannot drop a
maintainer's judgment.
The catalog holds 50 unique real cases; their mix of change kinds is whatever
the sources yielded, and the sidecar reports the strata so the slice's bias
stays visible. Row order is shuffled deterministically from a seed so the
frozen slice is reproducible. validate_corpus also refuses a row whose
published text matches the repository leak scanner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import leakscan  # noqa: E402

SEED = 20261120
SLICE_SIZE = 50

KINDS = ("refactor", "bug_fix", "feature", "config", "dependency_bump")
JUDGMENTS = ("acted_on", "declined")

# Where the acted_on / declined labels come from: the public record of each
# review thread (a named fix commit, or the decline reply in the thread).
LABEL_SOURCE = "public-pr-review-thread-outcomes"

_HERE = Path(__file__).resolve().parent
CATALOG_FILE = _HERE / "labeled_review_comments_catalog.json"
DATA_FILE = _HERE / "labeled_review_comments.json"
METADATA_FILE = _HERE / "labeled_review_comments.metadata.json"
LABELS_FILE = _HERE / "labeled_review_comments.labels.json"

_REQUIRED_FIELDS = frozenset({"row_id", "change_kind", "judgment", "diff", "review_comment", "intent"})


@dataclass(frozen=True)
class CuratedCase:
    """One real review-comment case with the public record that proves its label."""

    change_kind: str
    diff: str
    review_comment: str
    intent: str
    judgment: str
    decline_reason: str | None = None
    provenance: dict | None = None


def _load_catalog() -> tuple[CuratedCase, ...]:
    """Load the curated real cases from the catalog beside this module.

    The catalog is the curation record: each case holds the finding text, the
    diff hunk it anchored, the change's intent, the judgment the public record
    proves, and the provenance naming the pull request, the review-thread
    comment, and for acted-on rows the fix commit. A case without provenance
    fails the load.
    """
    payload = json.loads(CATALOG_FILE.read_text(encoding="utf-8"))
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{CATALOG_FILE}: must hold a non-empty cases list")
    loaded: list[CuratedCase] = []
    for case in cases:
        prov = case.get("provenance")
        if not isinstance(prov, dict) or not prov.get("repo") or not prov.get("pr"):
            raise ValueError("every catalog case names its public provenance")
        if not prov.get("comment_id"):
            raise ValueError("every catalog case names its review-thread comment id")
        if case["judgment"] == "acted_on" and not prov.get("fix_commit"):
            raise ValueError("every acted_on catalog case names the fix commit that proves it")
        if case["judgment"] == "declined" and not case.get("decline_reason"):
            raise ValueError("every declined catalog case carries its decline reason")
        loaded.append(
            CuratedCase(
                change_kind=case["change_kind"],
                diff=case["diff"],
                review_comment=case["review_comment"],
                intent=case["intent"],
                judgment=case["judgment"],
                decline_reason=case.get("decline_reason"),
                provenance=prov,
            )
        )
    return tuple(loaded)


CURATED_CASES: tuple[CuratedCase, ...] = _load_catalog()


def _validate_row_id(row_id: object, index: int, seen_row_ids: dict[str, int], errors: list[str]) -> str:
    """Check row_id is a unique non-empty string and return its display form."""
    if not isinstance(row_id, str) or not row_id.strip():
        errors.append(f"<index:{index}>: row_id must be a non-empty string")
    elif row_id in seen_row_ids:
        errors.append(f"duplicate row_id {row_id!r} at indices {seen_row_ids[row_id]} and {index}")
    else:
        seen_row_ids[row_id] = index
    return str(row_id)


def _validate_decline_reason(row: dict, row_id: str, judgment: object, errors: list[str]) -> None:
    """Require a decline_reason for declined rows and forbid it on acted_on rows."""
    if judgment == "declined":
        reason = row.get("decline_reason")
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"{row_id}: declined row must include a non-empty decline_reason")
    elif judgment == "acted_on" and "decline_reason" in row:
        errors.append(f"{row_id}: acted_on row must not include decline_reason")


def _validate_text_fields(row: dict, row_id: str, errors: list[str]) -> None:
    """Check diff, review_comment, and intent are non-empty strings of the right shape."""
    diff = row["diff"]
    if not isinstance(diff, str) or not diff.startswith("diff --git"):
        errors.append(f"{row_id}: diff must start with 'diff --git'")
    comment = row["review_comment"]
    if not isinstance(comment, str) or not comment.strip():
        errors.append(f"{row_id}: review_comment must be a non-empty string")
    intent = row["intent"]
    if not isinstance(intent, str) or not intent.strip():
        errors.append(f"{row_id}: intent must be a non-empty string")


def _validate_row_values(row: dict, row_id: str, errors: list[str]) -> str:
    """Validate one row's categorical and text fields and return its judgment as text."""
    kind = row["change_kind"]
    if kind not in KINDS:
        errors.append(f"{row_id}: invalid change_kind {kind!r}")
    judgment = row["judgment"]
    if judgment not in JUDGMENTS:
        errors.append(f"{row_id}: invalid judgment {judgment!r}")
    _validate_decline_reason(row, row_id, judgment, errors)
    _validate_text_fields(row, row_id, errors)
    return str(judgment)


def _triple_for(row: dict) -> tuple[str, str, str] | None:
    """Return the row's identity triple when all three parts are strings."""
    diff = row["diff"]
    comment = row["review_comment"]
    intent = row["intent"]
    if isinstance(diff, str) and isinstance(comment, str) and isinstance(intent, str):
        return (diff, comment, intent)
    return None


def _validate_triples(triples: dict[tuple[str, str, str], list[tuple[str, str]]], errors: list[str]) -> None:
    """Report duplicate and contradictory label errors for repeated identity triples."""
    for entries in triples.values():
        if len(entries) <= 1:
            continue
        colliding_ids = [rid for rid, _ in entries]
        judgments = sorted({j for _, j in entries})
        if len(judgments) > 1:
            errors.append(
                f"contradictory labels {judgments} for identical (diff, review_comment, intent) "
                f"triple across row_ids {colliding_ids}"
            )
        errors.append(f"duplicate (diff, review_comment, intent) triple across row_ids {colliding_ids}")


def published_text(row: dict) -> str:
    """Join the row fields that are published, in a fixed order."""
    fields = ("diff", "review_comment", "intent", "decline_reason")
    return "\n".join(row[name] for name in fields if isinstance(row.get(name), str))


def leak_findings(text: str) -> list[tuple[str, str, int, str]]:
    """Scan one block with the repo leak scanner.

    Built-in patterns always run. Nickname terms run when
    `tools/leakscan.local.txt` (or `LEAKSCAN_TERMS`) is present; a missing
    default file loads zero terms and does not raise.
    """
    patterns = [*leakscan.PATTERNS, *leakscan.load_terms(None)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "row.txt"
        path.write_text(text, encoding="utf-8")
        return leakscan.scan_tree(path, patterns)


def _leak_class_label(name: str) -> str:
    """Class name safe to print. A local term's label embeds the term, so drop it."""
    if name.startswith("local-term["):
        return "local-term"
    return name


def _reject_leaks(row: dict, row_id: str, errors: list[str]) -> None:
    """Record leak-scanner class names for one row. The matched text stays out."""
    classes = sorted({_leak_class_label(name) for name, _, _, _ in leak_findings(published_text(row))})
    if classes:
        errors.append(f"{row_id}: leak scan found {', '.join(classes)}")


def validate_corpus(rows: list[dict]) -> None:
    """Validate corpus invariants and fail closed on duplicates or contradictions.

    Checks every row for required fields, valid change_kind/judgment, matched
    decline_reason presence/absence, unique row_ids, zero contradictory labels
    for identical (diff, review_comment, intent) triples, zero duplicate
    (diff, review_comment, intent) triples, and zero leak-scanner findings in
    the published text.
    """
    errors: list[str] = []
    seen_row_ids: dict[str, int] = {}
    triples: dict[tuple[str, str, str], list[tuple[str, str]]] = {}

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"<index:{index}>: row must be a mapping")
            continue
        row_id = row.get("row_id", f"<index:{index}>")
        missing = _REQUIRED_FIELDS - set(row)
        if missing:
            errors.append(f"{row_id}: missing required fields {sorted(missing)}")
            continue

        display_id = _validate_row_id(row_id, index, seen_row_ids, errors)
        judgment = _validate_row_values(row, display_id, errors)
        _reject_leaks(row, display_id, errors)
        triple = _triple_for(row)
        if triple is not None:
            triples.setdefault(triple, []).append((display_id, judgment))

    _validate_triples(triples, errors)
    if errors:
        raise ValueError("Invalid labeled review corpus:\n- " + "\n- ".join(errors))


def select_cases(seed: int = SEED, n: int = SLICE_SIZE) -> list[CuratedCase]:
    """Pick `n` cases in the deterministic seed order the frozen rows publish."""
    if n < 0 or n > len(CURATED_CASES):
        raise ValueError(f"Requested slice size {n} is out of range (0..{len(CURATED_CASES)})")

    rng = random.Random(f"labeled-corpus:{seed}")  # noqa: S311 - deterministic corpus layout, not security
    ordered = list(CURATED_CASES)
    rng.shuffle(ordered)
    return ordered[:n]


def build_corpus(seed: int = SEED, n: int = SLICE_SIZE) -> list[dict]:
    """Build `n` unique curated review-comment rows, ordered deterministically from `seed`."""
    selected = select_cases(seed, n)

    rows: list[dict] = []
    for index, case in enumerate(selected):
        row: dict = {
            "row_id": f"rq-{index + 1:04d}",
            "change_kind": case.change_kind,
            "judgment": case.judgment,
            "diff": case.diff,
            "review_comment": case.review_comment,
            "intent": case.intent,
        }
        if case.judgment == "declined":
            row["decline_reason"] = case.decline_reason
        rows.append(row)

    validate_corpus(rows)
    return rows


def row_hash(row: dict) -> str:
    """Short, deterministic hash of one row's canonical form."""
    canonical = json.dumps(row, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def corpus_digest(rows: list[dict]) -> str:
    """sha256 over every row's id and canonical JSON, in row order."""
    h = hashlib.sha256()
    for row in rows:
        h.update(row["row_id"].encode() + b"\0" + json.dumps(row, sort_keys=True).encode() + b"\0")
    return h.hexdigest()


def strata(rows: list[dict]) -> list[dict]:
    """Report the share of each change kind, including kinds with zero rows."""
    counts = {kind: 0 for kind in KINDS}
    for row in rows:
        counts[row["change_kind"]] += 1
    return [{"label": kind, "n": counts[kind]} for kind in KINDS]


def apply_labels(rows: list[dict], labels: dict[str, dict]) -> list[dict]:
    """Apply a maintainer's labels to every row and return the relabeled slice.

    labels maps row_id to an entry with only "judgment" and, for declined
    rows, "decline_reason". Coverage must be exact: every row labeled, no
    unknown row named. A declined row carries a non-empty decline_reason; an
    acted-on row carries none (an explicit null is accepted and dropped).
    Nothing but the label fields moves: diff, comment, intent and change_kind
    are the frozen slice's content. Fails closed on any malformed input
    before the caller sees a row.
    """
    by_id = {row["row_id"]: row for row in rows}
    unknown = sorted(set(labels) - set(by_id))
    if unknown:
        raise ValueError("labels name row_ids the corpus does not hold: " + ", ".join(unknown))
    missing = sorted(set(by_id) - set(labels))
    if missing:
        raise ValueError("labels are incomplete, no label for: " + ", ".join(missing))

    labeled: list[dict] = []
    for row in rows:
        entry = labels[row["row_id"]]
        if not isinstance(entry, dict) or set(entry) - {"judgment", "decline_reason"}:
            raise ValueError(f"{row['row_id']}: a label carries only judgment and decline_reason keys")
        judgment = entry.get("judgment")
        if judgment not in JUDGMENTS:
            raise ValueError(f"{row['row_id']}: judgment must be one of {', '.join(JUDGMENTS)}")
        reason = entry.get("decline_reason")
        new_row = dict(row)
        new_row["judgment"] = judgment
        if judgment == "declined":
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{row['row_id']}: a declined row carries a non-empty decline_reason")
            new_row["decline_reason"] = reason
        else:
            if reason is not None:
                raise ValueError(f"{row['row_id']}: an acted_on row carries no decline_reason")
            new_row.pop("decline_reason", None)
        labeled.append(new_row)
    validate_corpus(labeled)
    return labeled


def read_labels_file(path: Path) -> tuple[str, dict[str, dict]] | None:
    """Read a labels source file, or return None when it is absent.

    The file is a JSON object {"label_source": str, "labels": {row_id:
    label}}; the labels mapping itself is validated by apply_labels.
    """
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("labels"), dict):
        raise ValueError(f"{path}: a labels file is an object with label_source and labels mappings")
    source = payload.get("label_source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{path}: a labels file carries a non-empty label_source")
    return source, payload["labels"]


def _check_label_source_text(label_source: str) -> None:
    """Refuse a label_source whose text fails the repo leak scanner.

    The value lands in the public sidecar, so it goes past the same scan as
    the published row text. The matched text stays out of the error.
    """
    classes = sorted({_leak_class_label(name) for name, _, _, _ in leak_findings(label_source)})
    if classes:
        raise ValueError("label_source fails the repo leak scan: " + ", ".join(classes))


def _refuse_to_wipe_a_relabel() -> None:
    """Fail closed when a plain regeneration would drop a maintainer's labels."""
    if not METADATA_FILE.exists():
        return
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    if metadata.get("label_source") != LABEL_SOURCE:
        raise ValueError(
            "refusing to regenerate the slice: the sidecar's label_source is not "
            f"{LABEL_SOURCE} and {LABELS_FILE.name} does not stand beside the frozen "
            "files; restore the labels source or pass --apply-labels; nothing written"
        )


def write_corpus(
    seed: int = SEED,
    n: int = SLICE_SIZE,
    labels: dict[str, dict] | None = None,
    label_source: str | None = None,
) -> list[dict]:
    """Generate the curated slice and commit it to the frozen files.

    The maintainer's labels file is the source of the labels: when it stands
    beside the frozen files and no labels are passed, the plain call reads it
    and relabels the fresh build with it. When it is absent and the sidecar on
    disk records a relabeled slice, the plain call refuses before any write.
    With labels, every row is relabeled through apply_labels first, the sidecar
    records the given label_source instead of the placeholder constant, and
    the labels themselves are written to LABELS_FILE so they stay the source.
    label_source is free text landing in a public file, so it goes past the
    repo leak scanner before anything is written.
    """
    if label_source is not None and (not isinstance(label_source, str) or not label_source.strip()):
        raise ValueError("label_source must be a non-empty string")
    if labels is None:
        source = read_labels_file(LABELS_FILE)
        if source is not None:
            labels = source[1]
            if label_source is None:
                label_source = source[0]
        else:
            _refuse_to_wipe_a_relabel()
    if label_source is None:
        label_source = LABEL_SOURCE
    _check_label_source_text(label_source)
    rows = build_corpus(seed, n)
    if labels is not None:
        rows = apply_labels(rows, labels)
    DATA_FILE.write_text(
        json.dumps(rows, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    metadata = {
        "seed": seed,
        "total_rows": len(rows),
        "source": "suites/review_quality/rq_labeled_corpus.py",
        "label_source": label_source,
        "strata": strata(rows),
        "row_hashes": [row_hash(row) for row in rows],
        "digest": corpus_digest(rows),
        "provenance": {
            f"rq-{index + 1:04d}": case.provenance for index, case in enumerate(select_cases(seed, n))
        },
    }
    METADATA_FILE.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if labels is not None:
        LABELS_FILE.write_text(
            json.dumps(
                {"label_source": label_source, "labels": labels}, indent=2, sort_keys=True, ensure_ascii=True
            )
            + "\n",
            encoding="utf-8",
        )
    return rows


def _apply_labels_cli(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Run the --apply-labels path: validate, refuse cleanly, write, read back."""
    try:
        payload = json.loads(args.apply_labels.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("labels"), dict):
            raise SystemExit('labels file must be a JSON object with a "labels" mapping')
        labels = payload["labels"]
        source = args.label_source if args.label_source is not None else payload.get("label_source")
        if not isinstance(source, str) or not source.strip():
            raise SystemExit("a label_source is required, in the file or via --label-source")

        rows = apply_labels(build_corpus(), labels)
        if args.dry_run:
            counts = {judgment: 0 for judgment in JUDGMENTS}
            for row in rows:
                counts[row["judgment"]] += 1
            print(
                f"dry run: {len(rows)} rows labeled; {counts}; digest {corpus_digest(rows)}; nothing written"
            )
            return 0

        write_corpus(labels=labels, label_source=source)
    except (ValueError, OSError) as exc:
        # a refusal (shape, coverage, the wipe guard, the leak scan) or a
        # labels path that is not there exits with its own message instead
        # of a traceback that buries it
        raise SystemExit(str(exc)) from None

    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    if not _written_slice_matches(rows, labels, source):
        raise SystemExit("the files on disk do not match the relabeled slice; inspect by hand")
    print(f"applied {len(labels)} labels; label_source {source}; digest {metadata['digest']}")
    return 0


def _written_slice_is(rows: list[dict]) -> bool:
    """True when the frozen files on disk carry exactly these rows."""
    stored = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    return (
        stored == rows
        and metadata["row_hashes"] == [row_hash(row) for row in rows]
        and metadata["digest"] == corpus_digest(rows)
        and metadata["total_rows"] == len(rows)
    )


def _written_slice_matches(rows: list[dict], labels: dict[str, dict], source: str) -> bool:
    """True when the three files on disk carry exactly what was written."""
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    return (
        _written_slice_is(rows)
        and metadata["label_source"] == source
        and read_labels_file(LABELS_FILE) == (source, labels)
    )


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate the frozen labeled slice; with --apply-labels, apply a "
            "maintainer's labels to every row, record their source, and write "
            "it beside the frozen files."
        )
    )
    parser.add_argument(
        "--apply-labels",
        type=Path,
        default=None,
        help=(
            'path to a labels JSON: {"label_source": "...", "labels": '
            '{"rq-0001": {"judgment": "acted_on" | "declined", "decline_reason": "..."}}}'
        ),
    )
    parser.add_argument(
        "--label-source",
        default=None,
        help="override the label_source the labels file records",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the labels and report the counts, write nothing",
    )
    args = parser.parse_args(argv)

    if args.apply_labels is None:
        if args.dry_run or args.label_source is not None:
            parser.error(
                "--dry-run and --label-source need --apply-labels; without it "
                "the plain call regenerates the slice from the labels source "
                "beside the frozen files"
            )
        try:
            rows = write_corpus()
        except (ValueError, OSError) as exc:
            raise SystemExit(str(exc)) from None
        if not _written_slice_is(rows):
            raise SystemExit("the files on disk do not match the slice; inspect by hand")
        print(f"wrote {len(rows)} rows; digest {corpus_digest(rows)}")
        return 0
    return _apply_labels_cli(parser, args)


if __name__ == "__main__":
    raise SystemExit(_cli())
