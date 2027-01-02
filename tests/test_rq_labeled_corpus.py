"""Pins the labeled review-comment corpus for the review_quality suite.

The slice is frozen: regenerating it from the seed must reproduce the committed
rows bit for bit. Declined rows carry a context-specific decline reason;
acted-on rows omit it. The metadata sidecar reports the seed, the strata of
change kinds, a hash for every row, a corpus digest, the public-review-thread
label source, and the provenance that names each row's pull request, review
thread and fix commit.

These tests pin the slice's bytes and enforce corpus integrity: 50 unique
(diff, review_comment, intent) triples, zero contradictory labels, strata
reported for all change kinds, and fail-closed validation against duplicates
and label contradictions.
"""

import copy
import json
from pathlib import Path

import leakscan
import pytest
import rq_labeled_corpus

# Pinned by hand from the committed sidecar. Any change to the curated catalog,
# ordering, or serialization changes this value and fails the test below, so a
# drift in build_corpus is caught rather than regenerated into agreement.
EXPECTED_DIGEST = "e5e8945e5c6c47a8c62913faa9235a3bf42550d2d9f70d60af2081639c83db92"


def _load_rows() -> list[dict]:
    return json.loads(rq_labeled_corpus.DATA_FILE.read_text(encoding="utf-8"))


def _load_metadata() -> dict:
    return json.loads(rq_labeled_corpus.METADATA_FILE.read_text(encoding="utf-8"))


def test_slice_is_deterministic_from_the_seed():
    first = rq_labeled_corpus.build_corpus()
    second = rq_labeled_corpus.build_corpus()
    assert first == second
    assert rq_labeled_corpus.corpus_digest(first) == rq_labeled_corpus.corpus_digest(second)


def test_row_count_matches_the_slice_size():
    rows = _load_rows()
    assert len(rows) == rq_labeled_corpus.SLICE_SIZE == 50


def test_every_row_has_the_required_shape():
    rows = _load_rows()
    for row in rows:
        assert set(row) >= {"row_id", "change_kind", "judgment", "diff", "review_comment", "intent"}
        assert row["change_kind"] in rq_labeled_corpus.KINDS
        assert row["judgment"] in rq_labeled_corpus.JUDGMENTS
        assert row["diff"].startswith("diff --git")
        assert row["review_comment"]
        assert row["intent"]


def test_declined_rows_carry_a_decline_reason_and_acted_on_rows_do_not():
    rows = _load_rows()
    declined = [row for row in rows if row["judgment"] == "declined"]
    acted = [row for row in rows if row["judgment"] == "acted_on"]
    assert declined, "the slice should contain at least one declined row"
    assert acted, "the slice should contain at least one acted-on row"
    for row in declined:
        assert "decline_reason" in row and row["decline_reason"].strip()
    for row in acted:
        assert "decline_reason" not in row


def test_fifty_unique_triples_and_zero_contradictory_labels():
    rows = _load_rows()
    by_triple: dict[tuple[str, str, str], set[str]] = {}
    for row in rows:
        triple = (row["diff"], row["review_comment"], row["intent"])
        by_triple.setdefault(triple, set()).add(row["judgment"])

    assert len(by_triple) == 50
    contradictions = [triple for triple, judgments in by_triple.items() if len(judgments) > 1]
    assert contradictions == []
    rq_labeled_corpus.validate_corpus(rows)


def test_strata_reported_in_metadata_matches_the_rows():
    rows = _load_rows()
    metadata = _load_metadata()
    by_kind = {kind: 0 for kind in rq_labeled_corpus.KINDS}
    by_kind_judgment: dict[str, dict[str, int]] = {
        kind: {j: 0 for j in rq_labeled_corpus.JUDGMENTS} for kind in rq_labeled_corpus.KINDS
    }
    for row in rows:
        by_kind[row["change_kind"]] += 1
        by_kind_judgment[row["change_kind"]][row["judgment"]] += 1

    reported = {entry["label"]: entry["n"] for entry in metadata["strata"]}
    assert reported == by_kind
    assert set(reported) == set(rq_labeled_corpus.KINDS)
    # the real cases carry whatever kind mix the sources yielded; the balance
    # the corpus commits to is the acted_on / declined split, half and half
    by_judgment = {judgment: 0 for judgment in rq_labeled_corpus.JUDGMENTS}
    for row in rows:
        by_judgment[row["judgment"]] += 1
    assert by_judgment == {
        "acted_on": rq_labeled_corpus.SLICE_SIZE // 2,
        "declined": rq_labeled_corpus.SLICE_SIZE // 2,
    }
    assert sum(reported.values()) == len(rows)


def test_metadata_reports_seed_and_total():
    metadata = _load_metadata()
    assert metadata["seed"] == rq_labeled_corpus.SEED
    assert metadata["total_rows"] == len(_load_rows())


def test_per_row_hashes_match_the_committed_rows():
    rows = _load_rows()
    metadata = _load_metadata()
    assert metadata["row_hashes"] == [rq_labeled_corpus.row_hash(row) for row in rows]


def test_metadata_digest_matches_the_rows_and_the_pinned_value():
    rows = _load_rows()
    metadata = _load_metadata()
    assert metadata["digest"] == rq_labeled_corpus.corpus_digest(rows)
    source = rq_labeled_corpus.read_labels_file(rq_labeled_corpus.LABELS_FILE)
    if source is None:
        assert metadata["digest"] == EXPECTED_DIGEST
        assert rq_labeled_corpus.corpus_digest(rq_labeled_corpus.build_corpus()) == EXPECTED_DIGEST
    else:
        # A maintainer's labels are the source of the committed slice, so the
        # placeholder pin does not apply; a fresh regeneration from the source
        # must reproduce the committed digest instead.
        fresh = rq_labeled_corpus.apply_labels(rq_labeled_corpus.build_corpus(), source[1])
        assert metadata["digest"] == rq_labeled_corpus.corpus_digest(fresh)
        assert metadata["label_source"] == source[0]


def test_metadata_names_the_public_record_as_the_label_source():
    metadata = _load_metadata()
    source = rq_labeled_corpus.read_labels_file(rq_labeled_corpus.LABELS_FILE)
    if source is None:
        assert metadata["label_source"] == rq_labeled_corpus.LABEL_SOURCE
        assert "review-thread" in metadata["label_source"]
        assert "synthetic" not in metadata["label_source"]
    else:
        # after a maintainer's pass, the sidecar names the maintainer's source
        assert metadata["label_source"] == source[0]


def test_metadata_records_the_public_pr_review_thread_label_source():
    metadata = _load_metadata()
    source = rq_labeled_corpus.read_labels_file(rq_labeled_corpus.LABELS_FILE)
    if source is None:
        assert metadata["label_source"] == rq_labeled_corpus.LABEL_SOURCE
        assert metadata["label_source"] == "public-pr-review-thread-outcomes"
    else:
        # after a maintainer's pass, the sidecar names the maintainer's source
        assert metadata["label_source"] == source[0]


def test_metadata_provenance_names_the_public_record_for_every_row():
    rows = _load_rows()
    metadata = _load_metadata()
    provenance = metadata.get("provenance")
    assert isinstance(provenance, dict)
    assert set(provenance) == {row["row_id"] for row in rows}
    for row in rows:
        prov = provenance[row["row_id"]]
        assert prov.get("repo") and prov.get("pr") and prov.get("comment_id")
        if row["judgment"] == "acted_on":
            # the fix commit is the proof an acted-on label stands on
            assert prov.get("fix_commit")
            assert "decline_reason" not in row
        else:
            assert row.get("decline_reason")


def test_rows_carry_the_catalog_text_whole():
    rows = _load_rows()
    selected = rq_labeled_corpus.select_cases()
    assert len(rows) == len(selected)
    for row, case in zip(rows, selected, strict=True):
        # generation copies the catalog text verbatim: nothing is cut
        assert row["diff"] == case.diff
        assert row["review_comment"] == case.review_comment
        assert "<details>" not in row["review_comment"]
        assert "<summary>" not in row["review_comment"]
        # a finding that trails off in an ellipsis is a cut finding: the
        # row must hold the whole finding a reviewer could judge
        assert not row["review_comment"].rstrip().endswith("...")
        # the checker's own bracketed note is not the reviewer's finding and
        # would hand the label to a model that only looks for the word
        assert "Unverified:" not in row["review_comment"]
        if "decline_reason" in row:
            assert not row["decline_reason"].rstrip().endswith("...")


def test_every_case_anchors_its_reviewer_line_inside_its_diff():
    for case in rq_labeled_corpus.select_cases():
        prov = case.provenance or {}
        anchor = prov.get("anchor_line")
        assert anchor, "every case records the line its reviewer anchored"
        assert anchor in case.diff, "the anchored line lies inside the diff shown"


def test_module_and_design_note_drop_provenance_claims_and_random_draw_claim():
    module_text = Path(rq_labeled_corpus.__file__).read_text(encoding="utf-8")
    readme_text = (Path(rq_labeled_corpus.__file__).parent / "README.md").read_text(encoding="utf-8")
    assert "verified" not in module_text
    assert "seeded synthetic draw" not in readme_text
    assert "picks acted on or declined" not in readme_text
    assert "until a maintainer labels every row" in readme_text


def test_committed_files_match_a_fresh_generation():
    rows = _load_rows()
    source = rq_labeled_corpus.read_labels_file(rq_labeled_corpus.LABELS_FILE)
    if source is None:
        fresh = rq_labeled_corpus.build_corpus()
    else:
        # the labels file is the source: a fresh build plus its labels must
        # reproduce the committed slice
        fresh = rq_labeled_corpus.apply_labels(rq_labeled_corpus.build_corpus(), source[1])
    assert rows == fresh


def test_validate_corpus_rejects_duplicate_triple_and_reports_colliding_row_ids():
    rows = copy.deepcopy(_load_rows())
    duplicate = copy.deepcopy(rows[0])
    duplicate["row_id"] = "rq-0099"
    rows.append(duplicate)

    with pytest.raises(ValueError) as exc_info:
        rq_labeled_corpus.validate_corpus(rows)

    message = str(exc_info.value)
    assert "duplicate" in message.lower()
    assert rows[0]["row_id"] in message
    assert "rq-0099" in message


def test_validate_corpus_rejects_contradictory_label_on_identical_triple():
    rows = copy.deepcopy(_load_rows())
    conflicting = copy.deepcopy(rows[0])
    conflicting["row_id"] = "rq-0100"
    if conflicting["judgment"] == "acted_on":
        conflicting["judgment"] = "declined"
        conflicting["decline_reason"] = "conflicting synthetic decline reason"
    else:
        conflicting["judgment"] = "acted_on"
        conflicting.pop("decline_reason", None)
    rows.append(conflicting)

    with pytest.raises(ValueError) as exc_info:
        rq_labeled_corpus.validate_corpus(rows)

    message = str(exc_info.value)
    assert "contradictory" in message.lower()
    assert rows[0]["row_id"] in message
    assert "rq-0100" in message


def test_validate_corpus_rejects_missing_or_blank_decline_reason_on_declined_row():
    rows = copy.deepcopy(_load_rows())
    declined_row = next(row for row in rows if row["judgment"] == "declined")
    declined_row.pop("decline_reason")

    with pytest.raises(ValueError, match="decline_reason"):
        rq_labeled_corpus.validate_corpus(rows)

    declined_row["decline_reason"] = "   "
    with pytest.raises(ValueError, match="decline_reason"):
        rq_labeled_corpus.validate_corpus(rows)


def test_validate_corpus_rejects_decline_reason_on_acted_on_row():
    rows = copy.deepcopy(_load_rows())
    acted_row = next(row for row in rows if row["judgment"] == "acted_on")
    acted_row["decline_reason"] = "should not be present"

    with pytest.raises(ValueError, match="acted_on"):
        rq_labeled_corpus.validate_corpus(rows)


def test_validate_corpus_rejects_non_mapping_row():
    rows = copy.deepcopy(_load_rows())
    rows.append("not a row mapping")

    with pytest.raises(ValueError, match="row"):
        rq_labeled_corpus.validate_corpus(rows)


def test_build_corpus_rejects_out_of_range_slice_size():
    with pytest.raises(ValueError):
        rq_labeled_corpus.build_corpus(n=-1)
    with pytest.raises(ValueError):
        rq_labeled_corpus.build_corpus(n=len(rq_labeled_corpus.CURATED_CASES) + 1)


def _rfc1918_control() -> str:
    """The scanner's own control for a private-range address.

    Source: tools/leakscan.py PATTERNS entry rfc1918-ip, the string that class
    must match. Not copied from the corpus builder.
    """
    return next(control for name, _, control in leakscan.PATTERNS if name == "rfc1918-ip")


def test_validate_corpus_rejects_a_built_in_leak_in_published_text():
    rows = copy.deepcopy(_load_rows())
    row = rows[0]
    row["review_comment"] = f"{row['review_comment']} {_rfc1918_control()}"

    with pytest.raises(ValueError, match="rfc1918-ip"):
        rq_labeled_corpus.validate_corpus(rows)


def test_leak_error_names_the_class_and_not_a_local_term(monkeypatch):
    # Source: tools/leakscan.py load_terms names a class local-term[<term>].
    # The printed error must not repeat that term (AGENTS.md public-repo rule).
    planted = "planted-term"
    rows = _load_rows()

    def _hit(_text: str):
        return [(f"local-term[{planted}]", "row.txt", 1, planted)]

    monkeypatch.setattr(rq_labeled_corpus, "leak_findings", _hit)
    with pytest.raises(ValueError, match="local-term") as exc_info:
        rq_labeled_corpus.validate_corpus(rows)
    assert planted not in str(exc_info.value)


def test_frozen_rows_pass_the_repo_leak_scan():
    # Source: AGENTS.md leak rules. Findings come from tools/leakscan.py.
    # When tools/leakscan.local.txt is absent, nicknames are not in the scan.
    rows = _load_rows()
    for row in rows:
        assert rq_labeled_corpus.leak_findings(rq_labeled_corpus.published_text(row)) == []


# --- Maintainer labeling (the slice's labels are a placeholder pending a
# maintainer labeling every row). These tests pin the mechanical path that
# applies a maintainer's labels to the frozen slice: full coverage, the two
# allowed judgments, a required reason on declined rows, none on acted-on
# rows, the row content untouched, and the sidecar regenerated whole. ---


def _labels_for_all_rows(judgment_for=None):
    """A full-coverage label map over the built slice, one entry per row.

    judgment_for(row) returns the judgment to apply; the default keeps the
    row's own curated judgment. Declined entries carry a placeholder reason
    shaped like a maintainer's one-line decline.
    """
    rows = rq_labeled_corpus.build_corpus()
    labels: dict[str, dict] = {}
    for row in rows:
        judgment = row["judgment"] if judgment_for is None else judgment_for(row)
        entry = {"judgment": judgment}
        if judgment == "declined":
            entry["decline_reason"] = "the maintainer declined this suggestion"
        labels[row["row_id"]] = entry
    return labels


def test_apply_labels_relabeled_every_row_without_touching_content():
    rows = rq_labeled_corpus.build_corpus()
    labels = _labels_for_all_rows(lambda row: "acted_on" if row["judgment"] == "declined" else "declined")
    labeled = rq_labeled_corpus.apply_labels(rows, labels)
    assert len(labeled) == len(rows) == rq_labeled_corpus.SLICE_SIZE
    for original, new in zip(rows, labeled, strict=True):
        assert new["row_id"] == original["row_id"]
        assert new["change_kind"] == original["change_kind"]
        assert new["diff"] == original["diff"]
        assert new["review_comment"] == original["review_comment"]
        assert new["intent"] == original["intent"]
        assert new["judgment"] == labels[new["row_id"]]["judgment"]
    rq_labeled_corpus.validate_corpus(labeled)
    # every row's hash moves, so a relabeled slice cannot pass as the old one
    assert [rq_labeled_corpus.row_hash(row) for row in labeled] != [
        rq_labeled_corpus.row_hash(row) for row in rows
    ]
    assert rq_labeled_corpus.corpus_digest(labeled) != rq_labeled_corpus.corpus_digest(rows)
    # strata count change kinds, which labels do not touch
    assert rq_labeled_corpus.strata(labeled) == rq_labeled_corpus.strata(rows)


def test_apply_labels_accepts_the_current_labels_unchanged():
    rows = rq_labeled_corpus.build_corpus()
    labels = {}
    for row in rows:
        entry = {"judgment": row["judgment"]}
        if row["judgment"] == "declined":
            entry["decline_reason"] = row["decline_reason"]
        labels[row["row_id"]] = entry
    assert rq_labeled_corpus.apply_labels(rows, labels) == rows


def test_apply_labels_refuses_partial_coverage():
    rows = rq_labeled_corpus.build_corpus()
    labels = _labels_for_all_rows()
    del labels[rows[0]["row_id"]]
    with pytest.raises(ValueError, match="incomplete"):
        rq_labeled_corpus.apply_labels(rows, labels)


def test_apply_labels_refuses_unknown_row_ids():
    rows = rq_labeled_corpus.build_corpus()
    labels = _labels_for_all_rows()
    labels["rq-9999"] = {"judgment": "acted_on"}
    with pytest.raises(ValueError, match="rq-9999"):
        rq_labeled_corpus.apply_labels(rows, labels)


def test_apply_labels_refuses_keys_outside_the_label_shape():
    rows = rq_labeled_corpus.build_corpus()
    labels = _labels_for_all_rows()
    labels[rows[0]["row_id"]]["diff"] = "diff --git a/x b/x"
    with pytest.raises(ValueError, match="judgment and decline_reason"):
        rq_labeled_corpus.apply_labels(rows, labels)


def test_apply_labels_refuses_an_invalid_judgment():
    rows = rq_labeled_corpus.build_corpus()
    labels = _labels_for_all_rows()
    labels[rows[0]["row_id"]] = {"judgment": "maybe"}
    with pytest.raises(ValueError, match="judgment"):
        rq_labeled_corpus.apply_labels(rows, labels)


def test_apply_labels_refuses_declined_without_a_reason():
    rows = rq_labeled_corpus.build_corpus()
    labels = _labels_for_all_rows(lambda _row: "declined")
    labels[rows[0]["row_id"]] = {"judgment": "declined"}
    with pytest.raises(ValueError, match="decline_reason"):
        rq_labeled_corpus.apply_labels(rows, labels)
    labels[rows[0]["row_id"]] = {"judgment": "declined", "decline_reason": "   "}
    with pytest.raises(ValueError, match="decline_reason"):
        rq_labeled_corpus.apply_labels(rows, labels)


def test_apply_labels_refuses_acted_on_with_a_reason():
    rows = rq_labeled_corpus.build_corpus()
    labels = _labels_for_all_rows(lambda _row: "acted_on")
    labels[rows[0]["row_id"]] = {"judgment": "acted_on", "decline_reason": "a reason"}
    with pytest.raises(ValueError, match="acted_on"):
        rq_labeled_corpus.apply_labels(rows, labels)


def test_apply_labels_accepts_an_explicit_null_reason_on_acted_on():
    rows = rq_labeled_corpus.build_corpus()
    labels = _labels_for_all_rows(lambda _row: "acted_on")
    labels[rows[0]["row_id"]]["decline_reason"] = None
    labeled = rq_labeled_corpus.apply_labels(rows, labels)
    assert all("decline_reason" not in row for row in labeled)


def test_relabel_write_keeps_corpus_and_sidecar_consistent(monkeypatch, tmp_path):
    import rq_labeled_grade

    data = tmp_path / "labeled_review_comments.json"
    meta = tmp_path / "labeled_review_comments.metadata.json"
    source_file = tmp_path / "labeled_review_comments.labels.json"
    monkeypatch.setattr(rq_labeled_corpus, "DATA_FILE", data)
    monkeypatch.setattr(rq_labeled_corpus, "METADATA_FILE", meta)
    monkeypatch.setattr(rq_labeled_corpus, "LABELS_FILE", source_file, raising=False)
    rows = rq_labeled_corpus.build_corpus()
    labels = _labels_for_all_rows()
    written = rq_labeled_corpus.write_corpus(labels=labels, label_source="maintainer-labeled-2027-01-01")
    stored = json.loads(data.read_text(encoding="utf-8"))
    metadata = json.loads(meta.read_text(encoding="utf-8"))
    assert stored == written
    assert metadata["label_source"] == "maintainer-labeled-2027-01-01"
    assert metadata["total_rows"] == rq_labeled_corpus.SLICE_SIZE
    assert metadata["row_hashes"] == [rq_labeled_corpus.row_hash(row) for row in stored]
    assert metadata["digest"] == rq_labeled_corpus.corpus_digest(stored)
    # the labels themselves are a source beside the frozen files
    assert source_file.exists()
    assert rq_labeled_corpus.read_labels_file(source_file) == ("maintainer-labeled-2027-01-01", labels)
    # the frozen slice's own content is unchanged; only the labels moved
    assert [row["diff"] for row in stored] == [row["diff"] for row in rows]
    rq_labeled_grade.verify_labeled_corpus(stored, metadata)


def test_relabel_write_refuses_a_label_source_that_is_not_a_string(monkeypatch, tmp_path):
    data = tmp_path / "labeled_review_comments.json"
    monkeypatch.setattr(rq_labeled_corpus, "DATA_FILE", data)
    monkeypatch.setattr(rq_labeled_corpus, "METADATA_FILE", tmp_path / "meta.json")
    monkeypatch.setattr(rq_labeled_corpus, "LABELS_FILE", tmp_path / "labels.json", raising=False)
    labels = _labels_for_all_rows()
    with pytest.raises(ValueError, match="label_source"):
        rq_labeled_corpus.write_corpus(labels=labels, label_source="")
    assert not data.exists()


def test_the_cli_applies_labels_in_a_copied_tree(tmp_path):
    import shutil
    import subprocess
    import sys

    # Mirror the repo layout so the copied module finds tools/ the same way
    # the real module does, and the working tree's frozen files stay untouched.
    suite_dir = tmp_path / "suites" / "review_quality"
    suite_dir.mkdir(parents=True)
    source_dir = Path(rq_labeled_corpus.__file__).parent
    # The whole tools package: leakscan imports fs_containment and friends.
    shutil.copytree(source_dir.parent.parent / "tools", tmp_path / "tools")
    for name in (
        "rq_labeled_corpus.py",
        "rq_labeled_grade.py",
        "labeled_review_comments.json",
        "labeled_review_comments.metadata.json",
        "labeled_review_comments_catalog.json",
    ):
        shutil.copy(source_dir / name, suite_dir / name)

    before_rows = _load_rows()
    before_metadata = _load_metadata()
    labels = _labels_for_all_rows()
    labels_file = tmp_path / "labels.json"
    labels_file.write_text(
        json.dumps({"label_source": "maintainer-labeled-2027-01-01", "labels": labels}),
        encoding="utf-8",
    )
    script = suite_dir / "rq_labeled_corpus.py"
    result = subprocess.run(
        [sys.executable, str(script), "--apply-labels", str(labels_file)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    relabeled = json.loads((suite_dir / "labeled_review_comments.json").read_text(encoding="utf-8"))
    metadata = json.loads((suite_dir / "labeled_review_comments.metadata.json").read_text(encoding="utf-8"))
    assert metadata["label_source"] == "maintainer-labeled-2027-01-01"
    assert metadata["digest"] == rq_labeled_corpus.corpus_digest(relabeled)
    assert sum(1 for row in relabeled if row["judgment"] == "declined") == sum(
        1 for row in _load_rows() if row["judgment"] == "declined"
    )
    # the working tree's frozen files are untouched, whatever state they hold
    assert _load_rows() == before_rows
    assert _load_metadata() == before_metadata


def test_the_cli_refuses_partial_labels_and_writes_nothing(tmp_path):
    import shutil
    import subprocess
    import sys

    suite_dir = tmp_path / "suites" / "review_quality"
    suite_dir.mkdir(parents=True)
    source_dir = Path(rq_labeled_corpus.__file__).parent
    # The whole tools package: leakscan imports fs_containment and friends.
    shutil.copytree(source_dir.parent.parent / "tools", tmp_path / "tools")
    for name in (
        "rq_labeled_corpus.py",
        "rq_labeled_grade.py",
        "labeled_review_comments.json",
        "labeled_review_comments.metadata.json",
        "labeled_review_comments_catalog.json",
    ):
        shutil.copy(source_dir / name, suite_dir / name)

    labels = _labels_for_all_rows()
    del labels[next(iter(labels))]
    labels_file = tmp_path / "labels.json"
    labels_file.write_text(
        json.dumps({"label_source": "maintainer-labeled-2027-01-01", "labels": labels}),
        encoding="utf-8",
    )
    before_data = (suite_dir / "labeled_review_comments.json").read_bytes()
    before_meta = (suite_dir / "labeled_review_comments.metadata.json").read_bytes()
    result = subprocess.run(
        [sys.executable, str(suite_dir / "rq_labeled_corpus.py"), "--apply-labels", str(labels_file)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
    )
    assert result.returncode != 0
    assert "incomplete" in result.stderr
    assert (suite_dir / "labeled_review_comments.json").read_bytes() == before_data
    assert (suite_dir / "labeled_review_comments.metadata.json").read_bytes() == before_meta


def test_the_cli_refuses_dry_run_or_label_source_without_apply_labels(monkeypatch, tmp_path):
    # found in review: --dry-run alone regenerated the slice and wiped the
    # maintainer's labels; both flags are errors without --apply-labels.
    data = tmp_path / "labeled_review_comments.json"
    meta = tmp_path / "labeled_review_comments.metadata.json"
    monkeypatch.setattr(rq_labeled_corpus, "DATA_FILE", data)
    monkeypatch.setattr(rq_labeled_corpus, "METADATA_FILE", meta)
    with pytest.raises(SystemExit):
        rq_labeled_corpus._cli(["--dry-run"])
    with pytest.raises(SystemExit):
        rq_labeled_corpus._cli(["--label-source", "maintainer-labeled-2027-01-01"])
    assert not data.exists()
    assert not meta.exists()


def test_apply_then_plain_call_keeps_the_labels(monkeypatch, tmp_path):
    # found in review: apply, call again, the labels still stand. The
    # labels file written beside the frozen files is the source the plain
    # call follows.
    data = tmp_path / "labeled_review_comments.json"
    meta = tmp_path / "labeled_review_comments.metadata.json"
    source_file = tmp_path / "labeled_review_comments.labels.json"
    monkeypatch.setattr(rq_labeled_corpus, "DATA_FILE", data)
    monkeypatch.setattr(rq_labeled_corpus, "METADATA_FILE", meta)
    monkeypatch.setattr(rq_labeled_corpus, "LABELS_FILE", source_file, raising=False)
    labels = _labels_for_all_rows()
    first = rq_labeled_corpus.write_corpus(labels=labels, label_source="maintainer-labeled-2027-01-01")
    assert source_file.exists()
    again = rq_labeled_corpus.write_corpus()
    assert again == first
    assert json.loads(data.read_text(encoding="utf-8")) == first
    metadata = json.loads(meta.read_text(encoding="utf-8"))
    assert metadata["label_source"] == "maintainer-labeled-2027-01-01"
    assert metadata["digest"] == rq_labeled_corpus.corpus_digest(first)
    assert rq_labeled_corpus.read_labels_file(source_file) == ("maintainer-labeled-2027-01-01", labels)


def test_the_plain_call_refuses_to_wipe_a_relabel_without_its_source(monkeypatch, tmp_path):
    data = tmp_path / "labeled_review_comments.json"
    meta = tmp_path / "labeled_review_comments.metadata.json"
    source_file = tmp_path / "labeled_review_comments.labels.json"
    monkeypatch.setattr(rq_labeled_corpus, "DATA_FILE", data)
    monkeypatch.setattr(rq_labeled_corpus, "METADATA_FILE", meta)
    monkeypatch.setattr(rq_labeled_corpus, "LABELS_FILE", source_file, raising=False)
    rq_labeled_corpus.write_corpus(
        labels=_labels_for_all_rows(), label_source="maintainer-labeled-2027-01-01"
    )
    source_file.unlink()  # the source is gone; only the relabeled frozen files remain
    before_data = data.read_bytes()
    before_meta = meta.read_bytes()
    with pytest.raises(ValueError, match="nothing written"):
        rq_labeled_corpus.write_corpus()
    assert data.read_bytes() == before_data
    assert meta.read_bytes() == before_meta
    assert not source_file.exists()


def test_the_plain_call_writes_the_placeholder_when_no_labels_exist(monkeypatch, tmp_path):
    data = tmp_path / "labeled_review_comments.json"
    meta = tmp_path / "labeled_review_comments.metadata.json"
    source_file = tmp_path / "labeled_review_comments.labels.json"
    monkeypatch.setattr(rq_labeled_corpus, "DATA_FILE", data)
    monkeypatch.setattr(rq_labeled_corpus, "METADATA_FILE", meta)
    monkeypatch.setattr(rq_labeled_corpus, "LABELS_FILE", source_file, raising=False)
    rows = rq_labeled_corpus.write_corpus()
    assert rows == rq_labeled_corpus.build_corpus()
    metadata = json.loads(meta.read_text(encoding="utf-8"))
    assert metadata["label_source"] == rq_labeled_corpus.LABEL_SOURCE
    assert rq_labeled_corpus.corpus_digest(rows) == EXPECTED_DIGEST
    assert not source_file.exists()


def test_write_corpus_refuses_a_label_source_that_fails_the_leak_scan(monkeypatch, tmp_path):
    # found in review: label_source is free text landing in a public file, so it
    # goes past the same scanner as the row text, and the matched text stays
    # out of the error.
    data = tmp_path / "labeled_review_comments.json"
    monkeypatch.setattr(rq_labeled_corpus, "DATA_FILE", data)
    monkeypatch.setattr(rq_labeled_corpus, "METADATA_FILE", tmp_path / "meta.json")
    monkeypatch.setattr(rq_labeled_corpus, "LABELS_FILE", tmp_path / "labels.json", raising=False)
    control = _rfc1918_control()
    with pytest.raises(ValueError, match="leak scan") as exc_info:
        rq_labeled_corpus.write_corpus(
            labels=_labels_for_all_rows(), label_source=f"labeled by the maintainer at {control}"
        )
    assert control not in str(exc_info.value)
    assert not data.exists()


def test_the_cli_plain_call_follows_the_labels_source(tmp_path):
    import shutil
    import subprocess
    import sys

    # found in review: apply, call the program again with no flags, and the labels
    # still stand, end to end; --dry-run alone is refused and writes nothing.
    suite_dir = tmp_path / "suites" / "review_quality"
    suite_dir.mkdir(parents=True)
    source_dir = Path(rq_labeled_corpus.__file__).parent
    # The whole tools package: leakscan imports fs_containment and friends.
    shutil.copytree(source_dir.parent.parent / "tools", tmp_path / "tools")
    for name in (
        "rq_labeled_corpus.py",
        "rq_labeled_grade.py",
        "labeled_review_comments.json",
        "labeled_review_comments.metadata.json",
        "labeled_review_comments_catalog.json",
    ):
        shutil.copy(source_dir / name, suite_dir / name)

    labels = _labels_for_all_rows()
    labels_file = tmp_path / "labels.json"
    labels_file.write_text(
        json.dumps({"label_source": "maintainer-labeled-2027-01-01", "labels": labels}),
        encoding="utf-8",
    )
    script = suite_dir / "rq_labeled_corpus.py"
    data_file = suite_dir / "labeled_review_comments.json"
    meta_file = suite_dir / "labeled_review_comments.metadata.json"
    source_file = suite_dir / "labeled_review_comments.labels.json"

    applied = subprocess.run(
        [sys.executable, str(script), "--apply-labels", str(labels_file)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
    )
    assert applied.returncode == 0, applied.stderr
    assert source_file.exists()
    labeled_data = data_file.read_bytes()
    labeled_meta = meta_file.read_bytes()

    plain = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
    )
    assert plain.returncode == 0, plain.stderr
    assert data_file.read_bytes() == labeled_data
    assert meta_file.read_bytes() == labeled_meta

    refused = subprocess.run(
        [sys.executable, str(script), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
    )
    assert refused.returncode != 0
    assert data_file.read_bytes() == labeled_data
    assert meta_file.read_bytes() == labeled_meta


def test_the_cli_surfaces_a_refusal_cleanly(tmp_path):
    import shutil
    import subprocess
    import sys

    # found in review: a refusal inside write_corpus (the leak scan, the
    # wipe guard) must exit with its own message, not a traceback that
    # buries it, and the clean message must still keep the matched text out.
    suite_dir = tmp_path / "suites" / "review_quality"
    suite_dir.mkdir(parents=True)
    source_dir = Path(rq_labeled_corpus.__file__).parent
    # The whole tools package: leakscan imports fs_containment and friends.
    shutil.copytree(source_dir.parent.parent / "tools", tmp_path / "tools")
    for name in (
        "rq_labeled_corpus.py",
        "rq_labeled_grade.py",
        "labeled_review_comments.json",
        "labeled_review_comments.metadata.json",
        "labeled_review_comments_catalog.json",
    ):
        shutil.copy(source_dir / name, suite_dir / name)

    control = _rfc1918_control()
    labels = _labels_for_all_rows()
    labels_file = tmp_path / "labels.json"
    labels_file.write_text(
        json.dumps({"label_source": f"labeled at {control}", "labels": labels}),
        encoding="utf-8",
    )
    data_file = suite_dir / "labeled_review_comments.json"
    meta_file = suite_dir / "labeled_review_comments.metadata.json"
    data_before = data_file.read_bytes()
    meta_before = meta_file.read_bytes()
    result = subprocess.run(
        [sys.executable, str(suite_dir / "rq_labeled_corpus.py"), "--apply-labels", str(labels_file)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
    )
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "leak scan" in result.stderr
    assert control not in result.stderr
    assert data_file.read_bytes() == data_before
    assert meta_file.read_bytes() == meta_before


def test_the_plain_call_surfaces_a_refusal_cleanly(monkeypatch, tmp_path):
    # found in recheck: the plain call's refusal (the wipe guard, the leak
    # scan, a malformed source) must also exit with its own message, not a
    # traceback, and the relabeled slice stays untouched.
    data = tmp_path / "labeled_review_comments.json"
    meta = tmp_path / "labeled_review_comments.metadata.json"
    source_file = tmp_path / "labeled_review_comments.labels.json"
    monkeypatch.setattr(rq_labeled_corpus, "DATA_FILE", data)
    monkeypatch.setattr(rq_labeled_corpus, "METADATA_FILE", meta)
    monkeypatch.setattr(rq_labeled_corpus, "LABELS_FILE", source_file, raising=False)
    rq_labeled_corpus.write_corpus(
        labels=_labels_for_all_rows(), label_source="maintainer-labeled-2027-01-01"
    )
    source_file.unlink()
    with pytest.raises(SystemExit, match="nothing written"):
        rq_labeled_corpus._cli([])
    metadata = json.loads(meta.read_text(encoding="utf-8"))
    assert metadata["label_source"] == "maintainer-labeled-2027-01-01"


def test_the_cli_names_a_missing_labels_file(monkeypatch, tmp_path):
    # found in gate review: a labels path that is not there exits cleanly
    # with the file named, not a traceback.
    monkeypatch.setattr(rq_labeled_corpus, "DATA_FILE", tmp_path / "d.json")
    monkeypatch.setattr(rq_labeled_corpus, "METADATA_FILE", tmp_path / "m.json")
    with pytest.raises(SystemExit, match="missing.json"):
        rq_labeled_corpus._cli(["--apply-labels", str(tmp_path / "missing.json")])


def test_the_plain_call_checks_what_it_wrote(monkeypatch, tmp_path):
    # found in recheck: the plain call's write carries the same read-back
    # the labels path has; a write that does not land is refused loudly.
    data = tmp_path / "labeled_review_comments.json"
    meta = tmp_path / "labeled_review_comments.metadata.json"
    monkeypatch.setattr(rq_labeled_corpus, "DATA_FILE", data)
    monkeypatch.setattr(rq_labeled_corpus, "METADATA_FILE", meta)

    def lying_write():
        data.write_text("[]", encoding="utf-8")
        meta.write_text("{}", encoding="utf-8")
        return rq_labeled_corpus.build_corpus()

    monkeypatch.setattr(rq_labeled_corpus, "write_corpus", lying_write)
    with pytest.raises(SystemExit, match="inspect by hand"):
        rq_labeled_corpus._cli([])


def test_the_loader_enforces_the_provenance_it_documents(monkeypatch, tmp_path):
    """A case missing the record its judgment claims fails the catalog load."""

    def catalog_with(case):
        path = tmp_path / "catalog.json"
        path.write_text(json.dumps({"cases": [case]}), encoding="utf-8")
        monkeypatch.setattr(rq_labeled_corpus, "CATALOG_FILE", path)
        return rq_labeled_corpus._load_catalog()

    base = {
        "change_kind": "bug_fix",
        "diff": "diff --git a/x b/x\n",
        "review_comment": "this line is wrong",
        "intent": "fix the wrong line",
        "judgment": "acted_on",
        "provenance": {
            "repo": "quadseven/assay",
            "pr": 1,
            "comment_id": 2,
            "path": "x",
            "original_commit_id": "o",
            "anchor_line": "x",
            "fix_commit": "f",
        },
    }
    assert catalog_with(base)[0].judgment == "acted_on"
    no_fix = {**base, "provenance": {k: v for k, v in base["provenance"].items() if k != "fix_commit"}}
    with pytest.raises(ValueError, match="fix commit"):
        catalog_with(no_fix)
    no_comment = {**base, "provenance": {k: v for k, v in base["provenance"].items() if k != "comment_id"}}
    with pytest.raises(ValueError, match="comment id"):
        catalog_with(no_comment)
    declined = {**base, "judgment": "declined", "decline_reason": None}
    with pytest.raises(ValueError, match="decline reason"):
        catalog_with(declined)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
