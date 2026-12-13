"""Pins the labeled review-comment corpus for the review_quality suite.

The slice is frozen: regenerating it from the seed must reproduce the committed
rows bit for bit. Declined rows carry a decline reason; acted-on rows do not.
The metadata sidecar reports the seed, the strata of change kinds, a hash for
every row, a corpus digest, and where the labels come from.

The labels are a seeded synthetic draw pending maintainer labeling, so these
tests pin the slice's shape and bytes, not whether any label is right.
"""

import json

import rq_labeled_corpus

# Pinned by hand from the committed sidecar. Any change to the templates, the
# sampling or the serialization changes this value and fails the test below,
# so a drift in build_corpus is caught rather than regenerated into agreement.
EXPECTED_DIGEST = "f97349dad8c1aa72e5a5c30baf251263291d1a026ab316f3abdcac25628687b8"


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
    assert len(rows) == rq_labeled_corpus.SLICE_SIZE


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
        assert "decline_reason" in row and row["decline_reason"]
    for row in acted:
        assert "decline_reason" not in row


def test_strata_reported_in_metadata_matches_the_rows():
    rows = _load_rows()
    metadata = _load_metadata()
    by_kind = {kind: 0 for kind in rq_labeled_corpus.KINDS}
    for row in rows:
        by_kind[row["change_kind"]] += 1
    reported = {entry["label"]: entry["n"] for entry in metadata["strata"]}
    assert reported == by_kind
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
    assert metadata["digest"] == EXPECTED_DIGEST
    assert rq_labeled_corpus.corpus_digest(rq_labeled_corpus.build_corpus()) == EXPECTED_DIGEST


def test_metadata_says_the_labels_are_synthetic():
    metadata = _load_metadata()
    assert metadata["label_source"] == rq_labeled_corpus.LABEL_SOURCE
    assert "synthetic" in metadata["label_source"]


def test_committed_files_match_a_fresh_generation():
    rows = _load_rows()
    fresh = rq_labeled_corpus.build_corpus()
    assert rows == fresh


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
