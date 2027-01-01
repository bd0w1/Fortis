"""Offline synthetic tests for Phase 5e.1 citation extraction.

All data is synthetic; no network, no JSON loading, no real data.
Tests cover:
* individual references like [SOC-001-E01]
* adjacent references [SOC-001-E01][SOC-001-E02]
* comma-separated groups [EV-001, EV-002]
* mixed valid and unknown IDs
* repeated IDs across different sentences
* malformed brackets (empty, whitespace-only)
* case mismatches
* prefix collisions (ambiguous)
* unicode offsets
* deterministic output
* input immutability
* offset correctness (slicing reproduces raw text)
* None and blank responses
* empty evidence_ids
* invalid input types
* duplicate and blank supplied IDs
* ordinary bracketed prose not credited
* markdown links not credited
* bare mentions not credited
* no hardcoded prefix assumption
"""

from __future__ import annotations

import copy
import pytest

from evaluation.citation_extraction import (
    CitationExtractionError,
    CitationExtractionResult,
    CitationOccurrence,
    extract_citations,
)


# ---------------------------------------------------------------------------
# Individual references
# ---------------------------------------------------------------------------


def test_single_reference_recognised() -> None:
    """A single bracketed ID that matches a supplied ID is recognised."""
    result = extract_citations(
        "The login was anomalous [SOC-001-E01].",
        ["SOC-001-E01"],
    )
    assert len(result.occurrences) == 1
    occ = result.occurrences[0]
    assert occ.status == "recognised"
    assert occ.parsed_id == "SOC-001-E01"
    assert occ.raw == "[SOC-001-E01]"
    assert result.recognised_ids == ("SOC-001-E01",)


def test_single_reference_unknown() -> None:
    """A bracketed ID that does not match any supplied ID is unknown."""
    result = extract_citations(
        "See [OTHER-999] for details.",
        ["SOC-001-E01"],
    )
    assert len(result.occurrences) == 1
    occ = result.occurrences[0]
    assert occ.status == "unknown"
    assert occ.parsed_id is None
    assert result.recognised_ids == ()


def test_reference_with_whitespace_inside_brackets() -> None:
    """Whitespace inside brackets around a valid ID is trimmed."""
    result = extract_citations(
        "Evidence [ SOC-001-E01 ] supports this.",
        ["SOC-001-E01"],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "SOC-001-E01"


# ---------------------------------------------------------------------------
# Adjacent references
# ---------------------------------------------------------------------------


def test_adjacent_references() -> None:
    """Two adjacent bracketed groups are each detected independently."""
    result = extract_citations(
        "Both [EV-001][EV-002] are relevant.",
        ["EV-001", "EV-002"],
    )
    assert len(result.occurrences) == 2
    assert result.occurrences[0].parsed_id == "EV-001"
    assert result.occurrences[1].parsed_id == "EV-002"
    assert result.recognised_ids == ("EV-001", "EV-002")


def test_adjacent_references_mixed_status() -> None:
    """Adjacent references with one recognised and one unknown."""
    result = extract_citations(
        "See [EV-001][UNKNOWN-999].",
        ["EV-001"],
    )
    assert len(result.occurrences) == 2
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[1].status == "unknown"
    assert result.recognised_ids == ("EV-001",)


# ---------------------------------------------------------------------------
# Comma-separated groups
# ---------------------------------------------------------------------------


def test_comma_separated_group() -> None:
    """A comma-separated group [EV-001, EV-002] yields two occurrences."""
    result = extract_citations(
        "Both [EV-001, EV-002] apply.",
        ["EV-001", "EV-002"],
    )
    assert len(result.occurrences) == 2
    assert result.occurrences[0].parsed_id == "EV-001"
    assert result.occurrences[1].parsed_id == "EV-002"
    # Both occurrences share the same raw reference (the full bracketed group).
    assert result.occurrences[0].raw == "[EV-001, EV-002]"
    assert result.occurrences[1].raw == "[EV-001, EV-002]"
    assert result.recognised_ids == ("EV-001", "EV-002")


def test_comma_separated_group_mixed_status() -> None:
    """A comma-separated group with one recognised and one unknown ID."""
    result = extract_citations(
        "See [EV-001, UNKNOWN-999].",
        ["EV-001"],
    )
    assert len(result.occurrences) == 2
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[1].status == "unknown"
    assert result.recognised_ids == ("EV-001",)


def test_comma_separated_group_no_space_after_comma() -> None:
    """Comma-separated group without space after comma."""
    result = extract_citations(
        "See [EV-001,EV-002].",
        ["EV-001", "EV-002"],
    )
    assert len(result.occurrences) == 2
    assert result.occurrences[0].parsed_id == "EV-001"
    assert result.occurrences[1].parsed_id == "EV-002"


# ---------------------------------------------------------------------------
# Mixed valid and unknown IDs
# ---------------------------------------------------------------------------


def test_mixed_valid_and_unknown() -> None:
    """A response with both recognised and unknown IDs."""
    response = (
        "The anomaly was observed [SOC-001-E01]. "
        "Another reference [OTHER-CASE-E05] was also noted. "
        "And [EV-001, EV-002] both apply."
    )
    result = extract_citations(response, ["SOC-001-E01", "EV-001", "EV-002"])
    statuses = [occ.status for occ in result.occurrences]
    assert "recognised" in statuses
    assert "unknown" in statuses
    assert result.recognised_ids == ("SOC-001-E01", "EV-001", "EV-002")


# ---------------------------------------------------------------------------
# Repeated IDs
# ---------------------------------------------------------------------------


def test_repeated_id_across_sentences() -> None:
    """The same ID appearing in multiple sentences is preserved each time."""
    response = (
        "First observation [EV-001]. "
        "Second observation [EV-001]. "
        "Third observation [EV-001]."
    )
    result = extract_citations(response, ["EV-001"])
    assert len(result.occurrences) == 3
    for occ in result.occurrences:
        assert occ.status == "recognised"
        assert occ.parsed_id == "EV-001"
    # recognised_ids has only one entry (unique, first appearance).
    assert result.recognised_ids == ("EV-001",)


def test_repeated_id_in_comma_groups() -> None:
    """The same ID appearing in multiple comma-separated groups."""
    response = "See [EV-001, EV-002] and also [EV-001, EV-003]."
    result = extract_citations(response, ["EV-001", "EV-002", "EV-003"])
    ev001_count = sum(1 for occ in result.occurrences if occ.parsed_id == "EV-001")
    assert ev001_count == 2
    assert result.recognised_ids == ("EV-001", "EV-002", "EV-003")


# ---------------------------------------------------------------------------
# Malformed brackets
# ---------------------------------------------------------------------------


def test_empty_brackets_malformed() -> None:
    """Empty brackets [] are flagged as malformed."""
    result = extract_citations("See [] for details.", ["EV-001"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[0].parsed_id is None
    assert result.recognised_ids == ()


def test_whitespace_only_brackets_malformed() -> None:
    """Brackets containing only whitespace are malformed."""
    result = extract_citations("See [   ] for details.", ["EV-001"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "malformed"


def test_brackets_with_invalid_content_not_candidate() -> None:
    """Brackets with content outside the token alphabet are not candidates."""
    # "note: see below" contains a colon and space — not a candidate.
    result = extract_citations("See [note: see below] for details.", ["EV-001"])
    assert len(result.occurrences) == 0
    assert result.recognised_ids == ()


def test_brackets_with_sic_not_candidate() -> None:
    """[sic] is ordinary bracketed prose, not a citation candidate."""
    result = extract_citations("The log said [sic] login.", ["EV-001"])
    # "sic" is a valid token alphabet-wise, so it IS a candidate,
    # but it will be classified as unknown (not in supplied IDs).
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "unknown"


# ---------------------------------------------------------------------------
# Case sensitivity
# ---------------------------------------------------------------------------


def test_case_mismatch_is_unknown() -> None:
    """A case-mismatched ID is unknown, not recognised."""
    result = extract_citations(
        "See [soc-001-e01] for details.",
        ["SOC-001-E01"],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "unknown"
    assert result.occurrences[0].parsed_id is None
    assert result.recognised_ids == ()


def test_case_mixed_is_unknown() -> None:
    """A mixed-case ID that differs from the supplied ID is unknown."""
    result = extract_citations(
        "See [Soc-001-E01] for details.",
        ["SOC-001-E01"],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "unknown"


# ---------------------------------------------------------------------------
# Prefix collisions (ambiguous)
# ---------------------------------------------------------------------------


def test_prefix_collision_token_is_prefix_of_supplied() -> None:
    """A token that is a strict prefix of a supplied ID is ambiguous."""
    result = extract_citations(
        "See [EV-00] for details.",
        ["EV-001"],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "ambiguous"
    assert result.occurrences[0].parsed_id is None
    assert result.recognised_ids == ()


def test_prefix_collision_supplied_is_prefix_of_token() -> None:
    """A supplied ID that is a strict prefix of the token is ambiguous."""
    result = extract_citations(
        "See [EV-0012] for details.",
        ["EV-001"],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "ambiguous"
    assert result.occurrences[0].parsed_id is None
    assert result.recognised_ids == ()


def test_exact_match_not_ambiguous() -> None:
    """An exact match is recognised, not ambiguous."""
    result = extract_citations(
        "See [EV-001] for details.",
        ["EV-001"],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"


# ---------------------------------------------------------------------------
# Unicode offsets
# ---------------------------------------------------------------------------


def test_unicode_offsets() -> None:
    """Offsets are character offsets, not byte offsets, with unicode text."""
    # "café" is 4 characters but 5 bytes in UTF-8.
    response = "café [EV-001] and naïve [EV-002]"
    result = extract_citations(response, ["EV-001", "EV-002"])
    assert len(result.occurrences) == 2

    occ1 = result.occurrences[0]
    occ2 = result.occurrences[1]

    # Verify offsets reproduce the raw text.
    assert response[occ1.start:occ1.end] == occ1.raw
    assert response[occ2.start:occ2.end] == occ2.raw

    # Verify the offsets are character-based (not byte-based).
    # "café " is 5 characters (c, a, f, é, space).
    assert occ1.start == 5
    assert occ1.end == 5 + len("[EV-001]")


def test_unicode_in_ids() -> None:
    """IDs with unicode characters are recognised when exactly supplied."""
    result = extract_citations(
        "See [EV-001-é] for details.",
        ["EV-001-é"],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "EV-001-é"
    assert result.recognised_ids == ("EV-001-é",)


# ---------------------------------------------------------------------------
# Deterministic output
# ---------------------------------------------------------------------------


def test_deterministic_output() -> None:
    """Multiple calls with the same input produce identical results."""
    response = "See [EV-001, EV-002] and [EV-001] again."
    ids = ["EV-001", "EV-002"]

    r1 = extract_citations(response, ids)
    r2 = extract_citations(response, ids)

    assert r1 == r2
    assert r1.occurrences == r2.occurrences
    assert r1.recognised_ids == r2.recognised_ids


def test_deterministic_with_different_id_order() -> None:
    """Different order of supplied IDs does not change the result."""
    response = "See [EV-001, EV-002]."
    r1 = extract_citations(response, ["EV-001", "EV-002"])
    r2 = extract_citations(response, ["EV-002", "EV-001"])
    assert r1.occurrences == r2.occurrences
    # recognised_ids is in first-appearance order in the response,
    # not in the order of supplied IDs.
    assert r1.recognised_ids == ("EV-001", "EV-002")
    assert r2.recognised_ids == ("EV-001", "EV-002")


# ---------------------------------------------------------------------------
# Input immutability
# ---------------------------------------------------------------------------


def test_response_not_mutated() -> None:
    """The response string is not mutated."""
    response = "See [EV-001] for details."
    original = response
    extract_citations(response, ["EV-001"])
    assert response == original


def test_evidence_ids_not_mutated() -> None:
    """The evidence_ids list is not mutated."""
    ids = ["EV-001", "EV-002"]
    original = list(ids)
    extract_citations("See [EV-001].", ids)
    assert ids == original


def test_evidence_ids_tuple_not_mutated() -> None:
    """A tuple of evidence_ids is not mutated."""
    ids = ("EV-001", "EV-002")
    original = ids
    extract_citations("See [EV-001].", ids)
    assert ids == original


# ---------------------------------------------------------------------------
# Offset correctness
# ---------------------------------------------------------------------------


def test_offsets_reproduce_raw_text() -> None:
    """Slicing the response with recorded offsets reproduces the raw text."""
    response = (
        "The anomaly was observed [SOC-001-E01]. "
        "Another [EV-001, EV-002] was noted. "
        "And [EV-001] again."
    )
    result = extract_citations(response, ["SOC-001-E01", "EV-001", "EV-002"])
    for occ in result.occurrences:
        assert response[occ.start:occ.end] == occ.raw, (
            f"offsets {occ.start}:{occ.end} do not reproduce raw {occ.raw!r}"
        )


def test_offsets_in_response_order() -> None:
    """Occurrences are in response order (non-decreasing start offsets)."""
    response = "See [EV-002] then [EV-001] then [EV-003]."
    result = extract_citations(response, ["EV-001", "EV-002", "EV-003"])
    starts = [occ.start for occ in result.occurrences]
    assert starts == sorted(starts)


# ---------------------------------------------------------------------------
# None and blank responses
# ---------------------------------------------------------------------------


def test_none_response() -> None:
    """None response yields an empty result."""
    result = extract_citations(None, ["EV-001"])
    assert result.occurrences == ()
    assert result.recognised_ids == ()


def test_blank_response() -> None:
    """Blank response yields an empty result."""
    result = extract_citations("   ", ["EV-001"])
    assert result.occurrences == ()
    assert result.recognised_ids == ()


def test_empty_string_response() -> None:
    """Empty string response yields an empty result."""
    result = extract_citations("", ["EV-001"])
    assert result.occurrences == ()
    assert result.recognised_ids == ()


# ---------------------------------------------------------------------------
# Empty evidence_ids
# ---------------------------------------------------------------------------


def test_empty_evidence_ids() -> None:
    """Empty evidence_ids: all well-formed tokens are unknown."""
    result = extract_citations("See [EV-001] for details.", [])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "unknown"
    assert result.recognised_ids == ()


# ---------------------------------------------------------------------------
# Invalid input types
# ---------------------------------------------------------------------------


def test_response_invalid_type_int() -> None:
    """Non-string, non-None response raises CitationExtractionError."""
    with pytest.raises(CitationExtractionError, match="response must be str or None"):
        extract_citations(42, ["EV-001"])


def test_response_invalid_type_list() -> None:
    """A list response raises CitationExtractionError."""
    with pytest.raises(CitationExtractionError, match="response must be str or None"):
        extract_citations(["EV-001"], ["EV-001"])


def test_evidence_ids_none() -> None:
    """None evidence_ids raises CitationExtractionError."""
    with pytest.raises(CitationExtractionError, match="evidence_ids must be a sequence"):
        extract_citations("See [EV-001].", None)


def test_evidence_ids_string() -> None:
    """A plain string (not a sequence) raises CitationExtractionError."""
    with pytest.raises(CitationExtractionError, match="evidence_ids must be a sequence"):
        extract_citations("See [EV-001].", "EV-001")


def test_evidence_ids_int() -> None:
    """An int evidence_ids raises CitationExtractionError."""
    with pytest.raises(CitationExtractionError, match="evidence_ids must be a sequence"):
        extract_citations("See [EV-001].", 42)


def test_evidence_ids_contains_non_string() -> None:
    """A non-string element in evidence_ids raises CitationExtractionError."""
    with pytest.raises(CitationExtractionError, match="must be a string"):
        extract_citations("See [EV-001].", ["EV-001", 42])


def test_evidence_ids_contains_blank() -> None:
    """A blank string in evidence_ids raises CitationExtractionError."""
    with pytest.raises(CitationExtractionError, match="non-blank string"):
        extract_citations("See [EV-001].", ["EV-001", "   "])


def test_evidence_ids_duplicate() -> None:
    """Duplicate IDs in evidence_ids raise CitationExtractionError."""
    with pytest.raises(CitationExtractionError, match="duplicate"):
        extract_citations("See [EV-001].", ["EV-001", "EV-001"])


def test_evidence_ids_duplicate_after_trim() -> None:
    """IDs that are duplicates after trimming raise CitationExtractionError."""
    with pytest.raises(CitationExtractionError, match="duplicate"):
        extract_citations("See [EV-001].", ["EV-001", " EV-001 "])


# ---------------------------------------------------------------------------
# Ordinary bracketed prose not credited
# ---------------------------------------------------------------------------


def test_markdown_link_not_candidate() -> None:
    """A markdown link [text](url) is not a citation candidate."""
    response = "See [click here](https://example.com) for details."
    result = extract_citations(response, ["EV-001"])
    # "click here" contains a space — not a valid token, so not a candidate.
    assert len(result.occurrences) == 0
    assert result.recognised_ids == ()


def test_bare_mention_not_credited() -> None:
    """A bare ID mention without brackets is not a citation candidate."""
    response = "See SOC-001-E01 for details."
    result = extract_citations(response, ["SOC-001-E01"])
    assert len(result.occurrences) == 0
    assert result.recognised_ids == ()


def test_bare_mention_in_sentence() -> None:
    """A bare ID in the middle of a sentence is not credited."""
    response = "The evidence SOC-001-E01 shows the anomaly."
    result = extract_citations(response, ["SOC-001-E01"])
    assert len(result.occurrences) == 0
    assert result.recognised_ids == ()


# ---------------------------------------------------------------------------
# No hardcoded prefix
# ---------------------------------------------------------------------------


def test_no_hardcoded_prefix_soc() -> None:
    """IDs without the SOC prefix are matched correctly."""
    result = extract_citations(
        "See [NET-001-E01] for details.",
        ["NET-001-E01"],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "NET-001-E01"


def test_no_hardcoded_prefix_ev() -> None:
    """IDs without the EV prefix are matched correctly."""
    result = extract_citations(
        "See [CLOUD-001-E01] for details.",
        ["CLOUD-001-E01"],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "CLOUD-001-E01"


def test_single_char_id() -> None:
    """A single-character ID is matched correctly."""
    result = extract_citations(
        "See [A] for details.",
        ["A"],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "A"


def test_id_with_underscore() -> None:
    """An ID with underscores is matched correctly."""
    result = extract_citations(
        "See [MY_ID_001] for details.",
        ["MY_ID_001"],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "MY_ID_001"


def test_id_with_dots() -> None:
    """An ID with dots is matched correctly."""
    result = extract_citations(
        "See [EV.001.E01] for details.",
        ["EV.001.E01"],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "EV.001.E01"


# ---------------------------------------------------------------------------
# No guessed ranges
# ---------------------------------------------------------------------------


def test_en_dash_range_not_credited() -> None:
    """An en-dash range [EV-001–EV-005] produces no occurrences.

    The en-dash (U+2013) is not a comma separator, so the whole inner
    content is one token.  It is not an exact supplied ID, and it is
    treated as ordinary prose (a range expression), so it is not a
    citation candidate.
    """
    response = "See [EV-001\u2013EV-005] for details."
    result = extract_citations(response, ["EV-001", "EV-005"])
    assert len(result.occurrences) == 0
    assert result.recognised_ids == ()


def test_double_dot_range_not_credited() -> None:
    """A double-dot range [EV-001..EV-005] is not a valid candidate."""
    # "EV-001..EV-005" — the double dot is in the allowed alphabet,
    # but the whole string is one token, not a comma-separated group.
    # It will be classified as unknown (not an exact match).
    response = "See [EV-001..EV-005] for details."
    result = extract_citations(response, ["EV-001", "EV-005"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "unknown"
    assert result.recognised_ids == ()


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


def test_result_type() -> None:
    """The result is a CitationExtractionResult."""
    result = extract_citations("See [EV-001].", ["EV-001"])
    assert isinstance(result, CitationExtractionResult)
    assert isinstance(result.occurrences, tuple)
    assert isinstance(result.recognised_ids, tuple)
    for occ in result.occurrences:
        assert isinstance(occ, CitationOccurrence)


def test_occurrence_fields() -> None:
    """Each occurrence has all required fields."""
    result = extract_citations("See [EV-001].", ["EV-001"])
    occ = result.occurrences[0]
    assert hasattr(occ, "raw")
    assert hasattr(occ, "parsed_id")
    assert hasattr(occ, "status")
    assert hasattr(occ, "reason")
    assert hasattr(occ, "start")
    assert hasattr(occ, "end")
    assert isinstance(occ.raw, str)
    assert isinstance(occ.status, str)
    assert isinstance(occ.reason, str)
    assert isinstance(occ.start, int)
    assert isinstance(occ.end, int)
    assert occ.end > occ.start


# ---------------------------------------------------------------------------
# Complex mixed scenario
# ---------------------------------------------------------------------------


def test_complex_mixed_scenario() -> None:
    """A complex response with mixed statuses, repeats, and prose."""
    response = (
        "The anomaly was first observed [SOC-001-E01]. "
        "See also [OTHER-CASE-E05] and [EV-001, EV-002]. "
        "The same anomaly [SOC-001-E01] was confirmed. "
        "Note [sic] that [EV-001] applies. "
        "See [click here](https://example.com) for more. "
        "Bare mention SOC-001-E01 is not credited. "
        "Empty [] brackets are malformed."
    )
    ids = ["SOC-001-E01", "EV-001", "EV-002"]
    result = extract_citations(response, ids)

    # Verify all offsets reproduce raw text.
    for occ in result.occurrences:
        assert response[occ.start:occ.end] == occ.raw

    # Count statuses.
    statuses = [occ.status for occ in result.occurrences]
    assert statuses.count("recognised") >= 4  # SOC-001-E01 x2, EV-001 x2, EV-002 x1
    assert "unknown" in statuses  # OTHER-CASE-E05, sic
    assert "malformed" in statuses  # []

    # recognised_ids in first-appearance order.
    assert result.recognised_ids == ("SOC-001-E01", "EV-001", "EV-002")


# ---------------------------------------------------------------------------
# Whitespace trimming of supplied IDs
# ---------------------------------------------------------------------------


def test_supplied_id_with_surrounding_whitespace() -> None:
    """Supplied IDs with surrounding whitespace are trimmed before matching."""
    result = extract_citations(
        "See [EV-001] for details.",
        ["  EV-001  "],
    )
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "EV-001"


# ---------------------------------------------------------------------------
# Multiple occurrences in comma group share offsets
# ---------------------------------------------------------------------------


def test_comma_group_tokens_share_offsets() -> None:
    """All tokens in a comma-separated group share the same start/end offsets."""
    response = "See [EV-001, EV-002, EV-003]."
    result = extract_citations(response, ["EV-001", "EV-002", "EV-003"])
    assert len(result.occurrences) == 3
    starts = {occ.start for occ in result.occurrences}
    ends = {occ.end for occ in result.occurrences}
    assert len(starts) == 1  # all share the same start
    assert len(ends) == 1    # all share the same end
    assert response[list(starts)[0]:list(ends)[0]] == "[EV-001, EV-002, EV-003]"


# ---------------------------------------------------------------------------
# Regression tests for reported issues
# ---------------------------------------------------------------------------


def test_trailing_comma_malformed() -> None:
    """[EV-1,] is malformed; a later valid citation is still detected."""
    response = "See [EV-1,] and [EV-2] for details."
    result = extract_citations(response, ["EV-1", "EV-2"])
    assert len(result.occurrences) == 2
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[1].status == "recognised"
    assert result.occurrences[1].parsed_id == "EV-2"
    assert result.recognised_ids == ("EV-2",)


def test_double_comma_malformed() -> None:
    """[EV-1,,EV-2] is malformed; a later valid citation is still detected."""
    response = "See [EV-1,,EV-2] and [EV-3] for details."
    result = extract_citations(response, ["EV-1", "EV-2", "EV-3"])
    assert len(result.occurrences) == 2
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[1].status == "recognised"
    assert result.occurrences[1].parsed_id == "EV-3"
    assert result.recognised_ids == ("EV-3",)


def test_leading_comma_malformed() -> None:
    """[,EV-1] is malformed (empty token); no credit for EV-1."""
    response = "See [,EV-1] and [EV-2] for details."
    result = extract_citations(response, ["EV-1", "EV-2"])
    assert len(result.occurrences) == 2
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[0].parsed_id is None
    assert result.occurrences[1].status == "recognised"
    assert result.occurrences[1].parsed_id == "EV-2"
    assert result.recognised_ids == ("EV-2",)


def test_empty_token_in_group_malformed() -> None:
    """[EV-1, ,EV-2] is malformed (empty token); no credit for either ID."""
    response = "See [EV-1, ,EV-2] and [EV-3] for details."
    result = extract_citations(response, ["EV-1", "EV-2", "EV-3"])
    assert len(result.occurrences) == 2
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[0].parsed_id is None
    assert result.occurrences[1].status == "recognised"
    assert result.occurrences[1].parsed_id == "EV-3"
    assert result.recognised_ids == ("EV-3",)


def test_unclosed_bracket_malformed() -> None:
    """Unclosed [EV-1 is malformed; a later valid citation is still detected."""
    response = "See [EV-1 and [EV-2] for details."
    result = extract_citations(response, ["EV-1", "EV-2"])
    # [EV-1 is unclosed (malformed), [EV-2] is recognised.
    assert len(result.occurrences) == 2
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[1].status == "recognised"
    assert result.occurrences[1].parsed_id == "EV-2"
    assert result.recognised_ids == ("EV-2",)


def test_nested_brackets_malformed() -> None:
    """[[EV-1]] is malformed without credit; [EV-1][EV-2] works as two."""
    response = "See [[EV-1]] and [EV-2] for details."
    result = extract_citations(response, ["EV-1", "EV-2"])
    assert len(result.occurrences) == 2
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[1].status == "recognised"
    assert result.occurrences[1].parsed_id == "EV-2"
    assert result.recognised_ids == ("EV-2",)

    # Adjacent citations still work.
    response2 = "See [EV-1][EV-2] for details."
    result2 = extract_citations(response2, ["EV-1", "EV-2"])
    assert len(result2.occurrences) == 2
    assert result2.occurrences[0].status == "recognised"
    assert result2.occurrences[1].status == "recognised"
    assert result2.recognised_ids == ("EV-1", "EV-2")


def test_markdown_link_excluded() -> None:
    """[EV-1](url) is excluded as a markdown link."""
    response = "See [EV-1](https://example.com) for details."
    result = extract_citations(response, ["EV-1"])
    assert len(result.occurrences) == 0
    assert result.recognised_ids == ()


def test_markdown_image_excluded() -> None:
    """![EV-1](url) is excluded as a markdown image."""
    response = "See ![EV-1](https://example.com) for details."
    result = extract_citations(response, ["EV-1"])
    assert len(result.occurrences) == 0
    assert result.recognised_ids == ()


def test_markdown_link_with_brackets_in_url() -> None:
    """[label](url/[EV-1]) excludes the full link including the URL.

    Only [EV-2] outside the link should be recognised.
    """
    response = "See [label](https://example.com/[EV-1]) and [EV-2] for details."
    result = extract_citations(response, ["EV-1", "EV-2"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "EV-2"
    assert result.occurrences[0].raw == "[EV-2]"
    assert response[result.occurrences[0].start:result.occurrences[0].end] == "[EV-2]"
    assert result.recognised_ids == ("EV-2",)


def test_markdown_image_with_brackets_in_url() -> None:
    """![image](url/[EV-1]) excludes the full image including the URL.

    No occurrences should be produced.
    """
    response = "See ![image](https://example.com/[EV-1]) for details."
    result = extract_citations(response, ["EV-1"])
    assert len(result.occurrences) == 0
    assert result.recognised_ids == ()


def test_markdown_link_with_brackets_in_url_and_valid_after() -> None:
    """A valid citation after a markdown link keeps its original offsets."""
    response = "See [label](https://example.com/[EV-1]) then [EV-2]."
    result = extract_citations(response, ["EV-1", "EV-2"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "EV-2"
    assert response[result.occurrences[0].start:result.occurrences[0].end] == "[EV-2]"
    assert result.recognised_ids == ("EV-2",)


def test_inline_code_excluded() -> None:
    """References inside inline code are ignored."""
    response = "Use `see [EV-1]` for details. See [EV-2] for real."
    result = extract_citations(response, ["EV-1", "EV-2"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "EV-2"
    assert result.recognised_ids == ("EV-2",)


def test_fenced_code_excluded() -> None:
    """References inside fenced code blocks are ignored."""
    response = "```\nSee [EV-1]\n```\nSee [EV-2] for details."
    result = extract_citations(response, ["EV-1", "EV-2"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "EV-2"
    assert result.recognised_ids == ("EV-2",)


def test_punctuation_in_ids() -> None:
    """[log:42] is recognised when exactly supplied."""
    response = "See [log:42] for details."
    result = extract_citations(response, ["log:42"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "log:42"
    assert result.recognised_ids == ("log:42",)


def test_punctuation_in_mixed_group() -> None:
    """[log:42, EV-1] in a mixed group is recognised."""
    response = "See [log:42, EV-1] for details."
    result = extract_citations(response, ["log:42", "EV-1"])
    assert len(result.occurrences) == 2
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].parsed_id == "log:42"
    assert result.occurrences[1].status == "recognised"
    assert result.occurrences[1].parsed_id == "EV-1"
    assert result.recognised_ids == ("log:42", "EV-1")


def test_deterministic_prefix_reason() -> None:
    """[EV-] with EV-1, EV-2, EV-3 gives a deterministic reason."""
    response = "See [EV-] for details."
    result = extract_citations(response, ["EV-1", "EV-2", "EV-3"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "ambiguous"
    # The reason should reference the first sorted match (EV-1).
    assert "EV-1" in result.occurrences[0].reason


def test_reject_dict_evidence_ids() -> None:
    """Dictionaries are rejected for evidence_ids."""
    with pytest.raises(CitationExtractionError):
        extract_citations("See [EV-1].", {"EV-1": "desc"})


def test_reject_set_evidence_ids() -> None:
    """Sets are rejected for evidence_ids."""
    with pytest.raises(CitationExtractionError):
        extract_citations("See [EV-1].", {"EV-1"})


def test_reject_generator_evidence_ids() -> None:
    """Generators are rejected for evidence_ids."""
    with pytest.raises(CitationExtractionError):
        extract_citations("See [EV-1].", (x for x in ["EV-1"]))


def test_reject_bytes_evidence_ids() -> None:
    """Bytes are rejected for evidence_ids."""
    with pytest.raises(CitationExtractionError):
        extract_citations("See [EV-1].", b"EV-1")


# ---------------------------------------------------------------------------
# Regression tests: empty tokens in comma groups (additional cases)
# ---------------------------------------------------------------------------


def test_leading_comma_malformed_only() -> None:
    """[,EV-1] alone is malformed (empty token before comma)."""
    result = extract_citations("[,EV-1]", ["EV-1"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[0].raw == "[,EV-1]"
    assert result.recognised_ids == ()


def test_trailing_comma_malformed_only() -> None:
    """[EV-1,] alone is malformed (empty token after comma)."""
    result = extract_citations("[EV-1,]", ["EV-1"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[0].raw == "[EV-1,]"
    assert result.recognised_ids == ()


def test_double_comma_malformed_only() -> None:
    """[EV-1,,EV-2] alone is malformed (empty token between commas)."""
    result = extract_citations("[EV-1,,EV-2]", ["EV-1", "EV-2"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[0].raw == "[EV-1,,EV-2]"
    assert result.recognised_ids == ()


def test_empty_token_in_group_malformed_only() -> None:
    """[EV-1, ,EV-2] alone is malformed (whitespace-only token)."""
    result = extract_citations("[EV-1, ,EV-2]", ["EV-1", "EV-2"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[0].raw == "[EV-1, ,EV-2]"
    assert result.recognised_ids == ()


def test_malformed_group_recover_later_valid() -> None:
    """A malformed group does not prevent later valid citations."""
    response = "[,EV-1] and [EV-2]"
    result = extract_citations(response, ["EV-1", "EV-2"])
    assert len(result.occurrences) == 2
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[0].raw == "[,EV-1]"
    assert result.occurrences[1].status == "recognised"
    assert result.occurrences[1].raw == "[EV-2]"
    assert result.recognised_ids == ("EV-2",)


# ---------------------------------------------------------------------------
# Regression tests: markdown links with brackets in URL (additional cases)
# ---------------------------------------------------------------------------


def test_markdown_link_with_brackets_in_url_only() -> None:
    """[label](https://example.com/[EV-1]) [EV-2] → only EV-2 recognised.

    The full link including the URL is excluded; the bracket in the URL
    is not a citation candidate.
    """
    response = "[label](https://example.com/[EV-1]) [EV-2]"
    result = extract_citations(response, ["EV-1", "EV-2"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].raw == "[EV-2]"
    assert result.occurrences[0].parsed_id == "EV-2"
    assert result.recognised_ids == ("EV-2",)
    # Verify offset correctness
    assert response[result.occurrences[0].start:result.occurrences[0].end] == "[EV-2]"


def test_markdown_image_with_brackets_in_url_only() -> None:
    """![image](url/[EV-1]) → no occurrences.

    The full image including the URL is excluded.
    """
    response = "![image](url/[EV-1])"
    result = extract_citations(response, ["EV-1"])
    assert result.occurrences == ()
    assert result.recognised_ids == ()


def test_markdown_link_with_brackets_in_url_and_valid_after_only() -> None:
    """[label](url/[EV-1]) [EV-2] → only EV-2 recognised.

    The link is excluded; the valid citation after it is detected.
    """
    response = "See [label](https://example.com/[EV-1]) and [EV-2] for details."
    result = extract_citations(response, ["EV-1", "EV-2"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].raw == "[EV-2]"
    assert result.occurrences[0].parsed_id == "EV-2"
    assert result.recognised_ids == ("EV-2",)
    # Verify offset correctness
    assert response[result.occurrences[0].start:result.occurrences[0].end] == "[EV-2]"


# ---------------------------------------------------------------------------
# Regression tests: en-dash and double-dot ranges (additional cases)
# ---------------------------------------------------------------------------


def test_en_dash_range_not_credited_only() -> None:
    """[EV-001–EV-005] (en-dash) → no occurrences.

    En-dash ranges are not citation candidates; they are not expanded
    or credited to either endpoint.
    """
    result = extract_citations("[EV-001–EV-005]", ["EV-001", "EV-005"])
    assert result.occurrences == ()
    assert result.recognised_ids == ()


def test_double_dot_range_not_credited_only() -> None:
    """[EV-001..EV-005] (double-dot) → one unknown occurrence.

    Double-dot ranges are not expanded; the whole group is one unknown
    occurrence with no recognised IDs.
    """
    result = extract_citations("[EV-001..EV-005]", ["EV-001", "EV-005"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "unknown"
    assert result.occurrences[0].raw == "[EV-001..EV-005]"
    assert result.occurrences[0].parsed_id is None
    assert result.recognised_ids == ()


# ---------------------------------------------------------------------------
# Regression tests: ordinary bracketed prose (additional cases)
# ---------------------------------------------------------------------------


def test_brackets_with_invalid_content_not_candidate_only() -> None:
    """[note: see below] is not a citation candidate.

    Ordinary bracketed prose with spaces is not a citation candidate.
    """
    result = extract_citations("[note: see below]", ["EV-1"])
    assert result.occurrences == ()
    assert result.recognised_ids == ()


def test_brackets_with_colon_and_space_not_candidate_only() -> None:
    """[see: section 3] is not a citation candidate.

    Ordinary bracketed prose with spaces is not a citation candidate.
    """
    result = extract_citations("[see: section 3]", ["EV-1"])
    assert result.occurrences == ()
    assert result.recognised_ids == ()


def test_brackets_with_multiple_words_not_candidate_only() -> None:
    """[see below] is not a citation candidate.

    Ordinary bracketed prose with spaces is not a citation candidate.
    """
    result = extract_citations("[see below]", ["EV-1"])
    assert result.occurrences == ()
    assert result.recognised_ids == ()


def test_brackets_with_single_word_is_candidate_only() -> None:
    """[sic] is a citation candidate (single word, no spaces).

    Single-word bracketed text is a candidate; it is classified as
    unknown if not in the supplied IDs.
    """
    result = extract_citations("[sic]", ["EV-1"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "unknown"
    assert result.occurrences[0].raw == "[sic]"
    assert result.occurrences[0].parsed_id is None
    assert result.recognised_ids == ()


# ---------------------------------------------------------------------------
# Regression tests: nested and unclosed brackets (additional cases)
# ---------------------------------------------------------------------------


def test_nested_brackets_malformed_only() -> None:
    """[[EV-1]] is one malformed occurrence with no credit."""
    result = extract_citations("[[EV-1]]", ["EV-1"])
    assert len(result.occurrences) == 1
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[0].raw == "[[EV-1]]"
    assert result.occurrences[0].parsed_id is None
    assert result.recognised_ids == ()


def test_adjacent_valid_references_only() -> None:
    """[EV-1][EV-2] are two adjacent valid references."""
    result = extract_citations("[EV-1][EV-2]", ["EV-1", "EV-2"])
    assert len(result.occurrences) == 2
    assert result.occurrences[0].status == "recognised"
    assert result.occurrences[0].raw == "[EV-1]"
    assert result.occurrences[1].status == "recognised"
    assert result.occurrences[1].raw == "[EV-2]"
    assert result.recognised_ids == ("EV-1", "EV-2")


def test_unclosed_bracket_malformed_only() -> None:
    """[EV-1 and [EV-2] → malformed + recognised.

    The unclosed [EV-1 is malformed; the closed [EV-2] is recognised.
    """
    response = "[EV-1 and [EV-2]"
    result = extract_citations(response, ["EV-1", "EV-2"])
    assert len(result.occurrences) == 2
    assert result.occurrences[0].status == "malformed"
    assert result.occurrences[0].raw == "[EV-1 and"
    assert result.occurrences[0].parsed_id is None
    assert result.occurrences[1].status == "recognised"
    assert result.occurrences[1].raw == "[EV-2]"
    assert result.occurrences[1].parsed_id == "EV-2"
    assert result.recognised_ids == ("EV-2",)
    # Verify offset correctness
    assert response[result.occurrences[0].start:result.occurrences[0].end] == "[EV-1 and"
    assert response[result.occurrences[1].start:result.occurrences[1].end] == "[EV-2]"
