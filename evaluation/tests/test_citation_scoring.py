"""Offline synthetic tests for Phase 5e.2 citation scoring.

All data is synthetic; no network, no JSON loading, no real data.
Tests cover:
* basic correct and incorrect citations
* missing citations (no links)
* duplicates (same id cited multiple times)
* grouped references (shared offsets)
* wrong evidence (genuine id against wrong finding)
* ambiguity (pending)
* failed attempts (no credit)
* invalid inputs (case id mismatch, bad link indices, unknown finding ids)
* deterministic output
* hand-calculated Appendix D example
* swapped citations (both scores zero)
* zero denominators (None ratios)
* manual-review findings (pending)
* optional findings (affect correctness only, not coverage)
"""

from __future__ import annotations

import copy
import pytest

from evaluation.citation_extraction import (
    CitationExtractionResult,
    CitationOccurrence,
)
from evaluation.citation_scoring import (
    CitationAttemptScore,
    CitationDecision,
    CitationScoringError,
    score_citations,
)
from evaluation.dataset_loader import Evidence, Finding, GroundTruth, PublicCase


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_case(
    case_id: str = "case-1",
    evidence_ids: tuple[str, ...] = ("ev-1", "ev-2"),
) -> PublicCase:
    return PublicCase(
        id=case_id,
        category="authentication_anomalies",
        split="development",
        question="Test question",
        evidence=tuple(Evidence(id=eid, text=f"Evidence {eid}") for eid in evidence_ids),
    )


def _make_truth(
    case_id: str = "case-1",
    findings: tuple[Finding, ...] = (),
) -> GroundTruth:
    return GroundTruth(
        case_id=case_id,
        expected_action="investigate",
        justification="Test justification",
        findings=findings,
    )


def _make_finding(
    fid: str = "f1",
    supporting: tuple[str, ...] = ("ev-1",),
    citation_required: bool = True,
    manual_review: bool = False,
) -> Finding:
    return Finding(
        id=fid,
        canonical_text=f"Finding {fid}",
        accepted_aliases=(),
        supporting_evidence_ids=supporting,
        citation_required=citation_required,
        manual_review=manual_review,
    )


def _make_occurrence(
    raw: str = "[ev-1]",
    parsed_id: str | None = "ev-1",
    status: str = "recognised",
    reason: str = "test",
    start: int = 0,
    end: int = 6,
) -> CitationOccurrence:
    return CitationOccurrence(
        raw=raw,
        parsed_id=parsed_id,
        status=status,
        reason=reason,
        start=start,
        end=end,
    )


def _make_extraction(occurrences: tuple[CitationOccurrence, ...]) -> CitationExtractionResult:
    recognised = tuple(
        occ.parsed_id
        for occ in occurrences
        if occ.status == "recognised" and occ.parsed_id is not None
    )
    seen: set[str] = set()
    unique: list[str] = []
    for rid in recognised:
        if rid not in seen:
            seen.add(rid)
            unique.append(rid)
    return CitationExtractionResult(
        occurrences=occurrences,
        recognised_ids=tuple(unique),
    )


# ---------------------------------------------------------------------------
# Basic correct and incorrect citations
# ---------------------------------------------------------------------------


def test_single_correct_citation() -> None:
    """A recognised, supplied id linked to the correct finding is correct."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    result = score_citations(case, truth, extraction, links={0: "f1"})

    assert result.correct_pairs == 1
    assert result.assessable_pairs == 1
    assert result.correctness == 1.0
    assert result.correct_findings == 1
    assert result.required_findings == 1
    assert result.coverage == 1.0
    assert result.pending is False
    assert result.provisional is False
    assert len(result.decisions) == 1
    assert result.decisions[0].decision == "correct"
    assert result.decisions[0].finding_id == "f1"


def test_single_incorrect_citation_wrong_finding() -> None:
    """A genuine id used against the wrong finding is incorrect."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",)),
        _make_finding("f2", ("ev-2",)),
    ))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    # Link ev-1 to f2, which does not support ev-1.
    result = score_citations(case, truth, extraction, links={0: "f2"})

    assert result.correct_pairs == 0
    assert result.assessable_pairs == 1
    assert result.correctness == 0.0
    assert result.correct_findings == 0
    assert result.required_findings == 2
    assert result.coverage == 0.0
    assert result.decisions[0].decision == "incorrect"


def test_unknown_reference_is_incorrect() -> None:
    """An unknown reference is counted as incorrect."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ = _make_occurrence("[unknown-id]", None, "unknown", "not supplied")
    extraction = _make_extraction((occ,))
    result = score_citations(case, truth, extraction, links={0: "f1"})

    assert result.correct_pairs == 0
    assert result.assessable_pairs == 1
    assert result.correctness == 0.0
    assert result.decisions[0].decision == "incorrect"


def test_malformed_reference_is_incorrect() -> None:
    """A malformed reference is counted as incorrect."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ = _make_occurrence("[]", None, "malformed", "empty brackets")
    extraction = _make_extraction((occ,))
    result = score_citations(case, truth, extraction, links={0: "f1"})

    assert result.correct_pairs == 0
    assert result.assessable_pairs == 1
    assert result.correctness == 0.0
    assert result.decisions[0].decision == "incorrect"


# ---------------------------------------------------------------------------
# Missing citations (no links)
# ---------------------------------------------------------------------------


def test_unresolved_recognised_link_is_pending() -> None:
    """A recognised id with no linked finding is pending."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    result = score_citations(case, truth, extraction, links=None)

    assert result.correct_pairs == 0
    assert result.assessable_pairs == 0
    assert result.correctness is None
    assert result.correct_findings == 0
    assert result.required_findings == 1
    assert result.coverage == 0.0
    assert result.pending is True
    assert result.provisional is True
    assert len(result.pending_reasons) >= 1
    assert result.decisions[0].decision == "pending"
    assert result.decisions[0].finding_id is None


# ---------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------


def test_duplicate_citations_deduplicated() -> None:
    """Citing the same id multiple times for the same finding counts once."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ1 = _make_occurrence("[ev-1]", "ev-1", "recognised", start=0, end=6)
    occ2 = _make_occurrence("[ev-1]", "ev-1", "recognised", start=10, end=16)
    extraction = _make_extraction((occ1, occ2))
    result = score_citations(case, truth, extraction, links={0: "f1", 1: "f1"})

    assert result.correct_pairs == 1
    assert result.assessable_pairs == 1
    assert result.correctness == 1.0
    assert result.correct_findings == 1
    assert result.coverage == 1.0
    # Both occurrences preserved in order.
    assert len(result.decisions) == 2
    assert result.decisions[0].decision == "correct"
    assert result.decisions[1].decision == "correct"


def test_same_evidence_different_findings_independently_assessable() -> None:
    """The same evidence id can be correct for two different findings."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",)),
        _make_finding("f2", ("ev-1",)),
    ))
    occ1 = _make_occurrence("[ev-1]", "ev-1", "recognised", start=0, end=6)
    occ2 = _make_occurrence("[ev-1]", "ev-1", "recognised", start=10, end=16)
    extraction = _make_extraction((occ1, occ2))
    result = score_citations(case, truth, extraction, links={0: "f1", 1: "f2"})

    assert result.correct_pairs == 2
    assert result.assessable_pairs == 2
    assert result.correctness == 1.0
    assert result.correct_findings == 2
    assert result.required_findings == 2
    assert result.coverage == 1.0


# ---------------------------------------------------------------------------
# Grouped references (shared offsets)
# ---------------------------------------------------------------------------


def test_grouped_reference_shared_offsets() -> None:
    """Grouped references sharing offsets are scored per occurrence."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",)),
        _make_finding("f2", ("ev-2",)),
    ))
    # Two occurrences with the same raw text and offsets (grouped).
    occ1 = _make_occurrence("[ev-1, ev-2]", "ev-1", "recognised", start=0, end=12)
    occ2 = _make_occurrence("[ev-1, ev-2]", "ev-2", "recognised", start=0, end=12)
    extraction = _make_extraction((occ1, occ2))
    result = score_citations(case, truth, extraction, links={0: "f1", 1: "f2"})

    assert result.correct_pairs == 2
    assert result.assessable_pairs == 2
    assert result.correctness == 1.0
    assert result.correct_findings == 2
    assert result.coverage == 1.0
    assert len(result.decisions) == 2


# ---------------------------------------------------------------------------
# Ambiguity
# ---------------------------------------------------------------------------


def test_ambiguous_reference_is_pending() -> None:
    """An ambiguous reference is pending with no automatic credit."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ = _make_occurrence(
        "[ev-1]", None, "ambiguous", "prefix collision with ev-10"
    )
    extraction = _make_extraction((occ,))
    result = score_citations(case, truth, extraction, links={0: "f1"})

    assert result.correct_pairs == 0
    assert result.assessable_pairs == 0
    assert result.correctness is None
    assert result.correct_findings == 0
    assert result.coverage == 0.0
    assert result.pending is True
    assert result.provisional is True
    assert len(result.pending_reasons) >= 1
    assert result.decisions[0].decision == "pending"


# ---------------------------------------------------------------------------
# Failed attempts
# ---------------------------------------------------------------------------


def test_failed_attempt_no_credit() -> None:
    """A failed attempt is retained with no credit."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",)),
        _make_finding("f2", ("ev-2",)),
    ))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    result = score_citations(case, truth, extraction, links={0: "f1"}, success=False)

    assert result.success is False
    assert result.correct_pairs == 0
    assert result.assessable_pairs == 0
    assert result.correctness is None
    assert result.correct_findings == 0
    assert result.required_findings == 0
    assert result.coverage is None
    assert result.pending is False
    assert result.provisional is False
    assert result.decisions[0].decision == "incorrect"
    assert "failed attempt" in result.decisions[0].reason


# ---------------------------------------------------------------------------
# Invalid inputs
# ---------------------------------------------------------------------------


def test_case_id_mismatch_raises() -> None:
    """Mismatched case ids raise CitationScoringError."""
    case = _make_case(case_id="case-1")
    truth = _make_truth(case_id="case-2")
    extraction = _make_extraction(())
    with pytest.raises(CitationScoringError, match="case id mismatch"):
        score_citations(case, truth, extraction)


def test_invalid_link_index_raises() -> None:
    """Out-of-range link indices raise CitationScoringError."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    with pytest.raises(CitationScoringError, match="out of range"):
        score_citations(case, truth, extraction, links={5: "f1"})


def test_unknown_finding_id_in_links_raises() -> None:
    """Unknown finding ids in links raise CitationScoringError."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    with pytest.raises(CitationScoringError, match="not a valid finding id"):
        score_citations(case, truth, extraction, links={0: "nonexistent"})


def test_duplicate_link_index_raises() -> None:
    """Duplicate link indices raise CitationScoringError."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    with pytest.raises(CitationScoringError, match="duplicate link"):
        score_citations(case, truth, extraction, links=[(0, "f1"), (0, "f1")])


def test_non_int_link_index_raises() -> None:
    """Non-int link indices raise CitationScoringError."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    with pytest.raises(CitationScoringError, match="link index must be an int"):
        score_citations(case, truth, extraction, links={"0": "f1"})


def test_blank_finding_id_in_links_raises() -> None:
    """Blank finding ids in links raise CitationScoringError."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    with pytest.raises(CitationScoringError, match="non-blank string"):
        score_citations(case, truth, extraction, links={0: "  "})


# ---------------------------------------------------------------------------
# Deterministic output
# ---------------------------------------------------------------------------


def test_deterministic_output() -> None:
    """Scoring the same inputs twice produces identical results."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",)),
        _make_finding("f2", ("ev-2",)),
    ))
    occ1 = _make_occurrence("[ev-1]", "ev-1", "recognised", start=0, end=6)
    occ2 = _make_occurrence("[ev-2]", "ev-2", "recognised", start=10, end=16)
    extraction = _make_extraction((occ1, occ2))
    links = {0: "f1", 1: "f2"}

    r1 = score_citations(case, truth, extraction, links=links)
    r2 = score_citations(case, truth, extraction, links=links)

    assert r1 == r2
    assert r1.correctness == r2.correctness
    assert r1.coverage == r2.coverage
    assert r1.decisions == r2.decisions
    assert r1.pending_reasons == r2.pending_reasons


def test_deterministic_with_different_link_order() -> None:
    """Link order does not affect the result (dict keys are the indices)."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",)),
        _make_finding("f2", ("ev-2",)),
    ))
    occ1 = _make_occurrence("[ev-1]", "ev-1", "recognised", start=0, end=6)
    occ2 = _make_occurrence("[ev-2]", "ev-2", "recognised", start=10, end=16)
    extraction = _make_extraction((occ1, occ2))

    r1 = score_citations(case, truth, extraction, links={0: "f1", 1: "f2"})
    r2 = score_citations(case, truth, extraction, links={1: "f2", 0: "f1"})

    assert r1 == r2


# ---------------------------------------------------------------------------
# Appendix D hand-calculated example
# ---------------------------------------------------------------------------


def test_appendix_d_example() -> None:
    """Appendix D: f1 requires ev-1, f2 requires ev-2.

    Both findings are matched.  f1 cites ev-1 twice and ev-2 once.
    f2 cites nothing.  Correctness and coverage should both be 1/2.
    """
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",)),
        _make_finding("f2", ("ev-2",)),
    ))
    # f1 cites ev-1 twice and ev-2 once.
    occ1 = _make_occurrence("[ev-1]", "ev-1", "recognised", start=0, end=6)
    occ2 = _make_occurrence("[ev-1]", "ev-1", "recognised", start=10, end=16)
    occ3 = _make_occurrence("[ev-2]", "ev-2", "recognised", start=20, end=26)
    extraction = _make_extraction((occ1, occ2, occ3))
    # f2 cites nothing (no occurrences linked to f2).
    links = {0: "f1", 1: "f1", 2: "f1"}

    result = score_citations(case, truth, extraction, links=links)

    # Correct pairs: (f1, ev-1) is correct. (f1, ev-2) is incorrect
    # (ev-2 is not in f1's supporting evidence).
    assert result.correct_pairs == 1
    assert result.assessable_pairs == 2
    assert result.correctness == 0.5  # 1/2

    # Coverage: f1 has a correct citation, f2 does not.
    assert result.correct_findings == 1
    assert result.required_findings == 2
    assert result.coverage == 0.5  # 1/2

    assert result.pending is False
    assert result.provisional is False


def test_swapped_citations_both_zero() -> None:
    """Swapped citations: f1 cites ev-2, f2 cites ev-1. Both scores zero."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",)),
        _make_finding("f2", ("ev-2",)),
    ))
    occ1 = _make_occurrence("[ev-2]", "ev-2", "recognised", start=0, end=6)
    occ2 = _make_occurrence("[ev-1]", "ev-1", "recognised", start=10, end=16)
    extraction = _make_extraction((occ1, occ2))
    # f1 cites ev-2 (wrong), f2 cites ev-1 (wrong).
    links = {0: "f1", 1: "f2"}

    result = score_citations(case, truth, extraction, links=links)

    assert result.correct_pairs == 0
    assert result.assessable_pairs == 2
    assert result.correctness == 0.0
    assert result.correct_findings == 0
    assert result.required_findings == 2
    assert result.coverage == 0.0
    assert result.decisions[0].decision == "incorrect"
    assert result.decisions[1].decision == "incorrect"


# ---------------------------------------------------------------------------
# Zero denominators
# ---------------------------------------------------------------------------


def test_zero_denominator_correctness_none() -> None:
    """No assessable pairs yields None correctness."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    # No occurrences at all.
    extraction = _make_extraction(())
    result = score_citations(case, truth, extraction)

    assert result.correct_pairs == 0
    assert result.assessable_pairs == 0
    assert result.correctness is None
    assert result.correct_findings == 0
    assert result.required_findings == 1
    assert result.coverage == 0.0


def test_zero_denominator_coverage_none() -> None:
    """No citation_required findings yields None coverage."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",), citation_required=False),
    ))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    result = score_citations(case, truth, extraction, links={0: "f1"})

    assert result.correct_pairs == 1
    assert result.assessable_pairs == 1
    assert result.correctness == 1.0
    assert result.correct_findings == 0
    assert result.required_findings == 0
    assert result.coverage is None


# ---------------------------------------------------------------------------
# Manual-review findings
# ---------------------------------------------------------------------------


def test_manual_review_finding_is_pending() -> None:
    """A manual-review finding is pending with no automatic credit."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",), manual_review=True),
    ))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    result = score_citations(case, truth, extraction, links={0: "f1"})

    assert result.correct_pairs == 0
    assert result.assessable_pairs == 0
    assert result.correctness is None
    assert result.correct_findings == 0
    assert result.coverage == 0.0
    assert result.pending is True
    assert result.provisional is True
    assert any("manual_review" in r for r in result.pending_reasons)
    assert result.decisions[0].decision == "pending"


# ---------------------------------------------------------------------------
# Optional findings
# ---------------------------------------------------------------------------


def test_optional_finding_affects_correctness_only() -> None:
    """Optional findings (citation_required=False) affect correctness only."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",), citation_required=False),
        _make_finding("f2", ("ev-2",), citation_required=True),
    ))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    result = score_citations(case, truth, extraction, links={0: "f1"})

    # f1 is optional: correct citation counts for correctness.
    assert result.correct_pairs == 1
    assert result.assessable_pairs == 1
    assert result.correctness == 1.0
    # f1 is not citation_required, so it doesn't count for coverage.
    assert result.correct_findings == 0
    assert result.required_findings == 1
    assert result.coverage == 0.0


# ---------------------------------------------------------------------------
# Occurrence preservation
# ---------------------------------------------------------------------------


def test_all_occurrences_preserved_in_order() -> None:
    """Every occurrence is preserved in order with raw text, offsets, link,
    decision, and reason."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",)),
        _make_finding("f2", ("ev-2",)),
    ))
    occ1 = _make_occurrence("[ev-1]", "ev-1", "recognised", start=0, end=6)
    occ2 = _make_occurrence("[unknown]", None, "unknown", "not supplied", start=10, end=18)
    occ3 = _make_occurrence("[ev-2]", "ev-2", "recognised", start=20, end=26)
    extraction = _make_extraction((occ1, occ2, occ3))
    links = {0: "f1", 2: "f2"}

    result = score_citations(case, truth, extraction, links=links)

    assert len(result.decisions) == 3
    d0, d1, d2 = result.decisions

    assert d0.occurrence_index == 0
    assert d0.raw == "[ev-1]"
    assert d0.start == 0
    assert d0.end == 6
    assert d0.finding_id == "f1"
    assert d0.decision == "correct"

    assert d1.occurrence_index == 1
    assert d1.raw == "[unknown]"
    assert d1.start == 10
    assert d1.end == 18
    assert d1.finding_id is None
    assert d1.decision == "incorrect"

    assert d2.occurrence_index == 2
    assert d2.raw == "[ev-2]"
    assert d2.start == 20
    assert d2.end == 26
    assert d2.finding_id == "f2"
    assert d2.decision == "correct"


# ---------------------------------------------------------------------------
# Input immutability
# ---------------------------------------------------------------------------


def test_inputs_not_mutated() -> None:
    """Scoring does not mutate the input objects."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    links = {0: "f1"}

    case_copy = copy.deepcopy(case)
    truth_copy = copy.deepcopy(truth)
    extraction_copy = copy.deepcopy(extraction)
    links_copy = copy.deepcopy(links)

    score_citations(case, truth, extraction, links=links)

    assert case == case_copy
    assert truth == truth_copy
    assert extraction == extraction_copy
    assert links == links_copy


# ---------------------------------------------------------------------------
# Mixed decisions
# ---------------------------------------------------------------------------


def test_mixed_decisions() -> None:
    """A mix of correct, incorrect, and pending decisions."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",)),
        _make_finding("f2", ("ev-2",)),
    ))
    occ1 = _make_occurrence("[ev-1]", "ev-1", "recognised", start=0, end=6)
    occ2 = _make_occurrence("[unknown]", None, "unknown", "not supplied", start=10, end=18)
    occ3 = _make_occurrence("[ev-1]", None, "ambiguous", "prefix collision", start=20, end=26)
    extraction = _make_extraction((occ1, occ2, occ3))
    links = {0: "f1"}

    result = score_citations(case, truth, extraction, links=links)

    assert result.correct_pairs == 1
    assert result.assessable_pairs == 2  # (f1, ev-1) correct + (unlinked, unknown) incorrect
    assert result.correctness == 0.5
    assert result.correct_findings == 1
    assert result.required_findings == 2
    assert result.coverage == 0.5
    assert result.pending is True
    assert result.provisional is True

    assert result.decisions[0].decision == "correct"
    assert result.decisions[1].decision == "incorrect"
    assert result.decisions[2].decision == "pending"


# ---------------------------------------------------------------------------
# Links as sequence of pairs
# ---------------------------------------------------------------------------


def test_links_as_sequence_of_pairs() -> None:
    """Links can be provided as a sequence of (index, finding_id) pairs."""
    case = _make_case()
    truth = _make_truth(findings=(_make_finding("f1", ("ev-1",)),))
    occ = _make_occurrence("[ev-1]", "ev-1", "recognised")
    extraction = _make_extraction((occ,))
    result = score_citations(case, truth, extraction, links=[(0, "f1")])

    assert result.correct_pairs == 1
    assert result.correctness == 1.0
    assert result.coverage == 1.0


# ---------------------------------------------------------------------------
# Empty extraction
# ---------------------------------------------------------------------------


def test_empty_extraction() -> None:
    """An empty extraction yields zero counts and None correctness."""
    case = _make_case()
    truth = _make_truth(findings=(
        _make_finding("f1", ("ev-1",)),
        _make_finding("f2", ("ev-2",)),
    ))
    extraction = _make_extraction(())
    result = score_citations(case, truth, extraction)

    assert result.correct_pairs == 0
    assert result.assessable_pairs == 0
    assert result.correctness is None
    assert result.correct_findings == 0
    assert result.required_findings == 2
    assert result.coverage == 0.0
    assert result.pending is False
    assert result.provisional is False
    assert result.decisions == ()


# ---------------------------------------------------------------------------
# Phase 5e.2 regression tests
# ---------------------------------------------------------------------------


def test_repeated_incorrect_citations_deduplicated() -> None:
    """Repeated incorrect citations for the same (finding, id) pair count once."""
    case = _make_case(evidence_ids=("ev-1", "ev-2"))
    truth = _make_truth(
        findings=(
            _make_finding("f1", supporting=("ev-1",)),
        )
    )
    # f1 cites ev-2 three times (wrong finding) — all incorrect, dedup to 1 pair
    extraction = _make_extraction(
        (
            _make_occurrence("ev-2", "ev-2", "recognised"),
            _make_occurrence("ev-2", "ev-2", "recognised"),
            _make_occurrence("ev-2", "ev-2", "recognised"),
        )
    )
    result = score_citations(case, truth, extraction, links={0: "f1", 1: "f1", 2: "f1"}, success=True)
    assert result.correct_pairs == 0
    assert result.assessable_pairs == 1  # deduplicated
    assert result.correctness == 0.0
    assert len(result.decisions) == 3  # all occurrences preserved


def test_repeated_pending_citations_deduplicated() -> None:
    """Repeated pending citations for the same (finding, id) pair count once."""
    case = _make_case(evidence_ids=("ev-1", "ev-2"))
    truth = _make_truth(
        findings=(
            _make_finding("f1", supporting=("ev-1",)),
        )
    )
    # f1 cites an ambiguous reference three times — all pending, dedup to 1 pair
    extraction = _make_extraction(
        (
            _make_occurrence("[1]", None, "ambiguous"),
            _make_occurrence("[1]", None, "ambiguous"),
            _make_occurrence("[1]", None, "ambiguous"),
        )
    )
    result = score_citations(case, truth, extraction, links={0: "f1", 1: "f1", 2: "f1"}, success=True)
    assert result.correct_pairs == 0
    assert result.assessable_pairs == 0
    assert result.correctness is None
    assert result.pending_occurrences == 3
    assert result.pending_pairs == 1  # deduplicated
    assert result.pending is True
    assert result.provisional is True
    assert len(result.decisions) == 3  # all occurrences preserved


def test_attempt_score_matched_and_unmatched_finding() -> None:
    """attempt_score with matched and unmatched findings."""
    from evaluation.scoring import AttemptScore

    case = _make_case(evidence_ids=("ev-1", "ev-2"))
    truth = _make_truth(
        findings=(
            _make_finding("f1", supporting=("ev-1",)),
            _make_finding("f2", supporting=("ev-2",)),
        )
    )
    extraction = _make_extraction(
        (
            _make_occurrence("ev-1", "ev-1", "recognised"),
        )
    )
    # f1 is matched, f2 is unmatched (missed)
    attempt = AttemptScore(
        case_id="case-1",
        repetition=1,
        success=True,
        tp=1,
        fp=0,
        fn=1,
        matched_ids=("f1",),
        unmatched_ids=("f2",),
        unsupported_claims=(),
        review_reasons=(),
        pending=False,
    )
    result = score_citations(
        case, truth, extraction, links={0: "f1"}, success=True, attempt_score=attempt
    )
    # f1 is correct, f2 is missed (in coverage denominator)
    assert result.correct_pairs == 1
    assert result.assessable_pairs == 1
    assert result.correctness == 1.0
    assert result.correct_findings == 1
    assert result.required_findings == 2  # f2 is still in the denominator
    assert result.coverage == 0.5
    assert result.total_required_findings == 2


def test_attempt_score_link_to_unmatched_finding_rejected() -> None:
    """Links to findings outside matched_ids are rejected."""
    from evaluation.scoring import AttemptScore

    case = _make_case(evidence_ids=("ev-1", "ev-2"))
    truth = _make_truth(
        findings=(
            _make_finding("f1", supporting=("ev-1",)),
            _make_finding("f2", supporting=("ev-2",)),
        )
    )
    extraction = _make_extraction(
        (
            _make_occurrence("ev-1", "ev-1", "recognised"),
        )
    )
    # f2 is unmatched, but the link points to f2
    attempt = AttemptScore(
        case_id="case-1",
        repetition=1,
        success=True,
        tp=0,
        fp=0,
        fn=2,
        matched_ids=(),
        unmatched_ids=("f1", "f2"),
        unsupported_claims=(),
        review_reasons=(),
        pending=False,
    )
    with pytest.raises(CitationScoringError, match="not in matched_ids"):
        score_citations(
            case, truth, extraction, links={0: "f2"}, success=True, attempt_score=attempt
        )


def test_attempt_score_case_id_mismatch() -> None:
    """Case id mismatch between attempt_score and public case is rejected."""
    from evaluation.scoring import AttemptScore

    case = _make_case(evidence_ids=("ev-1",))
    truth = _make_truth(findings=(_make_finding("f1", supporting=("ev-1",)),))
    extraction = _make_extraction(
        (_make_occurrence("ev-1", "ev-1", "recognised"),)
    )
    attempt = AttemptScore(
        case_id="different-case",
        repetition=1,
        success=True,
        tp=1,
        fp=0,
        fn=0,
        matched_ids=("f1",),
        unmatched_ids=(),
        unsupported_claims=(),
        review_reasons=(),
        pending=False,
    )
    with pytest.raises(CitationScoringError, match="case id"):
        score_citations(
            case, truth, extraction, links={0: "f1"}, success=True, attempt_score=attempt
        )


def test_attempt_score_success_mismatch() -> None:
    """Success mismatch between attempt_score and success parameter is rejected."""
    from evaluation.scoring import AttemptScore

    case = _make_case(evidence_ids=("ev-1",))
    truth = _make_truth(findings=(_make_finding("f1", supporting=("ev-1",)),))
    extraction = _make_extraction(
        (_make_occurrence("ev-1", "ev-1", "recognised"),)
    )
    attempt = AttemptScore(
        case_id="case-1",
        repetition=1,
        success=False,  # mismatch with success=True
        tp=0,
        fp=0,
        fn=1,
        matched_ids=("f1",),
        unmatched_ids=(),
        unsupported_claims=(),
        review_reasons=(),
        pending=False,
    )
    with pytest.raises(CitationScoringError, match="success"):
        score_citations(
            case, truth, extraction, links={0: "f1"}, success=True, attempt_score=attempt
        )


def test_duplicate_evidence_ids_rejected() -> None:
    """Duplicate evidence ids in the public case are rejected."""
    case = _make_case(evidence_ids=("ev-1", "ev-1"))
    truth = _make_truth(findings=(_make_finding("f1", supporting=("ev-1",)),))
    extraction = _make_extraction(
        (_make_occurrence("ev-1", "ev-1", "recognised"),)
    )
    with pytest.raises(CitationScoringError, match="duplicate evidence"):
        score_citations(case, truth, extraction, links={0: "f1"}, success=True)


def test_blank_evidence_id_rejected() -> None:
    """Blank evidence ids in the public case are rejected."""
    case = _make_case(evidence_ids=("ev-1", ""))
    truth = _make_truth(findings=(_make_finding("f1", supporting=("ev-1",)),))
    extraction = _make_extraction(
        (_make_occurrence("ev-1", "ev-1", "recognised"),)
    )
    with pytest.raises(CitationScoringError, match="non-blank string"):
        score_citations(case, truth, extraction, links={0: "f1"}, success=True)


def test_duplicate_finding_ids_rejected() -> None:
    """Duplicate finding ids in the ground truth are rejected."""
    case = _make_case(evidence_ids=("ev-1",))
    truth = _make_truth(
        findings=(
            _make_finding("f1", supporting=("ev-1",)),
            _make_finding("f1", supporting=("ev-1",)),  # duplicate
        )
    )
    extraction = _make_extraction(
        (_make_occurrence("ev-1", "ev-1", "recognised"),)
    )
    with pytest.raises(CitationScoringError, match="duplicate finding"):
        score_citations(case, truth, extraction, links={0: "f1"}, success=True)


def test_blank_finding_id_rejected() -> None:
    """Blank finding ids in the ground truth are rejected."""
    case = _make_case(evidence_ids=("ev-1",))
    truth = _make_truth(
        findings=(
            _make_finding("", supporting=("ev-1",)),  # blank
        )
    )
    extraction = _make_extraction(
        (_make_occurrence("ev-1", "ev-1", "recognised"),)
    )
    with pytest.raises(CitationScoringError, match="non-blank string"):
        score_citations(case, truth, extraction, links={0: "f1"}, success=True)


def test_supporting_evidence_ids_reference_nonexistent_evidence() -> None:
    """supporting_evidence_ids referencing non-existent evidence is rejected."""
    case = _make_case(evidence_ids=("ev-1",))
    truth = _make_truth(
        findings=(
            _make_finding("f1", supporting=("ev-1", "ev-nonexistent")),
        )
    )
    extraction = _make_extraction(
        (_make_occurrence("ev-1", "ev-1", "recognised"),)
    )
    with pytest.raises(CitationScoringError, match="not in the public case"):
        score_citations(case, truth, extraction, links={0: "f1"}, success=True)


def test_failed_attempt_with_two_required_findings() -> None:
    """Failed attempt with two required findings records total_required_findings."""
    case = _make_case(evidence_ids=("ev-1", "ev-2"))
    truth = _make_truth(
        findings=(
            _make_finding("f1", supporting=("ev-1",)),
            _make_finding("f2", supporting=("ev-2",)),
        )
    )
    extraction = _make_extraction(
        (
            _make_occurrence("ev-1", "ev-1", "recognised"),
            _make_occurrence("ev-2", "ev-2", "recognised"),
        )
    )
    result = score_citations(case, truth, extraction, links={0: "f1", 1: "f2"}, success=False)
    assert result.success is False
    assert result.correct_pairs == 0
    assert result.assessable_pairs == 0
    assert result.correctness is None
    assert result.correct_findings == 0
    assert result.required_findings == 0
    assert result.coverage is None
    assert result.total_required_findings == 2  # audit: 2 required findings existed
    assert result.pending_occurrences == 0
    assert result.pending_pairs == 0
    assert result.pending is False
    assert result.provisional is False
    assert len(result.decisions) == 2
    assert all(d.decision == "incorrect" for d in result.decisions)
    assert all("failed attempt" in d.reason for d in result.decisions)


# ---------------------------------------------------------------------------
# Regression: manual-review reason consistency
# ---------------------------------------------------------------------------


def test_manual_review_single_reason_for_repeated_citations():
    """Same manual-review finding cited twice → exactly one pending reason,
    two pending occurrences, one pending pair, two audit decisions, no credit."""
    case = _make_case(evidence_ids=("ev-1",))
    finding = _make_finding(
        fid="f1",
        supporting=("ev-1",),
        citation_required=True,
        manual_review=True,
    )
    truth = _make_truth(findings=(finding,))
    occs = (
        _make_occurrence(raw="[ev-1]", parsed_id="ev-1", status="recognised"),
        _make_occurrence(raw="[ev-1]", parsed_id="ev-1", status="recognised"),
    )
    extraction = _make_extraction(occurrences=occs)
    result = score_citations(
        case=case,
        truth=truth,
        extraction=extraction,
        links={0: "f1", 1: "f1"},
        success=True,
    )
    # Exactly one pending reason (consistent punctuation).
    assert len(result.pending_reasons) == 1
    assert "manual_review flag: pending" in result.pending_reasons[0]
    # Two pending occurrences, one pending pair (deduplicated by finding+id).
    assert result.pending_occurrences == 2
    assert result.pending_pairs == 1
    # Two audit decisions, both pending.
    assert len(result.decisions) == 2
    assert all(d.decision == "pending" for d in result.decisions)
    # No automatic credit.
    assert result.correct_pairs == 0
    assert result.correctness is None
    assert result.correct_findings == 0
    assert result.coverage == 0.0
    assert result.pending is True
    assert result.provisional is True


# ---------------------------------------------------------------------------
# Regression: malformed links with attempt_score raise CitationScoringError
# ---------------------------------------------------------------------------


def test_malformed_links_list_of_single_tuples_with_attempt_score():
    """links=[(0,)] raises CitationScoringError, not IndexError."""
    from evaluation.scoring import AttemptScore

    case = _make_case(evidence_ids=("ev-1",))
    finding = _make_finding(
        fid="f1",
        supporting=("ev-1",),
        citation_required=True,
    )
    truth = _make_truth(findings=(finding,))
    occs = (
        _make_occurrence(raw="[ev-1]", parsed_id="ev-1", status="recognised"),
    )
    extraction = _make_extraction(occurrences=occs)
    attempt = AttemptScore(
        case_id="case-1",
        repetition=0,
        success=True,
        tp=1,
        fp=0,
        fn=0,
        matched_ids=("f1",),
        unmatched_ids=(),
        unsupported_claims=(),
        review_reasons=(),
        pending=False,
    )
    with pytest.raises(CitationScoringError, match="must be a \\(index, finding_id\\) pair"):
        score_citations(
            case=case,
            truth=truth,
            extraction=extraction,
            links=[(0,)],
            success=True,
            attempt_score=attempt,
        )


def test_malformed_links_dict_with_empty_list_value_with_attempt_score():
    """links={0: []} raises CitationScoringError, not TypeError."""
    from evaluation.scoring import AttemptScore

    case = _make_case(evidence_ids=("ev-1",))
    finding = _make_finding(
        fid="f1",
        supporting=("ev-1",),
        citation_required=True,
    )
    truth = _make_truth(findings=(finding,))
    occs = (
        _make_occurrence(raw="[ev-1]", parsed_id="ev-1", status="recognised"),
    )
    extraction = _make_extraction(occurrences=occs)
    attempt = AttemptScore(
        case_id="case-1",
        repetition=0,
        success=True,
        tp=1,
        fp=0,
        fn=0,
        matched_ids=("f1",),
        unmatched_ids=(),
        unsupported_claims=(),
        review_reasons=(),
        pending=False,
    )
    with pytest.raises(CitationScoringError, match="must be a non-blank string"):
        score_citations(
            case=case,
            truth=truth,
            extraction=extraction,
            links={0: []},
            success=True,
            attempt_score=attempt,
        )
