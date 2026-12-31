"""Offline synthetic tests for Phase 5d.1 deterministic finding scoring.

All data is synthetic; no network, no JSON loading, no real data.
The Appendix D example uses hand-calculated expected values that are
independent of the scorer implementation.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from evaluation.dataset_loader import Finding, GroundTruth
from evaluation.scoring import (
    AttemptInput,
    CaseScore,
    OverallScore,
    ScoringError,
    aggregate_case,
    overall_micro_scores,
    score_attempt,
)


# ---------------------------------------------------------------------------
# Synthetic ground truth helpers
# ---------------------------------------------------------------------------

def _finding(
    fid: str,
    canonical: str,
    aliases: tuple[str, ...] = (),
    manual_review: bool = False,
) -> Finding:
    return Finding(
        id=fid,
        canonical_text=canonical,
        accepted_aliases=aliases,
        supporting_evidence_ids=(),
        citation_required=False,
        manual_review=manual_review,
    )


def _truth(case_id: str, findings: tuple[Finding, ...], action: str = "investigate") -> GroundTruth:
    return GroundTruth(
        case_id=case_id,
        expected_action=action,
        justification=f"synthetic justification for {case_id}",
        findings=findings,
    )


# ---------------------------------------------------------------------------
# Appendix D: hand-calculated example (independent expected values)
# ---------------------------------------------------------------------------
#
# Case 1 expects A, B, C.
#   Reports: A twice, an accepted alias for A, B, and one confirmed
#   unsupported finding X twice.
#   TP=2 (A, B)  FP=1 (X)  FN=1 (C)
#
# Case 2 is benign with no expected findings and one false alarm.
#   TP=0  FP=1  FN=0
#
# Case 3 failed with one expected finding.
#   TP=0  FP=0  FN=1
#
# Combined: TP=2  FP=2  FN=2
#   precision = 2/4 = 0.5
#   recall    = 2/4 = 0.5
#   F1        = 4/8 = 0.5
#
# Asymmetric example: TP=2  FP=1  FN=2
#   precision = 2/3
#   recall    = 2/4 = 1/2
#   F1        = 4/7

def test_appendix_d_combined() -> None:
    # Case 1: expects A, B, C
    truth1 = _truth(
        "case1",
        (
            _finding("A", "finding a"),
            _finding("B", "finding b"),
            _finding("C", "finding c"),
        ),
    )
    attempt1 = AttemptInput(
        case_id="case1",
        repetition=1,
        success=True,
        asserted=("finding a", "finding a", "alias for a", "finding b"),
        unsupported=("finding x", "finding x"),
    )
    # Give A an accepted alias so "alias for a" matches A.
    truth1 = _truth(
        "case1",
        (
            _finding("A", "finding a", aliases=("alias for a",)),
            _finding("B", "finding b"),
            _finding("C", "finding c"),
        ),
    )
    s1 = score_attempt(attempt1, truth1)
    assert s1.tp == 2
    assert s1.fp == 1
    assert s1.fn == 1
    assert s1.matched_ids == ("A", "B")
    assert s1.unsupported_claims == ("finding x",)
    assert not s1.pending

    # Case 2: benign, no expected findings, one false alarm
    truth2 = _truth("case2", (), action="benign")
    attempt2 = AttemptInput(
        case_id="case2",
        repetition=1,
        success=True,
        asserted=("false alarm",),
    )
    s2 = score_attempt(attempt2, truth2)
    assert s2.tp == 0
    assert s2.fp == 0  # "false alarm" is unrecognised -> review, not FP
    assert s2.fn == 0
    # Unrecognised claim goes to review, not auto-counted as FP.
    assert s2.pending
    assert any("unrecognised" in r for r in s2.review_reasons)

    # Case 3: failed, one expected finding
    truth3 = _truth("case3", (_finding("D", "finding d"),))
    attempt3 = AttemptInput(
        case_id="case3",
        repetition=1,
        success=False,
    )
    s3 = score_attempt(attempt3, truth3)
    assert s3.tp == 0
    assert s3.fp == 0
    assert s3.fn == 1
    assert not s3.pending
    assert s3.success is False

    # Combined: TP=2, FP=1, FN=2 (case2 has 0 FP because unrecognised -> review)
    # The spec says combined TP=2 FP=2 FN=2. Case 2's false alarm must be
    # an *unsupported* claim to count as FP.
    attempt2b = AttemptInput(
        case_id="case2",
        repetition=1,
        success=True,
        unsupported=("false alarm",),
    )
    s2b = score_attempt(attempt2b, truth2)
    assert s2b.tp == 0
    assert s2b.fp == 1
    assert s2b.fn == 0
    assert not s2b.pending

    cs1 = aggregate_case("case1", {1: attempt1}, truth1)
    cs2 = aggregate_case("case2", {1: attempt2b}, truth2)
    cs3 = aggregate_case("case3", {1: attempt3}, truth3)

    overall = overall_micro_scores({"case1": cs1, "case2": cs2, "case3": cs3})
    assert overall.tp == 2
    assert overall.fp == 2
    assert overall.fn == 2
    assert overall.precision == 0.5
    assert overall.recall == 0.5
    assert overall.f1 == 0.5
    # Failure alone does not make the overall score pending.
    assert not overall.pending


def test_appendix_d_asymmetric() -> None:
    """TP=2, FP=1, FN=2 -> precision=2/3, recall=1/2, F1=4/7."""
    truth = _truth(
        "asym",
        (
            _finding("A", "finding a"),
            _finding("B", "finding b"),
            _finding("C", "finding c"),
            _finding("D", "finding d"),
        ),
    )
    # Match A and B (TP=2), one unsupported (FP=1), miss C and D (FN=2)
    attempt = AttemptInput(
        case_id="asym",
        repetition=1,
        success=True,
        asserted=("finding a", "finding b"),
        unsupported=("finding x",),
    )
    s = score_attempt(attempt, truth)
    assert s.tp == 2
    assert s.fp == 1
    assert s.fn == 2

    cs = aggregate_case("asym", {1: attempt}, truth)
    overall = overall_micro_scores({"asym": cs})
    assert overall.tp == 2
    assert overall.fp == 1
    assert overall.fn == 2
    assert overall.precision == pytest.approx(2 / 3)
    assert overall.recall == pytest.approx(1 / 2)
    assert overall.f1 == pytest.approx(4 / 7)
    assert not overall.pending


# ---------------------------------------------------------------------------
# Matching rules
# ---------------------------------------------------------------------------

def test_exact_canonical_match() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True, asserted=("finding a",))
    s = score_attempt(attempt, truth)
    assert s.tp == 1
    assert s.matched_ids == ("A",)


def test_exact_alias_match() -> None:
    truth = _truth("c", (_finding("A", "finding a", aliases=("alias a",)),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True, asserted=("alias a",))
    s = score_attempt(attempt, truth)
    assert s.tp == 1
    assert s.matched_ids == ("A",)


def test_normalisation_case_and_whitespace() -> None:
    truth = _truth("c", (_finding("A", "Finding  A"),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True, asserted=("finding   a",))
    s = score_attempt(attempt, truth)
    assert s.tp == 1


def test_no_substring_match() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True, asserted=("finding",))
    s = score_attempt(attempt, truth)
    assert s.tp == 0
    assert s.pending  # unrecognised -> review


def test_no_fuzzy_match() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True, asserted=("finding b",))
    s = score_attempt(attempt, truth)
    assert s.tp == 0
    assert s.pending


def test_dedup_equivalent_claims_by_matched_id() -> None:
    truth = _truth(
        "c",
        (_finding("A", "finding a", aliases=("alias a",)), _finding("B", "finding b")),
    )
    # "finding a" and "alias a" both match A; only one TP for A.
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("finding a", "alias a", "finding b"),
    )
    s = score_attempt(attempt, truth)
    assert s.tp == 2  # A and B
    assert s.matched_ids == ("A", "B")


def test_dedup_unsupported_by_normalised_text() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        unsupported=("finding x", "Finding   X"),
    )
    s = score_attempt(attempt, truth)
    assert s.fp == 1
    assert s.unsupported_claims == ("finding x",)


def test_ambiguous_match_flagged_for_review() -> None:
    # Two findings share a normalised alias -> ambiguous.
    truth = _truth(
        "c",
        (
            _finding("A", "finding a", aliases=("shared",)),
            _finding("B", "finding b", aliases=("shared",)),
        ),
    )
    attempt = AttemptInput(case_id="c", repetition=1, success=True, asserted=("shared",))
    s = score_attempt(attempt, truth)
    assert s.tp == 0
    assert s.pending
    assert any("ambiguous" in r for r in s.review_reasons)


def test_canonical_alias_collision_flagged() -> None:
    # A's canonical equals B's alias -> ambiguous.
    truth = _truth(
        "c",
        (
            _finding("A", "finding a"),
            _finding("B", "finding b", aliases=("finding a",)),
        ),
    )
    attempt = AttemptInput(case_id="c", repetition=1, success=True, asserted=("finding a",))
    s = score_attempt(attempt, truth)
    assert s.tp == 0
    assert s.pending
    assert any("ambiguous" in r for r in s.review_reasons)


# ---------------------------------------------------------------------------
# Manual review and unresolved claims
# ---------------------------------------------------------------------------

def test_manual_review_flag_honoured() -> None:
    truth = _truth("c", (_finding("A", "finding a", manual_review=True),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True, asserted=("finding a",))
    s = score_attempt(attempt, truth)
    assert s.tp == 1
    assert s.pending
    assert any("manual_review" in r for r in s.review_reasons)


def test_unresolved_claims_flagged() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("finding a",),
        unresolved=("maybe something",),
    )
    s = score_attempt(attempt, truth)
    assert s.tp == 1
    assert s.pending
    assert any("unresolved" in r for r in s.review_reasons)


def test_pending_withholds_final_metrics() -> None:
    truth = _truth("c", (_finding("A", "finding a", manual_review=True),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True, asserted=("finding a",))
    cs = aggregate_case("c", {1: attempt}, truth)
    overall = overall_micro_scores({"c": cs})
    assert overall.pending
    assert overall.precision is None
    assert overall.recall is None
    assert overall.f1 is None


# ---------------------------------------------------------------------------
# Failed attempts
# ---------------------------------------------------------------------------

def test_failed_attempt_counts_all_expected_as_fn() -> None:
    truth = _truth("c", (_finding("A", "finding a"), _finding("B", "finding b")))
    attempt = AttemptInput(case_id="c", repetition=1, success=False)
    s = score_attempt(attempt, truth)
    assert s.tp == 0
    assert s.fp == 0
    assert s.fn == 2
    assert s.matched_ids == ()
    assert s.unmatched_ids == ("A", "B")
    assert s.unsupported_claims == ()
    assert s.review_reasons == ()
    # Failure alone does not make the score pending.
    assert not s.pending


def test_failed_attempt_rejects_predictions() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=False,
        asserted=("finding a",),
        unsupported=("finding x",),
    )
    with pytest.raises(ScoringError, match="failed attempt must not contain any claims"):
        score_attempt(attempt, truth)


# ---------------------------------------------------------------------------
# Benign / insufficient evidence
# ---------------------------------------------------------------------------

def test_benign_empty_findings_no_tp_for_abstain() -> None:
    truth = _truth("c", (), action="benign")
    attempt = AttemptInput(case_id="c", repetition=1, success=True)
    s = score_attempt(attempt, truth)
    assert s.tp == 0
    assert s.fp == 0
    assert s.fn == 0
    assert not s.pending


def test_benign_false_alarm_is_fp() -> None:
    truth = _truth("c", (), action="benign")
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        unsupported=("false alarm",),
    )
    s = score_attempt(attempt, truth)
    assert s.tp == 0
    assert s.fp == 1
    assert s.fn == 0


def test_empty_successful_answer_distinguishable_from_failure() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    success_attempt = AttemptInput(case_id="c", repetition=1, success=True)
    fail_attempt = AttemptInput(case_id="c", repetition=1, success=False)
    s_success = score_attempt(success_attempt, truth)
    s_fail = score_attempt(fail_attempt, truth)
    # Both have TP=0, FN=1. Neither is pending (failure alone is not pending).
    # They are distinguished by the success flag.
    assert s_success.tp == 0 and s_success.fn == 1 and not s_success.pending
    assert s_fail.tp == 0 and s_fail.fn == 1 and not s_fail.pending
    assert s_success.success is True
    assert s_fail.success is False


# ---------------------------------------------------------------------------
# Repetitions
# ---------------------------------------------------------------------------

def test_repetitions_kept_distinct() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(case_id="c", repetition=1, success=True, asserted=("finding a",))
    a2 = AttemptInput(case_id="c", repetition=2, success=True, asserted=("finding a",))
    cs = aggregate_case("c", {1: a1, 2: a2}, truth)
    assert cs.repetitions == 2
    assert cs.tp == 2  # one TP per repetition
    assert cs.fn == 0


def test_repeated_case_with_mixed_results() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(case_id="c", repetition=1, success=True, asserted=("finding a",))
    a2 = AttemptInput(case_id="c", repetition=2, success=False)
    cs = aggregate_case("c", {1: a1, 2: a2}, truth)
    assert cs.tp == 1
    assert cs.fn == 1
    # Failure alone does not make the case pending.
    assert not cs.pending


# ---------------------------------------------------------------------------
# Zero denominators
# ---------------------------------------------------------------------------

def test_zero_denominator_precision_none() -> None:
    # TP=0, FP=0 -> precision undefined
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True)
    cs = aggregate_case("c", {1: attempt}, truth)
    overall = overall_micro_scores({"c": cs})
    assert overall.precision is None  # 0/0
    assert overall.recall == 0.0  # 0/1 defined
    assert overall.f1 == 0.0  # 0/2 defined


def test_zero_denominator_recall_none() -> None:
    # TP=0, FN=0 -> recall undefined (benign case with no findings)
    truth = _truth("c", (), action="benign")
    attempt = AttemptInput(case_id="c", repetition=1, success=True)
    cs = aggregate_case("c", {1: attempt}, truth)
    overall = overall_micro_scores({"c": cs})
    assert overall.precision is None  # 0/0
    assert overall.recall is None  # 0/0
    assert overall.f1 is None  # 0/0


def test_zero_retained_when_defined() -> None:
    # TP=0, FP=1, FN=1 -> precision=0, recall=0, F1=0
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        unsupported=("finding x",),
    )
    cs = aggregate_case("c", {1: attempt}, truth)
    overall = overall_micro_scores({"c": cs})
    assert overall.precision == 0.0
    assert overall.recall == 0.0
    assert overall.f1 == 0.0


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_reject_duplicate_repetition() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(case_id="c", repetition=1, success=True)
    a2 = AttemptInput(case_id="c", repetition=1, success=True)
    # A sequence of (repetition, attempt) pairs exposes the duplicate.
    with pytest.raises(ScoringError, match="duplicate repetition"):
        aggregate_case("c", [(1, a1), (1, a2)], truth)


def test_reject_duplicate_repetition_in_mapping() -> None:
    """Duplicate keys in a Mapping are silently overwritten; the sequence
    form is the only way to expose them. This test documents that a
    Mapping with a single key is valid (no duplicate)."""
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(case_id="c", repetition=1, success=True)
    # A Mapping with one key is fine.
    cs = aggregate_case("c", {1: a1}, truth)
    assert cs.repetitions == 1


def test_reject_mismatched_case_id() -> None:
    truth = _truth("c1", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c2", repetition=1, success=True)
    with pytest.raises(ScoringError, match="case id mismatch"):
        score_attempt(attempt, truth)


def test_reject_boolean_repetition() -> None:
    with pytest.raises(ScoringError, match="repetition"):
        AttemptInput(case_id="c", repetition=True, success=True)


def test_reject_zero_repetition() -> None:
    with pytest.raises(ScoringError, match="repetition"):
        AttemptInput(case_id="c", repetition=0, success=True)


def test_reject_negative_repetition() -> None:
    with pytest.raises(ScoringError, match="repetition"):
        AttemptInput(case_id="c", repetition=-1, success=True)


def test_reject_float_repetition() -> None:
    with pytest.raises(ScoringError, match="repetition"):
        AttemptInput(case_id="c", repetition=1.0, success=True)


def test_reject_blank_claim() -> None:
    with pytest.raises(ScoringError, match="non-blank"):
        AttemptInput(case_id="c", repetition=1, success=True, asserted=("   ",))


def test_reject_non_string_claim() -> None:
    with pytest.raises(ScoringError, match="non-blank"):
        AttemptInput(case_id="c", repetition=1, success=True, asserted=(123,))  # type: ignore[arg-type]


def test_reject_blank_case_id() -> None:
    with pytest.raises(ScoringError, match="case_id"):
        AttemptInput(case_id="  ", repetition=1, success=True)


def test_reject_non_bool_success() -> None:
    with pytest.raises(ScoringError, match="success"):
        AttemptInput(case_id="c", repetition=1, success=1)  # type: ignore[arg-type]


def test_reject_empty_attempts() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    with pytest.raises(ScoringError, match="at least one attempt"):
        aggregate_case("c", {}, truth)


def test_reject_empty_case_scores() -> None:
    with pytest.raises(ScoringError, match="at least one case"):
        overall_micro_scores({})


def test_reject_duplicate_case_id_in_overall() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True)
    cs = aggregate_case("c", {1: attempt}, truth)
    # A dict collapses duplicate keys; use a sequence of pairs to expose them.
    with pytest.raises(ScoringError, match="duplicate case id"):
        overall_micro_scores([("c", cs), ("c", cs)])


def test_reject_mismatched_case_key_in_overall() -> None:
    truth = _truth("c1", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c1", repetition=1, success=True)
    cs = aggregate_case("c1", {1: attempt}, truth)
    with pytest.raises(ScoringError, match="case id mismatch"):
        overall_micro_scores({"c2": cs})


# ---------------------------------------------------------------------------
# Determinism and immutability
# ---------------------------------------------------------------------------

def test_deterministic_output() -> None:
    truth = _truth(
        "c",
        (
            _finding("A", "finding a", aliases=("alias a",)),
            _finding("B", "finding b"),
        ),
    )
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("finding a", "alias a", "finding b"),
        unsupported=("finding x", "Finding   X"),
    )
    s1 = score_attempt(attempt, truth)
    s2 = score_attempt(attempt, truth)
    assert s1 == s2


def test_inputs_not_mutated() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    asserted = ["finding a"]
    unsupported = ["finding x"]
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=tuple(asserted),
        unsupported=tuple(unsupported),
    )
    score_attempt(attempt, truth)
    assert asserted == ["finding a"]
    assert unsupported == ["finding x"]
    assert attempt.asserted == ("finding a",)
    assert attempt.unsupported == ("finding x",)


def test_frozen_dataclasses() -> None:
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True)
    s = score_attempt(attempt, truth)
    with pytest.raises(Exception):
        s.tp = 99  # type: ignore[misc]
    with pytest.raises(Exception):
        attempt.case_id = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------

def test_audit_trail_fields() -> None:
    truth = _truth(
        "c",
        (
            _finding("A", "finding a", aliases=("alias a",)),
            _finding("B", "finding b"),
            _finding("C", "finding c"),
        ),
    )
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("finding a", "alias a", "finding b", "unknown claim"),
        unsupported=("finding x",),
        unresolved=("maybe",),
    )
    s = score_attempt(attempt, truth)
    assert s.matched_ids == ("A", "B")
    # unmatched_ids contains missed expected finding ids in GT order.
    assert s.unmatched_ids == ("C",)
    assert s.unsupported_claims == ("finding x",)
    # Unrecognised claim is in review_reasons, not unmatched_ids.
    assert any("unrecognised" in r for r in s.review_reasons)
    assert any("unresolved" in r for r in s.review_reasons)
    assert s.pending


# ---------------------------------------------------------------------------
# Regression tests (Phase 5d.1 fixes)
# ---------------------------------------------------------------------------

def test_failed_attempt_not_pending() -> None:
    """Failure alone must not make the score pending."""
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c", repetition=1, success=False)
    s = score_attempt(attempt, truth)
    assert not s.pending
    assert s.fn == 1
    assert s.unmatched_ids == ("A",)


def test_failed_attempt_with_unresolved_not_pending() -> None:
    """A failed attempt with unresolved claims still raises (claims rejected)."""
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=False,
        unresolved=("maybe",),
    )
    with pytest.raises(ScoringError, match="failed attempt must not contain any claims"):
        score_attempt(attempt, truth)


def test_cross_group_claim_rejected() -> None:
    """Same normalised claim in asserted and unsupported -> ScoringError."""
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("finding a",),
        unsupported=("finding a",),
    )
    with pytest.raises(ScoringError, match="appears in both"):
        score_attempt(attempt, truth)


def test_cross_group_claim_rejected_unresolved() -> None:
    """Same normalised claim in asserted and unresolved -> ScoringError."""
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("finding a",),
        unresolved=("finding a",),
    )
    with pytest.raises(ScoringError, match="appears in both"):
        score_attempt(attempt, truth)


def test_cross_group_claim_rejected_unsupported_unresolved() -> None:
    """Same normalised claim in unsupported and unresolved -> ScoringError."""
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        unsupported=("finding x",),
        unresolved=("finding x",),
    )
    with pytest.raises(ScoringError, match="appears in both"):
        score_attempt(attempt, truth)


def test_case_score_has_metrics() -> None:
    """CaseScore exposes precision, recall, F1 with same rules as overall."""
    truth = _truth("c", (_finding("A", "finding a"), _finding("B", "finding b")))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("finding a",),
        unsupported=("finding x",),
    )
    cs = aggregate_case("c", {1: attempt}, truth)
    # TP=1, FP=1, FN=1
    assert cs.tp == 1
    assert cs.fp == 1
    assert cs.fn == 1
    assert cs.precision == 0.5
    assert cs.recall == 0.5
    assert cs.f1 == 0.5


def test_case_score_zero_denominator() -> None:
    """CaseScore with TP=0, FP=0 -> precision None, recall 0.0, F1 0.0."""
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True)
    cs = aggregate_case("c", {1: attempt}, truth)
    assert cs.precision is None  # 0/0
    assert cs.recall == 0.0  # 0/1
    assert cs.f1 == 0.0  # 0/2


def test_case_score_benign_zero_denominator() -> None:
    """Benign case: TP=0, FP=0, FN=0 -> all metrics None."""
    truth = _truth("c", (), action="benign")
    attempt = AttemptInput(case_id="c", repetition=1, success=True)
    cs = aggregate_case("c", {1: attempt}, truth)
    assert cs.precision is None
    assert cs.recall is None
    assert cs.f1 is None


def test_sequence_of_pairs_accepted() -> None:
    """aggregate_case accepts a sequence of (repetition, attempt) pairs."""
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(case_id="c", repetition=1, success=True, asserted=("finding a",))
    a2 = AttemptInput(case_id="c", repetition=2, success=True, asserted=("finding a",))
    cs = aggregate_case("c", [(1, a1), (2, a2)], truth)
    assert cs.repetitions == 2
    assert cs.tp == 2


def test_sequence_of_pairs_rejects_duplicate() -> None:
    """Sequence form rejects duplicate repetitions before dict conversion."""
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(case_id="c", repetition=1, success=True)
    a2 = AttemptInput(case_id="c", repetition=1, success=True)
    with pytest.raises(ScoringError, match="duplicate repetition"):
        aggregate_case("c", [(1, a1), (1, a2)], truth)


def test_reject_float_repetition_in_sequence() -> None:
    """1.0 is rejected even though it compares equal to 1."""
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(case_id="c", repetition=1, success=True)
    with pytest.raises(ScoringError, match="repetition"):
        aggregate_case("c", [(1.0, a1)], truth)


def test_reject_bool_repetition_in_sequence() -> None:
    """True is rejected even though it compares equal to 1."""
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(case_id="c", repetition=1, success=True)
    with pytest.raises(ScoringError, match="repetition"):
        aggregate_case("c", [(True, a1)], truth)


def test_unmatched_ids_in_gt_order() -> None:
    """unmatched_ids lists missed finding ids in ground truth order."""
    truth = _truth(
        "c",
        (
            _finding("A", "finding a"),
            _finding("B", "finding b"),
            _finding("C", "finding c"),
        ),
    )
    # Match A and C, miss B.
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("finding a", "finding c"),
    )
    s = score_attempt(attempt, truth)
    assert s.matched_ids == ("A", "C")
    assert s.unmatched_ids == ("B",)
    assert s.fn == 1


def test_appendix_d_failure_not_pending() -> None:
    """Appendix D: case 3 failed -> not pending, overall not pending."""
    truth1 = _truth(
        "case1",
        (
            _finding("A", "finding a", aliases=("alias a",)),
            _finding("B", "finding b"),
            _finding("C", "finding c"),
        ),
    )
    a1 = AttemptInput(
        case_id="case1", repetition=1, success=True,
        asserted=("finding a", "finding a", "alias a", "finding b"),
        unsupported=("finding x", "finding x"),
    )
    cs1 = aggregate_case("case1", {1: a1}, truth1)
    assert cs1.tp == 2
    assert cs1.fp == 1
    assert cs1.fn == 1
    assert not cs1.pending

    truth2 = _truth("case2", (), action="benign")
    a2 = AttemptInput(
        case_id="case2", repetition=1, success=True,
        unsupported=("false alarm",),
    )
    cs2 = aggregate_case("case2", {1: a2}, truth2)
    assert cs2.tp == 0
    assert cs2.fp == 1
    assert cs2.fn == 0
    assert not cs2.pending

    truth3 = _truth("case3", (_finding("D", "finding d"),))
    a3 = AttemptInput(case_id="case3", repetition=1, success=False)
    cs3 = aggregate_case("case3", {1: a3}, truth3)
    assert cs3.tp == 0
    assert cs3.fp == 0
    assert cs3.fn == 1
    assert not cs3.pending

    overall = overall_micro_scores({"case1": cs1, "case2": cs2, "case3": cs3})
    assert overall.tp == 2
    assert overall.fp == 2
    assert overall.fn == 2
    assert overall.precision == 0.5
    assert overall.recall == 0.5
    assert overall.f1 == 0.5
    assert not overall.pending


# ---------------------------------------------------------------------------
# Regression tests (Phase 5d.1 round 2 fixes)
# ---------------------------------------------------------------------------

def test_reject_invalid_mapping_key_bool() -> None:
    """True as a repetition key is rejected even though it equals 1."""
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(case_id="c", repetition=1, success=True)
    with pytest.raises(ScoringError, match="repetition"):
        aggregate_case("c", {True: a1}, truth)


def test_reject_invalid_mapping_key_float() -> None:
    """1.0 as a repetition key is rejected even though it equals 1."""
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(case_id="c", repetition=1, success=True)
    with pytest.raises(ScoringError, match="repetition"):
        aggregate_case("c", {1.0: a1}, truth)


def test_reject_invalid_mapping_key_zero() -> None:
    """0 as a repetition key is rejected."""
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(case_id="c", repetition=1, success=True)
    with pytest.raises(ScoringError, match="repetition"):
        aggregate_case("c", {0: a1}, truth)


def test_reject_invalid_mapping_key_negative() -> None:
    """-1 as a repetition key is rejected."""
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(case_id="c", repetition=1, success=True)
    with pytest.raises(ScoringError, match="repetition"):
        aggregate_case("c", {-1: a1}, truth)


def test_valid_case_pairs_sequence() -> None:
    """overall_micro_scores accepts a sequence of (case_id, CaseScore) pairs."""
    truth1 = _truth("c1", (_finding("A", "finding a"),))
    truth2 = _truth("c2", (_finding("B", "finding b"),))
    a1 = AttemptInput(case_id="c1", repetition=1, success=True, asserted=("finding a",))
    a2 = AttemptInput(case_id="c2", repetition=1, success=True, asserted=("finding b",))
    cs1 = aggregate_case("c1", {1: a1}, truth1)
    cs2 = aggregate_case("c2", {1: a2}, truth2)
    overall = overall_micro_scores([("c1", cs1), ("c2", cs2)])
    assert overall.tp == 2
    assert overall.fn == 0
    assert overall.precision == 1.0
    assert overall.recall == 1.0
    assert overall.f1 == 1.0


def test_duplicate_case_pairs_rejected() -> None:
    """Sequence form rejects duplicate case ids before dict conversion."""
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True)
    cs = aggregate_case("c", {1: attempt}, truth)
    with pytest.raises(ScoringError, match="duplicate case id"):
        overall_micro_scores([("c", cs), ("c", cs)])


def test_repeated_claims_within_group_allowed() -> None:
    """Repeated claims within the same group are deduplicated, not rejected."""
    truth = _truth("c", (_finding("A", "finding a"),))
    # "finding a" appears twice in asserted -> one TP, no error.
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("finding a", "finding a"),
    )
    s = score_attempt(attempt, truth)
    assert s.tp == 1
    assert s.matched_ids == ("A",)


def test_repeated_unsupported_claims_within_group_allowed() -> None:
    """Repeated unsupported claims are deduplicated by normalised text."""
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        unsupported=("finding x", "Finding   X"),
    )
    s = score_attempt(attempt, truth)
    assert s.fp == 1
    assert s.unsupported_claims == ("finding x",)


def test_pending_case_metrics_withheld() -> None:
    """A pending case has all three metrics as None."""
    truth = _truth("c", (_finding("A", "finding a", manual_review=True),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True, asserted=("finding a",))
    cs = aggregate_case("c", {1: attempt}, truth)
    assert cs.pending
    assert cs.precision is None
    assert cs.recall is None
    assert cs.f1 is None


def test_pending_overall_metrics_withheld() -> None:
    """A pending overall score has all three metrics as None."""
    truth = _truth("c", (_finding("A", "finding a", manual_review=True),))
    attempt = AttemptInput(case_id="c", repetition=1, success=True, asserted=("finding a",))
    cs = aggregate_case("c", {1: attempt}, truth)
    overall = overall_micro_scores({"c": cs})
    assert overall.pending
    assert overall.precision is None
    assert overall.recall is None
    assert overall.f1 is None


def test_ambiguous_match_reason_is_complete_string() -> None:
    """Each ambiguous match reason is one complete string in a tuple."""
    truth = _truth(
        "c",
        (
            _finding("A", "finding a", aliases=("shared",)),
            _finding("B", "finding b", aliases=("shared",)),
        ),
    )
    attempt = AttemptInput(case_id="c", repetition=1, success=True, asserted=("shared",))
    s = score_attempt(attempt, truth)
    assert s.pending
    # Exactly one review reason for the ambiguous claim.
    ambiguous_reasons = [r for r in s.review_reasons if "ambiguous" in r]
    assert len(ambiguous_reasons) == 1
    assert "shared" in ambiguous_reasons[0]
    assert "A" in ambiguous_reasons[0]
    assert "B" in ambiguous_reasons[0]


def test_cross_group_claim_repeated_within_group_not_rejected() -> None:
    """Same claim repeated within one group is fine; cross-group is rejected."""
    truth = _truth("c", (_finding("A", "finding a"),))
    # "finding a" twice in asserted -> OK (deduplicated).
    attempt_ok = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("finding a", "finding a"),
    )
    s = score_attempt(attempt_ok, truth)
    assert s.tp == 1

    # "finding a" in both asserted and unsupported -> ScoringError.
    attempt_bad = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("finding a",),
        unsupported=("finding a",),
    )
    with pytest.raises(ScoringError, match="appears in both"):
        score_attempt(attempt_bad, truth)


def test_overall_case_id_mismatch_mapping() -> None:
    """Mapping form: key must match CaseScore.case_id."""
    truth = _truth("c1", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c1", repetition=1, success=True, asserted=("finding a",))
    cs = aggregate_case("c1", {1: attempt}, truth)
    with pytest.raises(ScoringError, match="case id mismatch"):
        overall_micro_scores({"c2": cs})


def test_overall_case_id_mismatch_sequence() -> None:
    """Sequence form: key must match CaseScore.case_id."""
    truth = _truth("c1", (_finding("A", "finding a"),))
    attempt = AttemptInput(case_id="c1", repetition=1, success=True, asserted=("finding a",))
    cs = aggregate_case("c1", {1: attempt}, truth)
    with pytest.raises(ScoringError, match="case id mismatch"):
        overall_micro_scores([("c2", cs)])


def test_repeated_unresolved_claims_deduplicated() -> None:
    """Repeated unresolved claims with different spacing/case produce one reason."""
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        unresolved=("some  paraphrase", "Some   Paraphrase", "some paraphrase"),
    )
    s = score_attempt(attempt, truth)
    unresolved_reasons = [r for r in s.review_reasons if "unresolved" in r]
    assert len(unresolved_reasons) == 1
    # First wording preserved.
    assert "some  paraphrase" in unresolved_reasons[0]


def test_repeated_unrecognised_claims_deduplicated() -> None:
    """Repeated unrecognised asserted claims produce one review reason."""
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("unknown  claim", "Unknown   Claim"),
    )
    s = score_attempt(attempt, truth)
    unrec_reasons = [r for r in s.review_reasons if "unrecognised" in r]
    assert len(unrec_reasons) == 1
    # First wording preserved.
    assert "unknown  claim" in unrec_reasons[0]


def test_repeated_ambiguous_claims_deduplicated() -> None:
    """Repeated ambiguous claims produce one review reason."""
    truth = _truth(
        "c",
        (
            _finding("A", "finding a", aliases=("shared",)),
            _finding("B", "finding b", aliases=("shared",)),
        ),
    )
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("shared", "Shared", "  shared  "),
    )
    s = score_attempt(attempt, truth)
    amb_reasons = [r for r in s.review_reasons if "ambiguous" in r]
    assert len(amb_reasons) == 1


def test_distinct_review_claims_all_visible() -> None:
    """Distinct unrecognised claims each produce their own reason."""
    truth = _truth("c", (_finding("A", "finding a"),))
    attempt = AttemptInput(
        case_id="c", repetition=1, success=True,
        asserted=("unknown one", "unknown two"),
    )
    s = score_attempt(attempt, truth)
    unrec_reasons = [r for r in s.review_reasons if "unrecognised" in r]
    assert len(unrec_reasons) == 2
    assert "unknown one" in unrec_reasons[0]
    assert "unknown two" in unrec_reasons[1]


def test_separate_repetitions_retain_own_review_reasons() -> None:
    """Each repetition keeps its own review reasons independently."""
    truth = _truth("c", (_finding("A", "finding a"),))
    a1 = AttemptInput(
        case_id="c", repetition=1, success=True,
        unresolved=("paraphrase one",),
    )
    a2 = AttemptInput(
        case_id="c", repetition=2, success=True,
        unresolved=("paraphrase two",),
    )
    cs = aggregate_case("c", {1: a1, 2: a2}, truth)
    assert cs.pending
    # Each attempt retains its own reason.
    assert any("paraphrase one" in r for r in cs.attempts[0].review_reasons)
    assert any("paraphrase two" in r for r in cs.attempts[1].review_reasons)
    # Repetition 1 does NOT have repetition 2's reason and vice versa.
    assert not any("paraphrase two" in r for r in cs.attempts[0].review_reasons)
    assert not any("paraphrase one" in r for r in cs.attempts[1].review_reasons)
