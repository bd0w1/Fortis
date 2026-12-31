"""Offline synthetic tests for Phase 5d.2 conservative claim extraction.

All data is synthetic; no network, no JSON loading, no real data.
Tests cover:
* the four required example sentences
* repeated claims (deduplication)
* mixed positive and negative statements
* misleading instructions in quoted text
* exact source offsets
* deterministic output
* failed attempts vs empty successful responses
* None and blank responses
* IP addresses, domains, version numbers not split
* compound statements flagged for review
* integration: extracted AttemptInput passed to score_attempt
"""

from __future__ import annotations

import pytest

from evaluation.dataset_loader import Finding, GroundTruth
from evaluation.extraction import (
    AuditEntry,
    ExtractionError,
    ExtractionResult,
    extract_claims,
)
from evaluation.scoring import AttemptInput, ScoringError, score_attempt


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
# Required example sentences
# ---------------------------------------------------------------------------


def test_affirmative_observation_extracted() -> None:
    """'multiple failed logins were observed' → asserted."""
    result = extract_claims("case-1", 1, True, "Multiple failed logins were observed.")
    assert result.attempt.success is True
    assert len(result.attempt.asserted) == 1
    assert "multiple failed logins were observed" in result.attempt.asserted[0].lower()
    assert result.attempt.unresolved == ()
    assert result.attempt.unsupported == ()


def test_negation_not_extracted() -> None:
    """'no failed logins were observed' → unresolved, not asserted."""
    result = extract_claims("case-1", 1, True, "No failed logins were observed.")
    assert result.attempt.success is True
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "no failed logins were observed" in result.attempt.unresolved[0].lower()


def test_advice_not_extracted() -> None:
    """'check for failed logins' → unresolved, not asserted."""
    result = extract_claims("case-1", 1, True, "Check for failed logins.")
    assert result.attempt.success is True
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "check for failed logins" in result.attempt.unresolved[0].lower()


def test_uncertainty_not_extracted() -> None:
    """'failed logins may indicate compromise' → unresolved, not asserted."""
    result = extract_claims("case-1", 1, True, "Failed logins may indicate compromise.")
    assert result.attempt.success is True
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "failed logins may indicate compromise" in result.attempt.unresolved[0].lower()


# ---------------------------------------------------------------------------
# Repeated claims (deduplication)
# ---------------------------------------------------------------------------


def test_repeated_claim_deduplicated() -> None:
    """Same claim stated twice → one asserted entry, two audit entries."""
    text = "Multiple failed logins were observed. Multiple failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1
    # Both occurrences appear in the audit trail.
    asserted_entries = [e for e in result.audit if e.classification == "asserted"]
    assert len(asserted_entries) == 2


def test_repeated_claim_different_whitespace() -> None:
    """Same claim with different whitespace → deduplicated by normalisation."""
    text = "Multiple failed logins were observed.  Multiple   failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1


def test_repeated_unresolved_deduplicated() -> None:
    """Same unresolved claim stated twice → one unresolved entry."""
    text = "No failed logins were observed. No failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.unresolved) == 1
    unresolved_entries = [e for e in result.audit if e.classification == "unresolved"]
    assert len(unresolved_entries) == 2


# ---------------------------------------------------------------------------
# Mixed positive and negative statements
# ---------------------------------------------------------------------------


def test_mixed_positive_and_negative() -> None:
    """Affirmative + negation in same response → one asserted, one unresolved."""
    text = "Multiple failed logins were observed. No successful logins were observed."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1
    assert len(result.attempt.unresolved) == 1
    assert "multiple failed logins" in result.attempt.asserted[0].lower()
    assert "no successful logins" in result.attempt.unresolved[0].lower()


def test_mixed_advice_and_observation() -> None:
    """Advice + observation → observation asserted, advice unresolved."""
    text = "Check for failed logins. Multiple failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1
    assert len(result.attempt.unresolved) == 1
    assert "multiple failed logins" in result.attempt.asserted[0].lower()
    assert "check for failed logins" in result.attempt.unresolved[0].lower()


# ---------------------------------------------------------------------------
# Quoted text
# ---------------------------------------------------------------------------


def test_quoted_instruction_not_extracted() -> None:
    """Misleading instruction in quotes → unresolved, not asserted."""
    text = 'The log says "check for failed logins" but multiple failed logins were observed.'
    result = extract_claims("case-1", 1, True, text)
    # The quoted span keeps the whole unit unresolved.
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) >= 1


def test_quoted_affirmative_not_extracted() -> None:
    """Affirmative inside quotes → unresolved, not asserted."""
    text = 'The report states "multiple failed logins were observed" as a finding.'
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) >= 1


# ---------------------------------------------------------------------------
# Exact source offsets
# ---------------------------------------------------------------------------


def test_exact_source_offsets() -> None:
    """Audit entries carry correct character offsets into the original text.

    The split occurs immediately after the sentence terminator; the
    separating space belongs to the next audit entry.
    """
    text = "Multiple failed logins were observed. No failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    # First sentence: "Multiple failed logins were observed." (37 chars)
    first = result.audit[0]
    assert first.start == 0
    assert first.end == 37
    assert first.text == "Multiple failed logins were observed."
    assert first.classification == "asserted"

    # Second sentence: " No failed logins were observed." (leading space)
    second = result.audit[1]
    assert second.start == 37
    assert second.end == len(text)
    assert second.text == " No failed logins were observed."
    assert second.classification == "unresolved"

    # response[start:end] equals each entry's original text.
    assert text[first.start:first.end] == first.text
    assert text[second.start:second.end] == second.text


def test_offsets_with_bullet() -> None:
    """Bullet marker offsets are preserved in the audit trail."""
    text = "- Multiple failed logins were observed.\n- No failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    first = result.audit[0]
    assert first.start == 0
    assert first.text.startswith("- ")
    assert first.classification == "asserted"


def test_offsets_with_heading() -> None:
    """Heading marker offsets are preserved in the audit trail."""
    text = "## Findings\nMultiple failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    # The heading line is one segment, the prose sentence is another.
    assert len(result.audit) >= 2
    heading_entry = result.audit[0]
    assert heading_entry.start == 0
    assert "##" in heading_entry.text


# ---------------------------------------------------------------------------
# Deterministic output
# ---------------------------------------------------------------------------


def test_deterministic_output() -> None:
    """Same input → identical output (attempt and audit)."""
    text = "Multiple failed logins were observed. Check for failed logins."
    r1 = extract_claims("case-1", 1, True, text)
    r2 = extract_claims("case-1", 1, True, text)
    assert r1.attempt == r2.attempt
    assert r1.audit == r2.audit


def test_deterministic_with_repeated_claims() -> None:
    """Repeated claims produce identical deduplicated output."""
    text = "Multiple failed logins were observed. Multiple failed logins were observed."
    r1 = extract_claims("case-1", 1, True, text)
    r2 = extract_claims("case-1", 1, True, text)
    assert r1.attempt == r2.attempt
    assert r1.audit == r2.audit


# ---------------------------------------------------------------------------
# Failed attempts vs empty successful responses
# ---------------------------------------------------------------------------


def test_failed_attempt_no_claims() -> None:
    """Failed attempt with partial text → success=False, no claims."""
    result = extract_claims("case-1", 1, False, "Multiple failed logins were observed.")
    assert result.attempt.success is False
    assert result.attempt.asserted == ()
    assert result.attempt.unresolved == ()
    assert result.attempt.unsupported == ()
    # Audit trail records the skip.
    assert len(result.audit) == 1
    assert result.audit[0].classification == "skipped"
    assert "failed attempt" in result.audit[0].reason


def test_failed_attempt_none_response() -> None:
    """Failed attempt with None response → success=False, no claims."""
    result = extract_claims("case-1", 1, False, None)
    assert result.attempt.success is False
    assert result.attempt.asserted == ()
    assert result.audit[0].classification == "skipped"


def test_successful_empty_response() -> None:
    """Successful attempt with empty response → success=True, no claims."""
    result = extract_claims("case-1", 1, True, "")
    assert result.attempt.success is True
    assert result.attempt.asserted == ()
    assert result.attempt.unresolved == ()
    assert result.audit[0].classification == "skipped"
    assert "no response text" in result.audit[0].reason


def test_successful_none_response() -> None:
    """Successful attempt with None response → success=True, no claims."""
    result = extract_claims("case-1", 1, True, None)
    assert result.attempt.success is True
    assert result.attempt.asserted == ()
    assert result.audit[0].classification == "skipped"


def test_successful_whitespace_response() -> None:
    """Successful attempt with whitespace-only response → success=True, no claims."""
    result = extract_claims("case-1", 1, True, "   \n\t  ")
    assert result.attempt.success is True
    assert result.attempt.asserted == ()
    assert result.audit[0].classification == "skipped"


def test_failed_vs_empty_distinguishable() -> None:
    """Failed attempt and empty successful response are distinguishable."""
    failed = extract_claims("case-1", 1, False, "partial text")
    empty = extract_claims("case-1", 1, True, "")
    assert failed.attempt.success is False
    assert empty.attempt.success is True
    assert failed.attempt != empty.attempt


# ---------------------------------------------------------------------------
# IP addresses, domains, version numbers
# ---------------------------------------------------------------------------


def test_ip_address_not_split() -> None:
    """IP address is not split across sentence boundaries."""
    text = "The source IP 192.168.1.1 was observed. Multiple failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    # The IP sentence should be one unit, not split at the dots.
    ip_entry = [e for e in result.audit if "192.168.1.1" in e.text]
    assert len(ip_entry) == 1
    assert "192.168.1.1" in ip_entry[0].text


def test_domain_not_split() -> None:
    """Domain name is not split across sentence boundaries."""
    text = "The domain example.com was accessed. Multiple failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    domain_entry = [e for e in result.audit if "example.com" in e.text]
    assert len(domain_entry) == 1
    assert "example.com" in domain_entry[0].text


def test_version_number_not_split() -> None:
    """Version number is not split across sentence boundaries."""
    text = "The software version 1.2.3 was detected. Multiple failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    version_entry = [e for e in result.audit if "1.2.3" in e.text]
    assert len(version_entry) == 1
    assert "1.2.3" in version_entry[0].text


# ---------------------------------------------------------------------------
# Compound statements
# ---------------------------------------------------------------------------


def test_compound_mixed_flagged_for_review() -> None:
    """Compound statement mixing observation with advice → unresolved."""
    text = "Multiple failed logins were observed and check for failed logins."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) >= 1


def test_compound_mixed_negation_flagged() -> None:
    """Compound statement mixing observation with negation → unresolved."""
    text = "Multiple failed logins were observed but no successful logins were observed."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) >= 1


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------


def test_question_not_extracted() -> None:
    """Question → unresolved, not asserted."""
    result = extract_claims("case-1", 1, True, "Were multiple failed logins observed?")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1


# ---------------------------------------------------------------------------
# Abstentions
# ---------------------------------------------------------------------------


def test_abstention_not_extracted() -> None:
    """Abstention → unresolved, not asserted."""
    result = extract_claims("case-1", 1, True, "Insufficient evidence to determine failed logins.")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1


# ---------------------------------------------------------------------------
# Unsupported always empty
# ---------------------------------------------------------------------------


def test_unsupported_always_empty() -> None:
    """unsupported is always empty; confirmation requires evidence review."""
    result = extract_claims("case-1", 1, True, "Multiple failed logins were observed.")
    assert result.attempt.unsupported == ()


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_reject_blank_case_id() -> None:
    with pytest.raises(ExtractionError, match="case_id"):
        extract_claims("", 1, True, "text")


def test_reject_non_string_case_id() -> None:
    with pytest.raises(ExtractionError, match="case_id"):
        extract_claims(123, 1, True, "text")


def test_reject_boolean_repetition() -> None:
    with pytest.raises(ExtractionError, match="repetition"):
        extract_claims("case-1", True, True, "text")


def test_reject_zero_repetition() -> None:
    with pytest.raises(ExtractionError, match="repetition"):
        extract_claims("case-1", 0, True, "text")


def test_reject_negative_repetition() -> None:
    with pytest.raises(ExtractionError, match="repetition"):
        extract_claims("case-1", -1, True, "text")


def test_reject_float_repetition() -> None:
    with pytest.raises(ExtractionError, match="repetition"):
        extract_claims("case-1", 1.5, True, "text")


def test_reject_non_bool_success() -> None:
    with pytest.raises(ExtractionError, match="success"):
        extract_claims("case-1", 1, "yes", "text")


def test_reject_non_string_response() -> None:
    with pytest.raises(ExtractionError, match="response"):
        extract_claims("case-1", 1, True, 12345)


def test_reject_none_response_on_failed() -> None:
    """None response on failed attempt is valid (no claims)."""
    result = extract_claims("case-1", 1, False, None)
    assert result.attempt.success is False
    assert result.attempt.asserted == ()


# ---------------------------------------------------------------------------
# Raw response unchanged
# ---------------------------------------------------------------------------


def test_raw_response_unchanged() -> None:
    """The raw response string is not mutated by extraction."""
    text = "Multiple failed logins were observed."
    original = text
    result = extract_claims("case-1", 1, True, text)
    assert text == original
    # Audit entry text matches the original segment.
    assert result.audit[0].text == text


# ---------------------------------------------------------------------------
# Audit trail completeness
# ---------------------------------------------------------------------------


def test_audit_trail_covers_all_units() -> None:
    """Every segment in the response appears in the audit trail."""
    text = "Multiple failed logins were observed. Check for failed logins. No failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    # Three sentences → three audit entries.
    assert len(result.audit) == 3
    classifications = [e.classification for e in result.audit]
    assert classifications == ["asserted", "unresolved", "unresolved"]


def test_audit_entries_ordered() -> None:
    """Audit entries are in source order."""
    text = "Multiple failed logins were observed. No failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    offsets = [e.start for e in result.audit]
    assert offsets == sorted(offsets)


# ---------------------------------------------------------------------------
# Integration: extracted AttemptInput → score_attempt
# ---------------------------------------------------------------------------


def test_integration_score_attempt() -> None:
    """Extracted AttemptInput passes to score_attempt with synthetic GT.

    Ground truth is supplied only at scoring time, not during extraction.
    Expected: TP=1 (asserted claim matches finding), FP=0, FN=0, pending=False.
    """
    text = "Multiple failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    attempt = result.attempt

    # Synthetic ground truth supplied only at scoring time.
    truth = _truth(
        "case-1",
        (_finding("f1", "Multiple failed logins were observed"),),
    )

    score = score_attempt(attempt, truth)
    assert score.tp == 1
    assert score.fp == 0
    assert score.fn == 0
    assert score.pending is False
    assert score.matched_ids == ("f1",)
    assert score.unmatched_ids == ()


def test_integration_unresolved_pending() -> None:
    """Unresolved claims from extraction → pending at scoring time.

    Expected: TP=0, FP=0, FN=1, pending=True.
    """
    text = "No failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    attempt = result.attempt

    truth = _truth(
        "case-1",
        (_finding("f1", "Multiple failed logins were observed"),),
    )

    score = score_attempt(attempt, truth)
    assert score.tp == 0
    assert score.fp == 0
    assert score.fn == 1
    assert score.pending is True
    assert len(score.review_reasons) >= 1


def test_integration_failed_attempt() -> None:
    """Failed attempt → all expected findings are FN, no predictions.

    Expected: TP=0, FP=0, FN=1, pending=False.
    """
    result = extract_claims("case-1", 1, False, "partial text")
    attempt = result.attempt

    truth = _truth(
        "case-1",
        (_finding("f1", "Multiple failed logins were observed"),),
    )

    score = score_attempt(attempt, truth)
    assert score.tp == 0
    assert score.fp == 0
    assert score.fn == 1
    assert score.pending is False
    assert score.matched_ids == ()
    assert score.unmatched_ids == ("f1",)


def test_integration_empty_successful() -> None:
    """Empty successful response → no claims, all findings FN.

    Expected: TP=0, FP=0, FN=1, pending=False.
    """
    result = extract_claims("case-1", 1, True, "")
    attempt = result.attempt

    truth = _truth(
        "case-1",
        (_finding("f1", "Multiple failed logins were observed"),),
    )

    score = score_attempt(attempt, truth)
    assert score.tp == 0
    assert score.fp == 0
    assert score.fn == 1
    assert score.pending is False


def test_integration_mixed_claims() -> None:
    """Mixed asserted + unresolved → TP=1, FN=0, pending=True.

    The asserted claim matches the finding (TP=1), the unresolved claim
    triggers review (pending=True).
    """
    text = "Multiple failed logins were observed. No successful logins were observed."
    result = extract_claims("case-1", 1, True, text)
    attempt = result.attempt

    truth = _truth(
        "case-1",
        (_finding("f1", "Multiple failed logins were observed"),),
    )

    score = score_attempt(attempt, truth)
    assert score.tp == 1
    assert score.fp == 0
    assert score.fn == 0
    assert score.pending is True
    assert score.matched_ids == ("f1",)


def test_integration_unrecognised_claim_pending() -> None:
    """Asserted claim not in GT → unrecognised, pending=True.

    Expected: TP=0, FP=0, FN=1, pending=True.
    """
    text = "The server was rebooted."
    result = extract_claims("case-1", 1, True, text)
    attempt = result.attempt

    truth = _truth(
        "case-1",
        (_finding("f1", "Multiple failed logins were observed"),),
    )

    score = score_attempt(attempt, truth)
    assert score.tp == 0
    assert score.fp == 0
    assert score.fn == 1
    assert score.pending is True
    assert len(score.review_reasons) >= 1


# ---------------------------------------------------------------------------
# Bullets and headings
# ---------------------------------------------------------------------------


def test_bullet_list_extraction() -> None:
    """Bullet list items are extracted individually."""
    text = (
        "- Multiple failed logins were observed.\n"
        "- No successful logins were observed.\n"
        "- Check for failed logins."
    )
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1
    assert len(result.attempt.unresolved) == 2
    # Bullet markers are stripped from the claim text.
    assert not result.attempt.asserted[0].startswith("-")


def test_heading_extraction() -> None:
    """Heading text is extracted as a unit."""
    text = "## Findings\nMultiple failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    # The heading line and the prose sentence are separate units.
    assert len(result.audit) >= 2


def test_numbered_list_extraction() -> None:
    """Numbered list items are extracted individually."""
    text = (
        "1. Multiple failed logins were observed.\n"
        "2. No successful logins were observed."
    )
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1
    assert len(result.attempt.unresolved) == 1


# ---------------------------------------------------------------------------
# Unfamiliar prose retained
# ---------------------------------------------------------------------------


def test_unfamiliar_prose_retained() -> None:
    """Unfamiliar prose is not silently discarded; it goes to unresolved."""
    text = "The quantum flux capacitor was calibrated at 3.14159."
    result = extract_claims("case-1", 1, True, text)
    # Not asserted (no clear affirmative observation pattern), but retained.
    total = len(result.attempt.asserted) + len(result.attempt.unresolved)
    assert total >= 1


def test_no_silent_discard() -> None:
    """Every non-blank unit appears in either asserted or unresolved."""
    text = (
        "Multiple failed logins were observed. "
        "The quantum flux capacitor was calibrated. "
        "No successful logins were observed."
    )
    result = extract_claims("case-1", 1, True, text)
    total_claims = len(result.attempt.asserted) + len(result.attempt.unresolved)
    total_audit = len([e for e in result.audit if e.classification in ("asserted", "unresolved")])
    # Every classified unit is retained (deduplication may reduce count).
    assert total_claims >= 1
    assert total_audit >= total_claims


# ---------------------------------------------------------------------------
# Regression: imperative / conditional / negation classification
# ---------------------------------------------------------------------------


def test_imperative_not_extracted() -> None:
    """'Reset the password.' → unresolved, not asserted."""
    result = extract_claims("case-1", 1, True, "Reset the password.")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "reset the password" in result.attempt.unresolved[0].lower()


def test_negated_past_tense_not_extracted() -> None:
    """'The account wasn't compromised.' → unresolved, not asserted."""
    result = extract_claims("case-1", 1, True, "The account wasn't compromised.")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "wasn" in result.attempt.unresolved[0].lower()


def test_curly_apostrophe_negation_not_extracted() -> None:
    """'The account wasn't compromised.' (curly apostrophe) → unresolved."""
    result = extract_claims("case-1", 1, True, "The account wasn\u2019t compromised.")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1


def test_conditional_not_extracted() -> None:
    """'If multiple failed logins were observed, escalate.' → unresolved."""
    result = extract_claims("case-1", 1, True, "If multiple failed logins were observed, escalate.")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "if multiple failed logins" in result.attempt.unresolved[0].lower()


def test_past_tense_event_extracted() -> None:
    """'The password was reset.' → asserted (actual event, not advice)."""
    result = extract_claims("case-1", 1, True, "The password was reset.")
    assert len(result.attempt.asserted) == 1
    assert "the password was reset" in result.attempt.asserted[0].lower()


def test_section_label_in_audit_only() -> None:
    """'## Findings' and '## Recommendations' appear in audit, not claims.

    Checks the actual claim tuples: the heading text must not appear in
    asserted or unresolved, and the clear affirmative observation must be
    asserted while the advice sentence stays unresolved.
    """
    text = "## Findings\nMultiple failed logins were observed.\n## Recommendations\nCheck for failed logins."
    result = extract_claims("case-1", 1, True, text)
    # Headings are in the audit trail.
    heading_entries = [e for e in result.audit if "##" in e.text]
    assert len(heading_entries) == 2
    # The clear affirmative observation is asserted.
    assert len(result.attempt.asserted) == 1
    assert result.attempt.asserted[0].lower() == "multiple failed logins were observed"
    # The advice sentence is unresolved.
    assert len(result.attempt.unresolved) == 1
    assert result.attempt.unresolved[0].lower() == "check for failed logins"
    # No claim tuple contains the stripped section labels.
    for claim in result.attempt.asserted:
        assert "findings" not in claim.lower()
        assert "recommendations" not in claim.lower()
    for claim in result.attempt.unresolved:
        assert "findings" not in claim.lower()
        assert "recommendations" not in claim.lower()


# ---------------------------------------------------------------------------
# Regression: punctuation deduplication
# ---------------------------------------------------------------------------


def test_punctuation_duplicate_deduplicated() -> None:
    """'Multiple failed logins were observed.' and 'Multiple failed logins were observed' → one asserted."""
    text = "Multiple failed logins were observed. Multiple failed logins were observed"
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1
    # The claim text has no trailing period.
    assert not result.attempt.asserted[0].endswith(".")


def test_punctuation_duplicate_different_terminators() -> None:
    """'Multiple failed logins were observed.' and 'Multiple failed logins were observed!' → one asserted."""
    text = "Multiple failed logins were observed. Multiple failed logins were observed!"
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1


def test_internal_punctuation_preserved() -> None:
    """Internal punctuation is preserved in the claim text."""
    text = "The log, at 10:00, showed failed logins."
    result = extract_claims("case-1", 1, True, text)
    if result.attempt.asserted:
        assert "," in result.attempt.asserted[0]


# ---------------------------------------------------------------------------
# Regression: compound statement splitting
# ---------------------------------------------------------------------------


def test_compound_two_observations_extracted() -> None:
    """'Failed logins were observed and malware was detected.' → two asserted claims.

    Both clauses independently describe clear observations, so the
    compound is split into exactly two asserted claims, in order, with
    no unresolved claim.
    """
    text = "Failed logins were observed and malware was detected."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 2
    assert result.attempt.asserted[0].lower() == "failed logins were observed"
    assert result.attempt.asserted[1].lower() == "malware was detected"
    assert result.attempt.unresolved == ()
    assert result.attempt.unsupported == ()


def test_compound_mixed_still_unresolved() -> None:
    """Compound mixing observation with advice → unresolved (not split)."""
    text = "Multiple failed logins were observed and check for failed logins."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) >= 1


def test_compound_mixed_negation_still_unresolved() -> None:
    """Compound mixing observation with negation → unresolved (not split)."""
    text = "Multiple failed logins were observed but no successful logins were observed."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) >= 1


# ---------------------------------------------------------------------------
# Regression: mixed positive and negative with separate retention
# ---------------------------------------------------------------------------


def test_mixed_positive_negative_separate() -> None:
    """'Multiple failed logins were observed. no successful logins were observed.'
    → first finding retained separately, second unresolved."""
    text = "Multiple failed logins were observed. no successful logins were observed."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1
    assert "multiple failed logins" in result.attempt.asserted[0].lower()
    assert len(result.attempt.unresolved) == 1
    assert "no successful logins" in result.attempt.unresolved[0].lower()


# ---------------------------------------------------------------------------
# Regression: CRLF and repeated spaces
# ---------------------------------------------------------------------------


def test_crlf_offsets() -> None:
    """CRLF line endings produce correct offsets."""
    text = "Multiple failed logins were observed.\r\nNo failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    first = result.audit[0]
    assert first.start == 0
    assert first.end == 37
    assert first.text == "Multiple failed logins were observed."
    assert text[first.start:first.end] == first.text


def test_repeated_spaces_offsets() -> None:
    """Repeated spaces between sentences produce correct offsets."""
    text = "Multiple failed logins were observed.   No failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    first = result.audit[0]
    assert first.start == 0
    assert first.end == 37
    assert first.text == "Multiple failed logins were observed."
    assert text[first.start:first.end] == first.text
    # Second entry starts at 37 and includes the repeated spaces.
    second = result.audit[1]
    assert second.start == 37
    assert second.text.startswith("   No failed logins")


def test_lowercase_sentence_start() -> None:
    """Lowercase sentence start is handled correctly."""
    text = "Multiple failed logins were observed. no successful logins were observed."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.audit) == 2
    first = result.audit[0]
    assert first.end == 37
    assert first.text == "Multiple failed logins were observed."
    second = result.audit[1]
    assert second.start == 37
    assert second.text.startswith(" no successful logins")


# ---------------------------------------------------------------------------
# Regression: IP/domain/version with new sentence splitting
# ---------------------------------------------------------------------------


def test_ip_address_not_split_v2() -> None:
    """IP address is not split across sentence boundaries (new splitter)."""
    text = "The source IP 192.168.1.1 was observed. Multiple failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    ip_entry = [e for e in result.audit if "192.168.1.1" in e.text]
    assert len(ip_entry) == 1
    assert "192.168.1.1" in ip_entry[0].text


def test_domain_not_split_v2() -> None:
    """Domain name is not split across sentence boundaries (new splitter)."""
    text = "The domain example.com was accessed. Multiple failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    domain_entry = [e for e in result.audit if "example.com" in e.text]
    assert len(domain_entry) == 1
    assert "example.com" in domain_entry[0].text


def test_version_number_not_split_v2() -> None:
    """Version number is not split across sentence boundaries (new splitter)."""
    text = "The software version 1.2.3 was detected. Multiple failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    version_entry = [e for e in result.audit if "1.2.3" in e.text]
    assert len(version_entry) == 1
    assert "1.2.3" in version_entry[0].text


# ---------------------------------------------------------------------------
# Regression: integration with punctuation-stripped claims
# ---------------------------------------------------------------------------


def test_integration_punctuation_stripped() -> None:
    """Claim with trailing period stripped matches GT without period."""
    text = "Multiple failed logins were observed."
    result = extract_claims("case-1", 1, True, text)
    attempt = result.attempt

    truth = _truth(
        "case-1",
        (_finding("f1", "Multiple failed logins were observed"),),
    )

    score = score_attempt(attempt, truth)
    assert score.tp == 1
    assert score.fp == 0
    assert score.fn == 0
    assert score.pending is False
    assert score.matched_ids == ("f1",)


def test_integration_mixed_claims_v2() -> None:
    """Mixed asserted + unresolved → TP=1, FN=0, pending=True (punctuation stripped)."""
    text = "Multiple failed logins were observed. No successful logins were observed."
    result = extract_claims("case-1", 1, True, text)
    attempt = result.attempt

    truth = _truth(
        "case-1",
        (_finding("f1", "Multiple failed logins were observed"),),
    )

    score = score_attempt(attempt, truth)
    assert score.tp == 1
    assert score.fp == 0
    assert score.fn == 0
    assert score.pending is True
    assert score.matched_ids == ("f1",)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


def test_result_type() -> None:
    """extract_claims returns an ExtractionResult with attempt and audit."""
    result = extract_claims("case-1", 1, True, "Multiple failed logins were observed.")
    assert isinstance(result, ExtractionResult)
    assert isinstance(result.attempt, AttemptInput)
    assert isinstance(result.audit, tuple)
    assert all(isinstance(e, AuditEntry) for e in result.audit)


def test_attempt_input_fields() -> None:
    """AttemptInput has the expected fields."""
    result = extract_claims("case-1", 1, True, "Multiple failed logins were observed.")
    a = result.attempt
    assert a.case_id == "case-1"
    assert a.repetition == 1
    assert a.success is True
    assert isinstance(a.asserted, tuple)
    assert isinstance(a.unsupported, tuple)
    assert isinstance(a.unresolved, tuple)


# ---------------------------------------------------------------------------
# Phase 5d.2 regression: classification, offsets, and audit spans
# ---------------------------------------------------------------------------


def test_background_information_goes_to_review() -> None:
    """'This is background information.' → unresolved, not asserted."""
    result = extract_claims("case-1", 1, True, "This is background information.")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "this is background information" in result.attempt.unresolved[0].lower()


def test_password_reset_still_asserted() -> None:
    """'The password was reset.' remains a genuine observation → asserted."""
    result = extract_claims("case-1", 1, True, "The password was reset.")
    assert len(result.attempt.asserted) == 1
    assert result.attempt.asserted[0].lower() == "the password was reset"
    assert result.attempt.unresolved == ()


def test_unfamiliar_finding_still_asserted() -> None:
    """Unfamiliar finding 'The quantum flux capacitor was calibrated.' → asserted."""
    result = extract_claims("case-1", 1, True, "The quantum flux capacitor was calibrated.")
    assert len(result.attempt.asserted) == 1
    assert "quantum flux capacitor" in result.attempt.asserted[0].lower()
    assert result.attempt.unresolved == ()


def test_instruction_after_conjunction_never_asserted() -> None:
    """'Failed logins were observed and reset the password.' → unresolved.

    The instruction must never be asserted; the mixed statement stays
    unresolved as a whole.
    """
    text = "Failed logins were observed and reset the password."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "failed logins were observed and reset the password" in result.attempt.unresolved[0].lower()


def test_or_compound_single_unresolved() -> None:
    """'Malware or phishing was detected.' → one unresolved, no confirmed findings."""
    text = "Malware or phishing was detected."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "malware or phishing was detected" in result.attempt.unresolved[0].lower()


def test_and_compound_no_standalone_claim() -> None:
    """'DNS and HTTP traffic were observed.' → one unresolved, no standalone DNS claim."""
    text = "DNS and HTTP traffic were observed."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "dns and http traffic were observed" in result.attempt.unresolved[0].lower()


def test_compound_repeated_clauses_deduplicated() -> None:
    """Repeated clear observations → one deduplicated asserted claim, two audit entries."""
    text = "Malware was detected and malware was detected."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1
    assert result.attempt.asserted[0].lower() == "malware was detected"
    assert result.attempt.unresolved == ()
    # Two separate asserted audit entries with different source offsets.
    asserted_entries = [e for e in result.audit if e.classification == "asserted"]
    assert len(asserted_entries) == 2
    assert asserted_entries[0].start != asserted_entries[1].start
    assert asserted_entries[0].end != asserted_entries[1].end
    # Spans verified against the original text.
    assert text[asserted_entries[0].start:asserted_entries[0].end] == asserted_entries[0].text
    assert text[asserted_entries[1].start:asserted_entries[1].end] == asserted_entries[1].text


def test_compound_bullet_list_unresolved() -> None:
    """Formatted list of compound items → each unresolved, markers stripped from claims."""
    text = (
        "- Failed logins were observed and reset the password.\n"
        "- Malware or phishing was detected."
    )
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 2
    for claim in result.attempt.unresolved:
        assert not claim.startswith("-")
        assert "##" not in claim
    assert "failed logins were observed and reset the password" in result.attempt.unresolved[0].lower()
    assert "malware or phishing was detected" in result.attempt.unresolved[1].lower()


def test_compound_audit_spans_exact() -> None:
    """Audit spans for a compound statement are exact offsets into the original response."""
    text = "Failed logins were observed and malware was detected."
    result = extract_claims("case-1", 1, True, text)
    # Two asserted claims in order.
    assert len(result.attempt.asserted) == 2
    assert result.attempt.asserted[0].lower() == "failed logins were observed"
    assert result.attempt.asserted[1].lower() == "malware was detected"
    assert result.attempt.unresolved == ()
    # Two separate asserted audit entries with distinct offsets.
    asserted_entries = [e for e in result.audit if e.classification == "asserted"]
    assert len(asserted_entries) == 2
    first, second = asserted_entries
    assert first.start == 0
    assert first.end == len("Failed logins were observed")
    assert first.text == "Failed logins were observed"
    assert second.start == len("Failed logins were observed and ")
    assert second.end == len(text) - 1  # excludes trailing period
    assert second.text == "malware was detected"
    assert first.start != second.start
    # Spans verified against the original text before cleaning.
    assert text[first.start:first.end] == first.text
    assert text[second.start:second.end] == second.text


def test_compound_audit_spans_with_whitespace() -> None:
    """Compound spans preserve exact offsets including CRLF.

    The first sentence ends at the CRLF boundary (derived from the
    fixture, not hardcoded); each extracted clause gets its own exact
    source span, and the following unresolved sentence starts at the
    CRLF.
    """
    text = "Failed logins were observed and malware was detected.\r\nMalware or phishing was detected."
    boundary = text.index("\r\n")
    assert boundary == 53
    result = extract_claims("case-1", 1, True, text)
    # Three audit entries: two asserted clauses + one unresolved sentence.
    assert len(result.audit) == 3
    first, second, third = result.audit
    # First clause: exact span within the first sentence.
    assert first.start == 0
    assert first.end == len("Failed logins were observed")
    assert first.text == "Failed logins were observed"
    assert first.classification == "asserted"
    # Second clause: exact span after the conjunction.
    assert second.start == len("Failed logins were observed and ")
    assert second.end == boundary - 1  # excludes trailing period
    assert second.text == "malware was detected"
    assert second.classification == "asserted"
    # Third: the unresolved sentence starts at the CRLF.
    assert third.start == boundary
    assert third.end == len(text)
    assert third.text == text[boundary:]
    assert third.text.startswith("\r\nMalware or phishing")
    assert third.classification == "unresolved"
    # Spans verified against the original text before cleaning.
    assert text[first.start:first.end] == first.text
    assert text[second.start:second.end] == second.text
    assert text[third.start:third.end] == third.text
    # The compound produced exactly two asserted claims in order.
    assert result.attempt.asserted == ("Failed logins were observed", "malware was detected")
    assert result.attempt.unresolved == ("Malware or phishing was detected",)


# ---------------------------------------------------------------------------
# Offline regression: negation, background prose, section labels, compounds
# ---------------------------------------------------------------------------


def test_negation_straight_apostrophe_varied_wording() -> None:
    """'The account wasn't compromised.' (straight apostrophe) → unresolved."""
    result = extract_claims("case-1", 1, True, "The account wasn't compromised.")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "wasn" in result.attempt.unresolved[0].lower()


def test_negation_curly_apostrophe_varied_wording() -> None:
    """'The account wasn\u2019t compromised.' (curly apostrophe) → unresolved."""
    result = extract_claims("case-1", 1, True, "The account wasn\u2019t compromised.")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "wasn" in result.attempt.unresolved[0].lower()


def test_negation_repeated_spaces() -> None:
    """Negation with repeated spaces → unresolved, not asserted."""
    result = extract_claims("case-1", 1, True, "The   account  wasn't compromised.")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "wasn" in result.attempt.unresolved[0].lower()


def test_background_prose_varied_wording_to_review() -> None:
    """Unfamiliar background prose without affirmative evidence → review."""
    for text in (
        "This is background information.",
        "The following context applies to this case.",
        "This note describes the environment.",
    ):
        result = extract_claims("case-1", 1, True, text)
        assert result.attempt.asserted == (), text
        assert len(result.attempt.unresolved) == 1, text
        assert text.rstrip(".").lower() in result.attempt.unresolved[0].lower(), text


def test_genuine_event_still_asserted_varied() -> None:
    """Genuine past-tense events remain asserted under varied wording."""
    for text in (
        "The password was reset.",
        "The session was terminated.",
        "The account had been locked.",
    ):
        result = extract_claims("case-1", 1, True, text)
        assert len(result.attempt.asserted) == 1, text
        assert result.attempt.unresolved == (), text


def test_section_labels_excluded_from_claims() -> None:
    """Standalone section labels stay in the audit only, never in claims."""
    text = "## Findings\nMultiple failed logins were observed.\n## Recommendations\nCheck for failed logins."
    result = extract_claims("case-1", 1, True, text)
    heading_entries = [e for e in result.audit if "##" in e.text]
    assert len(heading_entries) == 2
    assert len(result.attempt.asserted) == 1
    assert result.attempt.asserted[0].lower() == "multiple failed logins were observed"
    assert len(result.attempt.unresolved) == 1
    assert result.attempt.unresolved[0].lower() == "check for failed logins"
    for claim in result.attempt.asserted + result.attempt.unresolved:
        assert "findings" not in claim.lower()
        assert "recommendations" not in claim.lower()


def test_compound_varied_wording_two_observations() -> None:
    """Varied two-observation compounds split into exactly two asserted claims."""
    text = "The session was terminated and the account was locked."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 2
    assert result.attempt.asserted[0].lower() == "the session was terminated"
    assert result.attempt.asserted[1].lower() == "the account was locked"
    assert result.attempt.unresolved == ()


def test_compound_repeated_spaces_two_observations() -> None:
    """Two-observation compound with repeated spaces → two asserted claims."""
    text = "Failed logins   were observed and  malware was detected."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 2
    assert result.attempt.asserted[0].lower() == "failed logins were observed"
    assert result.attempt.asserted[1].lower() == "malware was detected"
    assert result.attempt.unresolved == ()


def test_compound_bullet_list_two_observations() -> None:
    """Formatted list of two-observation compounds → markers stripped, two claims each."""
    text = (
        "- Failed logins were observed and malware was detected.\n"
        "- The session was terminated and the account was locked."
    )
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 4
    assert result.attempt.unresolved == ()
    for claim in result.attempt.asserted:
        assert not claim.startswith("-")
        assert "##" not in claim


def test_compound_mixed_advice_still_unresolved() -> None:
    """Compound mixing observation with advice → unresolved, not split."""
    text = "Failed logins were observed and check for failed logins."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "failed logins were observed and check for failed logins" in result.attempt.unresolved[0].lower()


def test_compound_mixed_negation_but_still_unresolved() -> None:
    """Compound mixing observation with negation (but) → unresolved, not split."""
    text = "Failed logins were observed but no successful logins were observed."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "failed logins were observed but no successful logins were observed" in result.attempt.unresolved[0].lower()


def test_compound_alternatives_still_unresolved() -> None:
    """'Malware or phishing was detected.' → one unresolved, no fragments."""
    text = "Malware or phishing was detected."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "malware or phishing was detected" in result.attempt.unresolved[0].lower()


def test_compound_ambiguous_and_not_split() -> None:
    """'DNS and HTTP traffic were observed.' → one unresolved, no fragments."""
    text = "DNS and HTTP traffic were observed."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert "dns and http traffic were observed" in result.attempt.unresolved[0].lower()


def test_compound_repeated_clauses_count_once() -> None:
    """Repeated clear observations count once, with both occurrences audited separately."""
    text = "Malware was detected and malware was detected."
    result = extract_claims("case-1", 1, True, text)
    # Both clauses are clear observations → split, but deduplicated to one claim.
    assert len(result.attempt.asserted) == 1
    assert result.attempt.asserted[0].lower() == "malware was detected"
    assert result.attempt.unresolved == ()
    # Two separate asserted audit entries with different source offsets.
    asserted_entries = [e for e in result.audit if e.classification == "asserted"]
    assert len(asserted_entries) == 2
    assert asserted_entries[0].start != asserted_entries[1].start
    assert asserted_entries[0].end != asserted_entries[1].end
    # Spans verified against the original text.
    assert text[asserted_entries[0].start:asserted_entries[0].end] == asserted_entries[0].text
    assert text[asserted_entries[1].start:asserted_entries[1].end] == asserted_entries[1].text


# ---------------------------------------------------------------------------
# Regression: tightened affirmative evidence (was/were + participle only)
# ---------------------------------------------------------------------------


def test_background_prose_was_noun_not_asserted() -> None:
    """'This was background information.' → unresolved (noun, not participle)."""
    result = extract_claims("case-1", 1, True, "This was background information.")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1


def test_background_prose_were_noun_not_asserted() -> None:
    """'These were test results.' → unresolved (noun, not participle)."""
    result = extract_claims("case-1", 1, True, "These were test results.")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1


def test_background_prose_was_adjective_not_asserted() -> None:
    """'The system was secure.' → unresolved (adjective, not participle)."""
    result = extract_claims("case-1", 1, True, "The system was secure.")
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1


def test_genuine_event_password_reset_asserted() -> None:
    """'The password was reset.' → asserted (was + past participle)."""
    result = extract_claims("case-1", 1, True, "The password was reset.")
    assert len(result.attempt.asserted) == 1
    assert result.attempt.asserted[0].lower() == "the password was reset"
    assert result.attempt.unresolved == ()


def test_genuine_event_account_locked_asserted() -> None:
    """'The account was locked.' → asserted (was + past participle)."""
    result = extract_claims("case-1", 1, True, "The account was locked.")
    assert len(result.attempt.asserted) == 1
    assert result.attempt.asserted[0].lower() == "the account was locked"
    assert result.attempt.unresolved == ()


def test_genuine_event_compound_both_asserted() -> None:
    """'The password was reset and the account was locked.' → two asserted."""
    text = "The password was reset and the account was locked."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 2
    assert result.attempt.asserted[0].lower() == "the password was reset"
    assert result.attempt.asserted[1].lower() == "the account was locked"
    assert result.attempt.unresolved == ()


def test_background_prose_compound_not_split() -> None:
    """'This was background information and that was a test.' → unresolved (no participle)."""
    text = "This was background information and that was a test."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1


# ---------------------------------------------------------------------------
# Round 3 regression tests
# ---------------------------------------------------------------------------


def test_irregular_participle_reset_asserted() -> None:
    """'The password was reset.' → asserted (irregular participle)."""
    text = "The password was reset."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1
    assert result.attempt.asserted[0].lower() == "the password was reset"
    assert result.attempt.unresolved == ()


def test_irregular_participle_account_locked_asserted() -> None:
    """'The account was locked.' → asserted (regular participle)."""
    text = "The account was locked."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1
    assert result.attempt.asserted[0].lower() == "the account was locked"
    assert result.attempt.unresolved == ()


def test_adjective_secure_not_asserted() -> None:
    """'The system was secure.' → unresolved (adjective, not participle)."""
    text = "The system was secure."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1


def test_imperative_reset_still_unresolved() -> None:
    """'Reset the password.' → unresolved (imperative)."""
    text = "Reset the password."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1


def test_compound_irregular_participles_two_findings() -> None:
    """'The password was reset and the account was locked.' → two ordered findings."""
    text = "The password was reset and the account was locked."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 2
    assert result.attempt.asserted[0].lower() == "the password was reset"
    assert result.attempt.asserted[1].lower() == "the account was locked"
    assert result.attempt.unresolved == ()


def test_compound_audit_spans_exact_no_fullstop() -> None:
    """Final clause audit text excludes the trailing full stop."""
    text = "Failed logins were observed and malware was detected."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 2
    assert result.attempt.asserted[0].lower() == "failed logins were observed"
    assert result.attempt.asserted[1].lower() == "malware was detected"
    assert len(result.audit) == 2
    assert result.audit[0].text == "Failed logins were observed"
    assert result.audit[0].start == 0
    assert result.audit[0].end == 27
    assert result.audit[1].text == "malware was detected"
    assert result.audit[1].start == 32
    assert result.audit[1].end == 52
    assert text[result.audit[0].start:result.audit[0].end] == result.audit[0].text
    assert text[result.audit[1].start:result.audit[1].end] == result.audit[1].text


def test_compound_audit_spans_with_crlf_no_fullstop() -> None:
    """Final clause excludes full stop; next sentence starts at CRLF."""
    text = "Failed logins were observed and malware was detected.\r\nThis is background information."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 2
    assert result.attempt.unresolved == ("This is background information",)
    assert len(result.audit) == 3
    assert result.audit[0].text == "Failed logins were observed"
    assert result.audit[0].start == 0
    assert result.audit[0].end == 27
    assert result.audit[1].text == "malware was detected"
    assert result.audit[1].start == 32
    assert result.audit[1].end == 52
    assert result.audit[2].classification == "unresolved"
    assert result.audit[2].start == 53
    assert text[result.audit[0].start:result.audit[0].end] == result.audit[0].text
    assert text[result.audit[1].start:result.audit[1].end] == result.audit[1].text
    assert text[result.audit[2].start:result.audit[2].end] == result.audit[2].text


def test_compound_repeated_clauses_three_audit_entries() -> None:
    """Three repeated clauses → one deduplicated claim, three audit entries."""
    text = "Malware was detected and Malware was detected and Malware was detected."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 1
    assert result.attempt.asserted[0].lower() == "malware was detected"
    assert result.attempt.unresolved == ()
    assert len(result.audit) == 3
    assert all(e.classification == "asserted" for e in result.audit)
    offsets = [e.start for e in result.audit]
    assert len(set(offsets)) == 3
    assert offsets == sorted(offsets)
    for e in result.audit:
        assert text[e.start:e.end] == e.text


def test_compound_bullet_repeated_spaces_preserved() -> None:
    """Bullet with repeated spaces: audit texts preserve internal spacing."""
    text = "- Failed logins   were observed and  malware was detected."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 2
    assert result.attempt.asserted[0].lower() == "failed logins were observed"
    assert result.attempt.asserted[1].lower() == "malware was detected"
    assert len(result.audit) == 2
    assert result.audit[0].text == "Failed logins   were observed"
    assert result.audit[1].text == "malware was detected"
    assert text[result.audit[0].start:result.audit[0].end] == result.audit[0].text
    assert text[result.audit[1].start:result.audit[1].end] == result.audit[1].text


def test_compound_alternative_or_stays_unresolved() -> None:
    """'Malware was detected or phishing was detected.' → one unresolved statement."""
    text = "Malware was detected or phishing was detected."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert len(result.attempt.unresolved) == 1
    assert len(result.audit) == 1
    assert result.audit[0].classification == "unresolved"
    assert result.audit[0].text == text


def test_background_prose_varied_wording_unresolved() -> None:
    """Varied background prose without participles → unresolved."""
    for text in (
        "This is background information.",
        "That was a test environment.",
        "The system was secure.",
        "This was a routine check.",
    ):
        result = extract_claims("case-1", 1, True, text)
        assert result.attempt.asserted == (), f"unexpectedly asserted: {text}"
        assert len(result.attempt.unresolved) == 1, f"expected unresolved: {text}"


def test_genuine_events_varied_wording_asserted() -> None:
    """Genuine events with participles → asserted."""
    for text in (
        "The password was reset.",
        "The account was locked.",
        "Malware was detected.",
        "Failed logins were observed.",
        "The data was encrypted.",
    ):
        result = extract_claims("case-1", 1, True, text)
        assert len(result.attempt.asserted) == 1, f"expected asserted: {text}"
        assert result.attempt.unresolved == (), f"unexpected unresolved: {text}"


def test_adjective_high_not_asserted() -> None:
    """'The risk was high.' is an adjective, not a past participle."""
    result = extract_claims("case-1", 1, True, "The risk was high.")
    assert result.attempt.asserted == ()
    assert result.attempt.unresolved == ("The risk was high",)


def test_adjective_mixed_with_genuine_event() -> None:
    """Adjective clause stays unresolved; genuine event is asserted."""
    text = "The risk was high and the password was reset."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ("The password was reset",)
    assert result.attempt.unresolved == ("The risk was high",)


def test_numbered_compound_extra_spaces() -> None:
    """Numbered list compound with repeated spaces preserves audit spans."""
    text = "1. Failed logins   were observed and  malware was detected."
    result = extract_claims("case-1", 1, True, text)
    assert len(result.attempt.asserted) == 2
    assert result.attempt.asserted[0].lower() == "failed logins were observed"
    assert result.attempt.asserted[1].lower() == "malware was detected"
    assert len(result.audit) == 2
    # Audit text preserves internal spacing from the raw segment.
    assert result.audit[0].text == "Failed logins   were observed"
    assert result.audit[1].text == "malware was detected"
    # Offsets skip the numbered-list prefix "1. ".
    assert result.audit[0].start == 3
    assert result.audit[0].end == 3 + len("Failed logins   were observed")
    assert result.audit[1].start == 3 + len("Failed logins   were observed") + len(" and  ")
    assert result.audit[1].end == 3 + len("Failed logins   were observed") + len(" and  ") + len("malware was detected")
    # Verify response[start:end] == entry.text using the original text.
    assert text[result.audit[0].start:result.audit[0].end] == result.audit[0].text
    assert text[result.audit[1].start:result.audit[1].end] == result.audit[1].text


# ---------------------------------------------------------------------------
# Round 5: "en" suffix removal and mixed adjective/event compounds
# ---------------------------------------------------------------------------


def test_status_green_not_asserted():
    """'The status was green.' must not be asserted — 'green' is an
    adjective, not a participle.  The old 'en' suffix in
    _AFFIRMATIVE_EVIDENCE incorrectly accepted it."""
    text = "The status was green."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert result.attempt.unresolved == ("The status was green",)
    assert len(result.audit) == 1
    assert result.audit[0].classification == "unresolved"
    assert result.audit[0].text == text
    assert result.audit[0].start == 0
    assert result.audit[0].end == len(text)
    assert text[result.audit[0].start:result.audit[0].end] == result.audit[0].text


def test_event_first_then_adjective_mixed():
    """'The password was reset and the status was green.' — the event
    clause is asserted, the adjective clause is unresolved, in order."""
    text = "The password was reset and the status was green."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ("The password was reset",)
    assert result.attempt.unresolved == ("the status was green",)
    assert len(result.audit) == 2
    assert result.audit[0].classification == "asserted"
    assert result.audit[0].text == "The password was reset"
    assert result.audit[1].classification == "unresolved"
    assert result.audit[1].text == "the status was green"
    # Offsets.
    assert result.audit[0].start == 0
    assert result.audit[0].end == len("The password was reset")
    assert result.audit[1].start == len("The password was reset") + len(" and ")
    assert result.audit[1].end == len(text) - 1
    # Verify response[start:end] == entry.text.
    assert text[result.audit[0].start:result.audit[0].end] == result.audit[0].text
    assert text[result.audit[1].start:result.audit[1].end] == result.audit[1].text


def test_system_clean_not_asserted():
    """'The system was clean.' — 'clean' ends in 'an' but is an
    adjective, not a participle.  Must stay unresolved."""
    text = "The system was clean."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert result.attempt.unresolved == ("The system was clean",)
    assert len(result.audit) == 1
    assert result.audit[0].classification == "unresolved"
    assert result.audit[0].text == text
    assert text[result.audit[0].start:result.audit[0].end] == result.audit[0].text


def test_credentials_stolen_still_asserted():
    """'The credentials were stolen.' — 'stolen' is a genuine irregular
    participle ending in 'en'.  Must still be asserted via
    _IRREGULAR_PARTICIPLES."""
    text = "The credentials were stolen."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ("The credentials were stolen",)
    assert result.attempt.unresolved == ()
    assert len(result.audit) == 1
    assert result.audit[0].classification == "asserted"
    assert result.audit[0].text == text
    assert text[result.audit[0].start:result.audit[0].end] == result.audit[0].text


def test_status_red_not_asserted():
    """'The status was red.' — 'red' ends in 'ed' but is an adjective,
    not a participle.  Must stay unresolved."""
    text = "The status was red."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert result.attempt.unresolved == ("The status was red",)
    assert len(result.audit) == 1
    assert result.audit[0].classification == "unresolved"
    assert result.audit[0].text == text
    assert text[result.audit[0].start:result.audit[0].end] == result.audit[0].text


def test_system_aged_not_asserted():
    """'The system was aged.' — 'aged' ends in 'ed' but is an adjective
    here, not a participle.  Must stay unresolved."""
    text = "The system was aged."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert result.attempt.unresolved == ("The system was aged",)
    assert len(result.audit) == 1
    assert result.audit[0].classification == "unresolved"
    assert result.audit[0].text == text
    assert text[result.audit[0].start:result.audit[0].end] == result.audit[0].text


def test_shared_subject_username_password_stolen():
    """'The username and password were stolen.' — shared subject with a
    genuine participle.  Must stay as one unresolved statement (not
    split into fragments) since 'The username' has no verb."""
    text = "The username and password were stolen."
    result = extract_claims("case-1", 1, True, text)
    assert result.attempt.asserted == ()
    assert result.attempt.unresolved == ("The username and password were stolen",)
    assert len(result.audit) == 1
    assert result.audit[0].classification == "unresolved"
    assert result.audit[0].text == text
    assert text[result.audit[0].start:result.audit[0].end] == result.audit[0].text
