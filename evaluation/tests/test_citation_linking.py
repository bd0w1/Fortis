"""Phase 5e.3.1b — end-to-end tests for :func:`evaluation.citation_linking.link_citations`.

These tests call the real :func:`link_citations` pipeline (extraction,
matching, scoring) with synthetic in-memory fixtures.  No extraction,
matching, or scoring is mocked.  All expectations are independently
calculated from the documented scoring rules.

Findings used throughout:
  f1: canonical "The account was locked", alias "Account lockout was confirmed",
      supporting evidence EV-1, citation_required.
  f2: canonical "Malware was detected", alias "Malware was found",
      supporting evidence EV-2, citation_required.
"""

from __future__ import annotations

import pytest

from evaluation.citation_linking import (
    CitationLink,
    CitationLinkingResult,
    link_citations,
)
from evaluation.dataset_loader import Evidence, Finding, GroundTruth, PublicCase


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_case(case_id: str = "case-001") -> PublicCase:
    return PublicCase(
        id=case_id,
        category="security",
        split="development",
        question="What was observed?",
        evidence=(
            Evidence(id="EV-1", text="Account lockout log entry"),
            Evidence(id="EV-2", text="Malware detection report"),
        ),
    )


def _make_truth(case_id: str = "case-001") -> GroundTruth:
    return GroundTruth(
        case_id=case_id,
        expected_action="escalate",
        justification="Two confirmed findings",
        findings=(
            Finding(
                id="f1",
                canonical_text="The account was locked",
                accepted_aliases=("Account lockout was confirmed",),
                supporting_evidence_ids=("EV-1",),
                citation_required=True,
                manual_review=False,
            ),
            Finding(
                id="f2",
                canonical_text="Malware was detected",
                accepted_aliases=("Malware was found",),
                supporting_evidence_ids=("EV-2",),
                citation_required=True,
                manual_review=False,
            ),
        ),
    )


def _run(response: str, *, success: bool = True, case_id: str = "case-001",
         repetition: int = 1) -> CitationLinkingResult:
    """Call the real link_citations pipeline end-to-end."""
    return link_citations(
        _make_case(case_id),
        _make_truth(case_id),
        repetition,
        success,
        response,
    )


# ---------------------------------------------------------------------------
# Appendix D regression
# ---------------------------------------------------------------------------


class TestAppendixD:
    """Exact numbered-list regression from Appendix D."""

    def test_numbered_list_links_and_scores(self) -> None:
        response = "1. The account was locked [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        assert dict(result.links) == {0: "f1", 1: "f2"}
        assert result.citation_score.correctness == 1.0
        assert result.citation_score.coverage == 1.0
        assert result.citation_score.correct_pairs == 2
        assert result.citation_score.assessable_pairs == 2
        assert result.citation_score.correct_findings == 2
        assert result.citation_score.required_findings == 2

    def test_swapped_evidence_ids_preserve_links_zero_scores(self) -> None:
        """Swapping evidence ids keeps the links but both scores become 0.0."""
        response = "1. The account was locked [EV-2].\n2. Malware was detected [EV-1]."
        result = _run(response)

        # Links are still based on claim matching, not evidence id.
        assert dict(result.links) == {0: "f1", 1: "f2"}
        # EV-2 is not in f1's supporting evidence → incorrect.
        # EV-1 is not in f2's supporting evidence → incorrect.
        assert result.citation_score.correctness == 0.0
        assert result.citation_score.coverage == 0.0
        assert result.citation_score.correct_pairs == 0
        assert result.citation_score.assessable_pairs == 2

    def test_reversed_items_reverse_links_full_credit(self) -> None:
        """Reversing the complete items reverses the links and keeps full credit."""
        response = "1. Malware was detected [EV-2].\n2. The account was locked [EV-1]."
        result = _run(response)

        assert dict(result.links) == {0: "f2", 1: "f1"}
        assert result.citation_score.correctness == 1.0
        assert result.citation_score.coverage == 1.0

    def test_standalone_citation_in_separate_item_stays_unlinked(self) -> None:
        """A citation in an item whose claim does not match any finding stays unlinked."""
        response = "1. The account was locked [EV-1].\n2. The network was scanned [EV-2]."
        result = _run(response)

        # Only occurrence 0 links to f1; occurrence 1 (EV-2) has no matching claim.
        assert dict(result.links) == {0: "f1"}
        # f1 is correct (EV-1 in f1's supporting). f2 is missed.
        # EV-2 is recognised but unlinked → pending.
        assert result.citation_score.correctness == 1.0
        assert result.citation_score.coverage == 0.5
        assert result.citation_score.pending is True


# ---------------------------------------------------------------------------
# Parametrised formatting variations
# ---------------------------------------------------------------------------


class TestFormattingVariations:
    """Each variation must still link both findings with full credit."""

    @pytest.mark.parametrize(
        "response",
        [
            # Prose (no list markers)
            "The account was locked [EV-1]. Malware was detected [EV-2].",
            # Indented numbered list
            "   1. The account was locked [EV-1].\n   2. Malware was detected [EV-2].",
            # Multi-digit numbers
            "10. The account was locked [EV-1].\n11. Malware was detected [EV-2].",
            # 1) style
            "1) The account was locked [EV-1].\n2) Malware was detected [EV-2].",
            # Dash bullets
            "- The account was locked [EV-1].\n- Malware was detected [EV-2].",
            # Star bullets
            "* The account was locked [EV-1].\n* Malware was detected [EV-2].",
            # Plus bullets
            "+ The account was locked [EV-1].\n+ Malware was detected [EV-2].",
            # Blank lines between items
            "1. The account was locked [EV-1].\n\n2. Malware was detected [EV-2].",
            # CRLF line endings
            "1. The account was locked [EV-1].\r\n2. Malware was detected [EV-2].",
            # Missing final punctuation
            "1. The account was locked [EV-1]\n2. Malware was detected [EV-2]",
        ],
        ids=[
            "prose",
            "indented",
            "multi-digit",
            "paren-number",
            "dash",
            "star",
            "plus",
            "blank-lines",
            "crlf",
            "no-final-punct",
        ],
    )
    def test_formatting_links_and_scores(self, response: str) -> None:
        result = _run(response)
        assert dict(result.links) == {0: "f1", 1: "f2"}
        assert result.citation_score.correctness == 1.0
        assert result.citation_score.coverage == 1.0

    def test_alias_f1(self) -> None:
        response = "1. Account lockout was confirmed [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)
        assert dict(result.links) == {0: "f1", 1: "f2"}
        assert result.citation_score.correctness == 1.0
        assert result.citation_score.coverage == 1.0

    def test_alias_f2(self) -> None:
        response = "1. The account was locked [EV-1].\n2. Malware was found [EV-2]."
        result = _run(response)
        assert dict(result.links) == {0: "f1", 1: "f2"}
        assert result.citation_score.correctness == 1.0
        assert result.citation_score.coverage == 1.0

    def test_separate_sentences(self) -> None:
        """Each finding in its own sentence, no list structure."""
        response = "The account was locked [EV-1]. Malware was found [EV-2]."
        result = _run(response)
        assert dict(result.links) == {0: "f1", 1: "f2"}
        assert result.citation_score.correctness == 1.0
        assert result.citation_score.coverage == 1.0


# ---------------------------------------------------------------------------
# Missing citations and empty responses
# ---------------------------------------------------------------------------


class TestMissingAndEmpty:

    def test_missing_citation_f1(self) -> None:
        """f1 has no citation; f2 is cited correctly."""
        response = "1. The account was locked.\n2. Malware was detected [EV-2]."
        result = _run(response)

        # Only one occurrence (EV-2), linked to f2.
        assert dict(result.links) == {0: "f2"}
        # f2 correct; f1 missed.
        assert result.citation_score.correctness == 1.0
        assert result.citation_score.coverage == 0.5

    def test_missing_citation_f2(self) -> None:
        """f2 has no citation; f1 is cited correctly."""
        response = "1. The account was locked [EV-1].\n2. Malware was detected."
        result = _run(response)

        assert dict(result.links) == {0: "f1"}
        assert result.citation_score.correctness == 1.0
        assert result.citation_score.coverage == 0.5

    def test_no_citations_at_all(self) -> None:
        """Both findings stated but neither cited."""
        response = "1. The account was locked.\n2. Malware was detected."
        result = _run(response)

        assert result.links == {}
        assert result.citation_score.correctness is None
        assert result.citation_score.coverage == 0.0

    def test_empty_response(self) -> None:
        result = _run("")
        assert result.links == {}
        assert result.citation_score.correctness is None
        assert result.citation_score.coverage == 0.0
        assert result.citation_score.total_required_findings == 2

    def test_none_response(self) -> None:
        result = _run(None)
        assert result.links == {}
        assert result.citation_score.correctness is None
        assert result.citation_score.coverage == 0.0


# ---------------------------------------------------------------------------
# Negated, speculative, unrelated, ambiguous compound claims
# ---------------------------------------------------------------------------


class TestClaimClassification:

    def test_negated_claim_not_linked(self) -> None:
        """A negated statement must not link to the finding."""
        response = "1. The account was not locked [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        # "The account was not locked" is negated → unresolved, not asserted.
        # Only f2 links (occurrence 1).
        assert dict(result.links) == {1: "f2"}
        assert result.citation_score.coverage == 0.5

    def test_speculative_claim_not_linked(self) -> None:
        """A speculative statement must not link to the finding."""
        response = "1. The account may have been locked [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        # "may have been" is speculative → unresolved.
        assert dict(result.links) == {1: "f2"}
        assert result.citation_score.coverage == 0.5

    def test_unrelated_claim_not_linked(self) -> None:
        """An unrelated claim must not link to either finding."""
        response = "1. The firewall was updated [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        # "The firewall was updated" does not match f1 or f2.
        assert dict(result.links) == {1: "f2"}
        assert result.citation_score.coverage == 0.5

    def test_ambiguous_compound_not_linked(self) -> None:
        """A compound statement mixing both findings is ambiguous and not split."""
        response = "1. The account was locked and malware was detected [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        # The compound "The account was locked and malware was detected" is
        # ambiguous — it matches both f1 and f2, so the first citation [EV-1]
        # is ambiguous and stays unlinked.  Only the second item
        # "Malware was detected [EV-2]" links to f2.
        assert dict(result.links) == {1: "f2"}
        assert "ambiguous" in result.audit[0].reason


# ---------------------------------------------------------------------------
# Unknown and malformed citations
# ---------------------------------------------------------------------------


class TestUnknownAndMalformed:

    def test_unknown_citation_stays_unlinked(self) -> None:
        """A citation to an unknown id must stay unlinked."""
        response = "1. The account was locked [EV-99].\n2. Malware was detected [EV-2]."
        result = _run(response)

        # EV-99 is unknown → incorrect, no link.
        # EV-2 is recognised and linked to f2 (occurrence 1).
        assert dict(result.links) == {1: "f2"}
        # EV-99 is incorrect (unknown), EV-2 is correct.
        assert result.citation_score.correctness == 0.5
        assert result.citation_score.coverage == 0.5

    def test_malformed_citation_stays_unlinked(self) -> None:
        """A malformed citation (empty brackets) must stay unlinked."""
        response = "1. The account was locked [].\n2. Malware was detected [EV-2]."
        result = _run(response)

        # [] is malformed → incorrect, no link.
        assert dict(result.links) == {1: "f2"}
        assert result.citation_score.correctness == 0.5
        assert result.citation_score.coverage == 0.5

    def test_unclosed_bracket_allows_second_finding_to_link(self) -> None:
        """An unclosed [EV-1. followed by a valid [EV-2] still allows f2 to link."""
        response = "1. The account was locked [EV-1.\n2. Malware was detected [EV-2]."
        result = _run(response)

        # [EV-1. is unclosed → malformed.  [EV-2] is recognised.
        # f2 links via [EV-2] (occurrence 1).
        assert dict(result.links) == {1: "f2"}
        assert result.citation_score.coverage == 0.5


# ---------------------------------------------------------------------------
# Repeated citations
# ---------------------------------------------------------------------------


class TestRepeatedCitations:

    def test_f1_alone_repeated_ev1(self) -> None:
        """f1 alone with [EV-1] [EV-1]: correctness 1.0, coverage 0.5.

        Two occurrences of EV-1 both link to f1.  Deduplication by
        (finding, parsed_id) means one correct pair.  f2 is missed.
        """
        response = "The account was locked [EV-1] [EV-1]."
        result = _run(response)

        # Both occurrences link to f1.
        assert dict(result.links) == {0: "f1", 1: "f1"}
        # One unique (f1, EV-1) pair → correct.  f2 missed.
        assert result.citation_score.correct_pairs == 1
        assert result.citation_score.assessable_pairs == 1
        assert result.citation_score.correctness == 1.0
        assert result.citation_score.coverage == 0.5

    def test_f1_with_ev1_ev2(self) -> None:
        """f1 with [EV-1, EV-2]: both scores 0.5.

        Two tokens in one bracket group: EV-1 (correct for f1) and
        EV-2 (incorrect for f1 — not in f1's supporting evidence).
        One correct pair, one incorrect pair → correctness 0.5.
        f1 is correct (has at least one correct citation), f2 missed → coverage 0.5.
        """
        response = "The account was locked [EV-1, EV-2]."
        result = _run(response)

        # Both tokens link to f1 (the claim in the item matches f1).
        assert dict(result.links) == {0: "f1", 1: "f1"}
        # (f1, EV-1) correct, (f1, EV-2) incorrect.
        assert result.citation_score.correct_pairs == 1
        assert result.citation_score.assessable_pairs == 2
        assert result.citation_score.correctness == 0.5
        assert result.citation_score.coverage == 0.5


# ---------------------------------------------------------------------------
# Failed attempts
# ---------------------------------------------------------------------------


class TestFailedAttempts:

    def test_failed_attempt_no_credit(self) -> None:
        result = _run("1. The account was locked [EV-1].\n2. Malware was detected [EV-2].",
                      success=False)

        assert result.citation_score.correctness is None
        assert result.citation_score.coverage is None
        assert result.citation_score.correct_pairs == 0
        assert result.citation_score.assessable_pairs == 0
        assert result.citation_score.total_required_findings == 2
        # All decisions are incorrect.
        for d in result.citation_score.decisions:
            assert d.decision == "incorrect"

    def test_failed_attempt_empty_response(self) -> None:
        result = _run("", success=False)
        assert result.citation_score.correctness is None
        assert result.citation_score.coverage is None
        assert result.citation_score.total_required_findings == 2


# ---------------------------------------------------------------------------
# Mismatched case ids
# ---------------------------------------------------------------------------


class TestMismatchedCaseIds:

    def test_case_id_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="case id mismatch"):
            link_citations(
                _make_case("case-A"),
                _make_truth("case-B"),
                1,
                True,
                "The account was locked [EV-1].",
            )


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:

    def test_repeat_calls_identical(self) -> None:
        response = "1. The account was locked [EV-1].\n2. Malware was detected [EV-2]."
        r1 = _run(response)
        r2 = _run(response)

        assert r1.links == r2.links
        assert r1.citation_score.correctness == r2.citation_score.correctness
        assert r1.citation_score.coverage == r2.citation_score.coverage
        assert r1.citation_score.correct_pairs == r2.citation_score.correct_pairs
        assert r1.citation_score.assessable_pairs == r2.citation_score.assessable_pairs
        assert r1.citation_score.correct_findings == r2.citation_score.correct_findings
        assert r1.citation_score.required_findings == r2.citation_score.required_findings
        assert r1.citation_score.pending == r2.citation_score.pending
        assert r1.citation_score.pending_reasons == r2.citation_score.pending_reasons
        assert r1.citation_score.decisions == r2.citation_score.decisions
        assert r1.audit == r2.audit


# ---------------------------------------------------------------------------
# Audit trail integrity
# ---------------------------------------------------------------------------


class TestAuditTrail:

    def test_audit_offsets_match_response(self) -> None:
        response = "1. The account was locked [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        for link in result.audit:
            assert 0 <= link.start < link.end <= len(response)
            assert response[link.start:link.end] == link.raw

    def test_audit_preserves_raw_text(self) -> None:
        response = "1. The account was locked [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        assert len(result.audit) == 2
        assert result.audit[0].raw == "[EV-1]"
        assert result.audit[1].raw == "[EV-2]"

    def test_audit_preserves_order(self) -> None:
        response = "1. The account was locked [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        assert result.audit[0].index == 0
        assert result.audit[1].index == 1
        assert result.audit[0].finding_id == "f1"
        assert result.audit[1].finding_id == "f2"

    def test_audit_reasons_present(self) -> None:
        response = "1. The account was locked [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        for link in result.audit:
            assert isinstance(link.reason, str)
            assert len(link.reason) > 0

    def test_audit_finding_ids(self) -> None:
        response = "1. The account was locked [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        assert result.audit[0].finding_id == "f1"
        assert result.audit[1].finding_id == "f2"
        assert result.audit[0].status == "recognised"
        assert result.audit[1].status == "recognised"
        assert result.audit[0].parsed_id == "EV-1"
        assert result.audit[1].parsed_id == "EV-2"


# ---------------------------------------------------------------------------
# Result structure
# ---------------------------------------------------------------------------


class TestResultStructure:

    def test_result_fields(self) -> None:
        response = "1. The account was locked [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        assert isinstance(result, CitationLinkingResult)
        assert result.case_id == "case-001"
        assert result.repetition == 1
        assert result.success is True
        assert isinstance(result.links, dict)
        assert isinstance(result.audit, tuple)
        assert all(isinstance(a, CitationLink) for a in result.audit)

    def test_extraction_preserved(self) -> None:
        response = "1. The account was locked [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        assert len(result.extraction.occurrences) == 2
        assert result.extraction.recognised_ids == ("EV-1", "EV-2")

    def test_attempt_score_preserved(self) -> None:
        response = "1. The account was locked [EV-1].\n2. Malware was detected [EV-2]."
        result = _run(response)

        assert result.attempt_score.case_id == "case-001"
        assert result.attempt_score.success is True
        assert "f1" in result.attempt_score.matched_ids
        assert "f2" in result.attempt_score.matched_ids


# ---------------------------------------------------------------------------
# Standalone citation regression
# ---------------------------------------------------------------------------


def test_standalone_citation_only_in_next_item():
    r = _run("1. The account was locked.\n2. [EV-1]")
    assert r.links == {}
    assert r.audit[0].finding_id is None
    assert r.citation_score.correctness is None
    assert r.citation_score.coverage == 0.0
