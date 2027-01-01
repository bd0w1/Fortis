"""Phase 5e.3.1a — link citation occurrences to asserted findings.

This module ties the two existing evaluation stages together for a single
offline attempt:

* :func:`extract_citations` (``citation_extraction``) finds every citation
  occurrence in the raw response and classifies it (recognised / unknown /
  malformed / ambiguous).
* :func:`extract_claims` (``extraction``) segments the response into asserted,
  unsupported and unresolved claims.
* :func:`score_attempt` (``scoring``) matches asserted claims against the
  ground-truth findings using the canonical + alias rules.

:func:`link_citations` runs those three, then links each *recognised* citation
occurrence to the one unambiguous asserted finding it supports — by sentence
and bullet, never by evidence id or by zipping deduplicated ``matched_ids``.
Finally it hands the original extraction, the explicit links, ``success`` and
the attempt score to :func:`score_citations` and returns both scores, the link
mapping and an ordered audit of every occurrence.

The module is read-only with respect to the dataset: it never loads cases,
runs inference, or writes files.  It only consumes the ``PublicCase`` and
``GroundTruth`` objects the caller already holds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

from .citation_extraction import (
    CitationExtractionResult,
    CitationOccurrence,
    extract_citations,
)
from .citation_scoring import CitationAttemptScore, score_citations
from .dataset_loader import GroundTruth, PublicCase
from .extraction import AuditEntry, _clean_claim, _strip_formatting, extract_claims
from .scoring import AttemptScore, _finding_targets, _match_claim, _normalize, score_attempt

__all__ = [
    "CitationLink",
    "CitationLinkingResult",
    "link_citations",
]


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CitationLink:
    """One citation occurrence and the finding it is linked to (or not).

    ``finding_id`` is ``None`` when the occurrence is left unlinked.  ``reason``
    always explains the decision — a short confirmation for linked links and a
    specific explanation (ambiguous / standalone / negated / speculative /
    unrecognised / unknown / malformed) for unlinked ones.
    """

    index: int
    start: int
    end: int
    raw: str
    parsed_id: Optional[str]
    status: str
    finding_id: Optional[str]
    reason: str


@dataclass(frozen=True)
class CitationLinkingResult:
    """Everything :func:`link_citations` produces for one attempt.

    ``links`` is the mapping (occurrence index -> finding id) that
    :func:`score_citations` consumes.  ``audit`` is the ordered, per-occurrence
    trail.  ``attempt_score`` and ``citation_score`` are the two scores the
    caller asked for.
    """

    case_id: str
    repetition: int
    success: bool
    extraction: CitationExtractionResult
    attempt_score: AttemptScore
    citation_score: CitationAttemptScore
    links: Mapping[int, str]
    audit: Tuple[CitationLink, ...]


# ---------------------------------------------------------------------------
# Sentence / bullet segmentation (offsets into the *original* response)
# ---------------------------------------------------------------------------

# Sentence terminators.  A period only ends a sentence when followed by
# whitespace or end-of-string, so it does not split on "3.5" or "e.g.".
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")

# Bullet markers: a line that starts with a list marker.
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")


def _sentence_spans(text: str) -> Tuple[Tuple[int, int], ...]:
    """Return (start, end) spans for each sentence in ``text``.

    Offsets are into ``text``.  A sentence ends at a sentence terminator
    (``.!?`` followed by whitespace, or a newline).  The final fragment is
    always included.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        end = m.start()
        if end > start:
            spans.append((start, end))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return tuple(spans)


def _bullet_spans(text: str) -> Tuple[Tuple[int, int], ...]:
    """Return (start, end) spans for each bullet line in ``text``.

    A bullet is a line that begins with a list marker (``-``, ``*``, ``+``,
    ``•``, or ``1.`` / ``1)``).  Non-bullet lines are grouped into a single
    "paragraph" span so that prose citations still have a bullet context.
    """
    lines = text.split("\n")
    spans: list[tuple[int, int]] = []
    offset = 0
    for line in lines:
        line_len = len(line)
        if _BULLET.match(line):
            spans.append((offset, offset + line_len))
        else:
            # Merge consecutive non-bullet lines into one paragraph span.
            if spans and not _BULLET.match(line):
                spans[-1] = (spans[-1][0], offset + line_len)
            else:
                spans.append((offset, offset + line_len))
        offset += line_len + 1  # +1 for the newline
    return tuple(spans)


def _find_span(spans: Sequence[Tuple[int, int]], pos: int) -> Optional[Tuple[int, int]]:
    """Return the span containing ``pos``, or ``None``."""
    for start, end in spans:
        if start <= pos < end:
            return (start, end)
    return None


def _sentence_and_bullet(text: str, pos: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Return (sentence_span, bullet_span) containing ``pos`` in ``text``.

    Falls back to the whole text if no span contains the position (e.g. the
    text is empty or the position is out of range).
    """
    sent = _find_span(_sentence_spans(text), pos) or (0, len(text))
    bullet = _find_span(_bullet_spans(text), pos) or (0, len(text))
    return sent, bullet


# ---------------------------------------------------------------------------
# Claim → finding matching (reuses scoring's canonical + alias rules)
# ---------------------------------------------------------------------------

def _match_claim_to_finding(
    claim: str,
    truth: GroundTruth,
    targets_by_finding: Mapping[str, Mapping[str, str]],
) -> Tuple[Optional[str], str]:
    """Match one asserted claim to a finding using the canonical + alias rules.

    Returns ``(finding_id, reason)``.  ``finding_id`` is ``None`` when the
    claim is unrecognised, ambiguous, or matches no finding.  The reason is a
    short human-readable explanation.
    """
    matched, review = _match_claim(claim, truth, targets_by_finding)
    if not matched:
        if review:
            return None, "unrecognised paraphrase (review)"
        return None, "no matching finding"
    if len(matched) == 1:
        return matched[0], "matched canonical/alias"
    # Two or more findings matched → ambiguous.
    return None, "ambiguous: matches multiple findings"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def link_citations(
    case: PublicCase,
    truth: GroundTruth,
    repetition: int,
    success: bool,
    response: str,
) -> CitationLinkingResult:
    """Link citation occurrences to asserted findings for one offline attempt.

    Parameters
    ----------
    case:
        The public case (question + evidence).  ``case.id`` must equal
        ``truth.case_id``.
    truth:
        The ground-truth findings for the case.
    repetition:
        The repetition index (passed through to ``extract_claims``).
    success:
        Whether the attempt succeeded (passed through to
        ``extract_claims`` and ``score_citations``).
    response:
        The raw model response text.

    Returns
    -------
    CitationLinkingResult
        Both scores, the link mapping, and an ordered audit of every
        citation occurrence.

    Raises
    ------
    ValueError
        If ``case.id`` does not equal ``truth.case_id``.
    """
    # 1. Reject mismatched case ids.
    if case.id != truth.case_id:
        raise ValueError(
            f"case id mismatch: case.id={case.id!r} != truth.case_id={truth.case_id!r}"
        )

    # 2. Extract citations on the original response with the case's public
    #    evidence ids.
    evidence_ids = tuple(e.id for e in case.evidence)
    extraction = extract_citations(response, evidence_ids)

    # 3. Mask citation spans once with spaces, preserving offsets, newlines
    #    and substantive text, before passing to extract_claims.
    masked = _mask_citation_spans(response, extraction.occurrences)

    # 4. Extract claims from the masked response.
    extraction_result = extract_claims(case.id, repetition, success, masked)
    attempt = extraction_result.attempt

    # 5. Score the attempt against the ground truth.
    attempt_score = score_attempt(attempt, truth)

    # 6. Build the finding targets (canonical + alias) once.
    targets_by_finding = {
        f.id: _finding_targets(f) for f in truth.findings
    }

    # 7. Link each recognised citation occurrence to one unambiguous asserted
    #    finding in the same sentence and bullet.  Use the asserted audit
    #    entries and their offsets from extract_claims on the masked copy.
    links: dict[int, str] = {}
    audit: list[CitationLink] = []
    audit_entries = extraction_result.audit

    for idx, occ in enumerate(extraction.occurrences):
        finding_id, reason = _link_one_occurrence(
            occ=occ,
            response=response,
            audit_entries=audit_entries,
            truth=truth,
            targets_by_finding=targets_by_finding,
        )
        if finding_id is not None:
            links[idx] = finding_id
        audit.append(
            CitationLink(
                index=idx,
                start=occ.start,
                end=occ.end,
                raw=occ.raw,
                parsed_id=occ.parsed_id,
                status=occ.status,
                finding_id=finding_id,
                reason=reason,
            )
        )

    # 8. Score the citations, passing the original extraction, explicit links,
    #    success and attempt score.
    citation_score = score_citations(
        case=case,
        truth=truth,
        extraction=extraction,
        links=links,
        success=success,
        attempt_score=attempt_score,
    )

    return CitationLinkingResult(
        case_id=case.id,
        repetition=repetition,
        success=success,
        extraction=extraction,
        attempt_score=attempt_score,
        citation_score=citation_score,
        links=links,
        audit=tuple(audit),
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _mask_citation_spans(
    response: str,
    occurrences: Sequence[CitationOccurrence],
) -> str:
    """Replace each citation span with spaces, preserving length and newlines.

    For well-formed citations (``[EV-1]``) the entire span is masked.  For
    malformed / unclosed citations (e.g. ``[EV-1. Malware was detected.``)
    only the identifiable citation fragment (``[EV-1``) is masked, so that
    the substantive text after the fragment (``. Malware was detected.``)
    is preserved for claim extraction.  Offsets, newlines and all
    non-citation text are preserved so that ``extract_claims`` sees the same
    sentence/bullet structure.
    """
    if not occurrences:
        return response
    chars = list(response)
    for occ in occurrences:
        mask_end = _identifiable_mask_end(response, occ)
        for i in range(occ.start, min(mask_end, len(chars))):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def _identifiable_mask_end(response: str, occ: CitationOccurrence) -> int:
    """Return the end offset of the identifiable citation fragment to mask.

    For well-formed citations this is ``occ.end``.  For malformed / unclosed
    citations (e.g. ``[EV-1. Malware was detected.``) the identifiable
    fragment is the bracket plus the first token (``[EV-1``), so we mask
    only up to the first non-ID character after the opening bracket,
    preserving the rest of the text for claim extraction.
    """
    if occ.status == "recognised" or occ.status == "unknown" or occ.status == "ambiguous":
        return occ.end

    # Malformed: mask only the identifiable fragment.
    # The fragment is the opening bracket plus the first contiguous run of
    # non-whitespace, non-bracket, non-punctuation characters (the ID token).
    # We stop at the first character that is not part of a plausible ID
    # (whitespace, punctuation like '.', ',', ']', or a new bracket).
    text = response[occ.start:occ.end]
    # Skip the opening bracket.
    i = 1 if text.startswith("[") else 0
    # Consume the ID token: alphanumeric, hyphen, underscore, dot (for IDs
    # like "EV-1" or "log:42").
    while i < len(text):
        ch = text[i]
        if ch.isalnum() or ch in "-_" or (ch in ":." and i + 1 < len(text) and text[i + 1].isalnum()):
            i += 1
        else:
            break
    # The mask end is occ.start + i (the bracket + ID token).
    return occ.start + i


def _link_one_occurrence(
    occ: CitationOccurrence,
    response: str,
    audit_entries: Sequence[AuditEntry],
    truth: GroundTruth,
    targets_by_finding: Mapping[str, Mapping[str, str]],
) -> Tuple[Optional[str], str]:
    """Link one citation occurrence to an asserted finding, or explain why not.

    Uses the asserted audit entries and their offsets from ``extract_claims``
    on the masked copy.  Each occurrence is kept within its own sentence and
    bullet, including trailing citations.

    Returns ``(finding_id, reason)``.  ``finding_id`` is ``None`` when the
    occurrence is left unlinked.
    """
    # Non-recognised occurrences are never linked.
    if occ.status == "unknown":
        return None, "unknown reference: not in the case's public evidence ids"
    if occ.status == "malformed":
        return None, "malformed reference: could not be parsed"
    if occ.status == "ambiguous":
        return None, "ambiguous reference: matches multiple evidence ids"
    if occ.status != "recognised":
        return None, f"unrecognised status: {occ.status}"

    # Find the sentence and bullet containing this citation.
    sent, bullet = _sentence_and_bullet(response, occ.start)

    # Collect asserted audit entries that fall within the same sentence AND
    # bullet.  The audit entries have offsets into the masked response, which
    # are the same as in the original because masking preserves length.
    candidate_entries: list[AuditEntry] = []
    for entry in audit_entries:
        if entry.classification != "asserted":
            continue
        # Account for leading whitespace or a bullet marker: skip past
        # either so the containment check lands on the claim text.
        marker = _BULLET.match(entry.text)
        pos = entry.start + (marker.end() if marker else len(entry.text) - len(entry.text.lstrip()))
        if sent[0] <= pos < sent[1] and bullet[0] <= pos < bullet[1]:
            candidate_entries.append(entry)

    if not candidate_entries:
        return None, "standalone: no asserted claim in the same sentence and bullet"

    # Match each candidate entry's text to a finding using the canonical +
    # alias rules.  We need exactly one unambiguous finding across all
    # candidates.
    finding_votes: dict[str, int] = {}
    for entry in candidate_entries:
        fid, _reason = _match_claim_to_finding(_clean_claim(_strip_formatting(entry.text)), truth, targets_by_finding)
        if fid is not None:
            finding_votes[fid] = finding_votes.get(fid, 0) + 1

    if not finding_votes:
        return None, "no candidate claim matched a finding (unrecognised or negated/speculative)"

    if len(finding_votes) > 1:
        return None, "ambiguous: candidate claims match multiple different findings"

    # Exactly one finding matched.  Check that it is not negated or
    # speculative in the context of the sentence.
    finding_id = next(iter(finding_votes))
    sentence_text = response[sent[0]:sent[1]]
    if _is_negated_or_speculative(sentence_text):
        return None, "negated or speculative: the sentence negates or hedges the claim"

    return finding_id, "linked: unambiguous asserted finding in the same sentence and bullet"


def _is_negated_or_speculative(sentence: str) -> bool:
    """Return True if the sentence contains negation or speculative markers.

    This is a conservative check: if the sentence negates the claim (e.g.
    "was not detected") or hedges it (e.g. "may have been"), the citation
    should not be linked to the finding.
    """
    # Negation markers.
    negation = re.compile(
        r"\b(?:no|not|never|none|neither|nor|without|absent|absence|lacking|lacks|lacked|did not|does not|do not|was not|were not|is not|are not|has not|have not|had not)\b|n['\u2019]t\b",
        re.IGNORECASE,
    )
    if negation.search(sentence):
        return True

    # Speculative / hedging markers.
    speculative = re.compile(
        r"\b(?:may|might|could|would|possible|possibly|perhaps|maybe|suggest|suspect|speculate|hypothes|appear|appears|seem|seems|likely|unlikely|probable|improbable|uncertain|unclear|ambiguous|vague|tentative|preliminary|provisional|alleged|reported|rumored|rumoured|unconfirmed|unverified)\b",
        re.IGNORECASE,
    )
    if speculative.search(sentence):
        return True

    return False
