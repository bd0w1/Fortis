"""Deterministic citation correctness and coverage scoring for Phase 5e.2.

Pure offline functions: score one attempt's citations against the case's
ground truth.  No inference, no JSON loading, no network, no aggregation
across attempts, no reporting.  Aggregation and reporting are left for a
later phase.

Inputs
------
* :class:`~evaluation.dataset_loader.PublicCase` — the public case (evidence
  supplied to the attempt).
* :class:`~evaluation.dataset_loader.GroundTruth` — the ground truth
  (findings with ``supporting_evidence_ids`` and ``citation_required``).
* :class:`~evaluation.citation_extraction.CitationExtractionResult` — the
  ordered citation occurrences extracted from the attempt's response.
* ``links`` — an explicit mapping from occurrence index (into
  ``CitationExtractionResult.occurrences``) to a matched finding id.
  Unresolved links (occurrences with no link) are allowed and are counted
  as incorrect.

Scoring rules
-------------
* A citation is **correct** only if all three hold:

  1. the occurrence is recognised (status ``"recognised"`` with a
     non-``None`` ``parsed_id``);
  2. the parsed id was supplied to this case (present in
     ``PublicCase.evidence``);
  3. the parsed id appears in ``supporting_evidence_ids`` of the
     *specific* matched finding the occurrence is linked to.

  A genuine id used against the wrong finding is **incorrect**.  A link is
  never inferred just because an id appears somewhere in the ground truth.

* **Citation correctness** = correct unique (finding, citation) pairs /
  all assessable unique (finding, citation) pairs.  Unknown and malformed
  references are counted as incorrect (including invented ids).  Ambiguous
  references, unresolved recognised links, and manual-review findings are
  **pending** with reasons and receive no automatic credit.  Pending counts
  are shown separately and affected results are marked provisional.

* **Coverage** = distinct ``citation_required`` ground-truth findings with
  at least one correct citation / all ``citation_required`` ground-truth
  findings for that attempt (including missed ones).  Optional findings
  (``citation_required=False``) can affect correctness only.

* **Failed attempts** are retained with no credit.  Any zero denominator
  yields ``None`` for the corresponding ratio.

* Every occurrence is preserved in order with its raw text, offsets, link,
  decision, and reason.  Scoring is deduplicated by (finding, parsed id) —
  or (finding, raw text) when no parsed id exists — so the same evidence
  remains independently assessable for different findings.

* Case ids, evidence, link indices, and finding ids are validated;
  inconsistent inputs are rejected with :class:`CitationScoringError`.

* When an ``attempt_score`` (from ``evaluation.scoring``) is provided, the
  scorer cross-checks the case id and success flag, validates that all
  ``matched_ids`` are valid ground-truth finding ids, and rejects links to
  findings outside ``matched_ids``.  Missed required findings (in
  ``unmatched_ids``) remain in the coverage denominator.  Without an attempt
  score, the caller is responsible for verifying that links point to valid,
  matched findings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

from evaluation.citation_extraction import CitationExtractionResult
from evaluation.dataset_loader import GroundTruth, PublicCase
from evaluation.scoring import AttemptScore

__all__ = [
    "CitationScoringError",
    "CitationDecision",
    "CitationAttemptScore",
    "score_citations",
]


class CitationScoringError(ValueError):
    """Raised for any citation-scoring input validation failure."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CitationDecision:
    """Per-occurrence decision record, preserved in response order.

    ``occurrence_index`` is the index into
    ``CitationExtractionResult.occurrences``.

    ``finding_id`` is the matched finding id from ``links``, or ``None``
    when the occurrence is unresolved.

    ``decision`` is one of:

    * ``"correct"`` — recognised, supplied, and in the linked finding's
      ``supporting_evidence_ids``.
    * ``"incorrect"`` — unknown, malformed, or a recognised id that is not
      in the linked finding's supporting evidence (wrong finding).
    * ``"pending"`` — ambiguous, unresolved recognised link, or linked to a
      manual-review finding.  No automatic credit.

    ``reason`` is a human-readable explanation.
    """

    occurrence_index: int
    raw: str
    start: int
    end: int
    finding_id: Optional[str]
    decision: str
    reason: str


@dataclass(frozen=True)
class CitationAttemptScore:
    """Deterministic citation correctness and coverage for one attempt.

    ``correct_pairs`` / ``assessable_pairs`` are the deduplicated
    (finding, citation) pair counts used for the correctness ratio.
    ``correct_findings`` / ``required_findings`` are the distinct
    ``citation_required`` finding counts used for the coverage ratio.

    ``correctness`` is ``correct_pairs / assessable_pairs`` (``None`` when
    the denominator is zero).  ``coverage`` is
    ``correct_findings / required_findings`` (``None`` when the denominator
    is zero).

    ``pending`` is ``True`` when any occurrence is pending or any
    ``citation_required`` finding is manual-review.  ``provisional`` is
    ``True`` when ``pending`` is ``True`` (final metrics are withheld).

    ``pending_occurrences`` is the count of occurrences with decision
    ``"pending"``.  ``pending_pairs`` is the deduplicated count of pending
    (finding, citation) pairs, keyed by (finding, parsed_id) or
    (finding, raw) when no parsed id exists.

    ``total_required_findings`` records the actual number of
    ``citation_required`` findings in the ground truth, even on failed
    attempts, so missed opportunities can be audited later.
    """

    case_id: str
    success: bool
    correct_pairs: int
    assessable_pairs: int
    correctness: Optional[float]
    correct_findings: int
    required_findings: int
    coverage: Optional[float]
    pending: bool
    provisional: bool
    pending_reasons: Tuple[str, ...]
    pending_occurrences: int
    pending_pairs: int
    total_required_findings: int
    decisions: Tuple[CitationDecision, ...]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CitationScoringError(message)


def _check_case_id(case_id: Any, context: str) -> str:
    if not isinstance(case_id, str) or not case_id.strip():
        raise CitationScoringError(
            f"{context}: case_id must be a non-blank string, got {case_id!r}"
        )
    return case_id


def _check_success(success: Any, context: str) -> bool:
    if not isinstance(success, bool):
        raise CitationScoringError(
            f"{context}: success must be a bool, got {success!r}"
        )
    return success


def _check_links(
    links: Any,
    n_occurrences: int,
    valid_finding_ids: set[str],
    context: str,
) -> dict[int, str]:
    """Validate and normalise the links mapping.

    Accepts a Mapping[int, str] or a sequence of (index, finding_id) pairs.
    Returns a dict mapping occurrence index -> finding id.
    """
    if links is None:
        return {}

    pairs: list[tuple[int, str]]
    if isinstance(links, Mapping):
        pairs = [(k, v) for k, v in links.items()]
    elif isinstance(links, (list, tuple)):
        pairs = []
        for i, item in enumerate(links):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise CitationScoringError(
                    f"{context}: links[{i}] must be a (index, finding_id) pair"
                )
            pairs.append((item[0], item[1]))
    else:
        raise CitationScoringError(
            f"{context}: links must be a Mapping or sequence of pairs, "
            f"got {type(links).__name__}"
        )

    out: dict[int, str] = {}
    for idx, fid in pairs:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise CitationScoringError(
                f"{context}: link index must be an int, got {idx!r}"
            )
        if idx < 0 or idx >= n_occurrences:
            raise CitationScoringError(
                f"{context}: link index {idx} is out of range "
                f"[0, {n_occurrences})"
            )
        if not isinstance(fid, str) or not fid.strip():
            raise CitationScoringError(
                f"{context}: finding id for link {idx} must be a non-blank "
                f"string, got {fid!r}"
            )
        if fid not in valid_finding_ids:
            raise CitationScoringError(
                f"{context}: finding id {fid!r} for link {idx} is not a "
                f"valid finding id in the ground truth"
            )
        if idx in out:
            raise CitationScoringError(
                f"{context}: duplicate link for occurrence index {idx}"
            )
        out[idx] = fid
    return out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def score_citations(
    case: PublicCase,
    truth: GroundTruth,
    extraction: CitationExtractionResult,
    links: Union[Mapping[int, str], Sequence[Tuple[int, str]], None] = None,
    *,
    success: bool = True,
    attempt_score: Optional[AttemptScore] = None,
) -> CitationAttemptScore:
    """Score one attempt's citations against the case's ground truth.

    Parameters
    ----------
    case:
        The public case (evidence supplied to the attempt).
    truth:
        The ground truth for the case.
    extraction:
        The citation extraction result from the attempt's response.
    links:
        Explicit mapping from occurrence index to matched finding id.
        ``None`` or empty means no occurrences are linked (all unresolved).
    success:
        Whether the attempt succeeded.  Failed attempts are retained with
        no credit (all ratios ``None``, all decisions ``"incorrect"``).
    attempt_score:
        Optional :class:`~evaluation.scoring.AttemptScore` from Phase 5d.1.
        When provided, the scorer cross-checks the case id and success flag,
        validates that all ``matched_ids`` are valid ground-truth finding
        ids, and rejects links to findings outside ``matched_ids``.  Missed
        required findings (in ``unmatched_ids``) remain in the coverage
        denominator.  Without an attempt score, the caller is responsible
        for verifying that links point to valid, matched findings.

    Returns
    -------
    CitationAttemptScore
        Deterministic counts, ratios, per-occurrence decisions, and
        pending reasons.

    Raises
    ------
    CitationScoringError
        If any input fails validation.
    """
    # --- Validate case / truth consistency ---
    _check_case_id(case.id, "case")
    if truth.case_id != case.id:
        raise CitationScoringError(
            f"case id mismatch: case {case.id!r} vs truth {truth.case_id!r}"
        )
    _check_success(success, "attempt")

    # --- Validate evidence ids (no duplicates, no blanks) ---
    seen_evidence: set[str] = set()
    for e in case.evidence:
        if not isinstance(e.id, str) or not e.id.strip():
            raise CitationScoringError(
                f"case: evidence id {e.id!r} must be a non-blank string"
            )
        if e.id in seen_evidence:
            raise CitationScoringError(
                f"case: duplicate evidence id {e.id!r}"
            )
        seen_evidence.add(e.id)

    # --- Validate finding ids (no duplicates, no blanks) ---
    seen_findings: set[str] = set()
    for f in truth.findings:
        if not isinstance(f.id, str) or not f.id.strip():
            raise CitationScoringError(
                f"truth: finding id {f.id!r} must be a non-blank string"
            )
        if f.id in seen_findings:
            raise CitationScoringError(
                f"truth: duplicate finding id {f.id!r}"
            )
        seen_findings.add(f.id)

    # --- Validate supporting_evidence_ids reference supplied evidence ---
    for f in truth.findings:
        for eid in f.supporting_evidence_ids:
            if eid not in seen_evidence:
                raise CitationScoringError(
                    f"truth: finding {f.id!r} references evidence id "
                    f"{eid!r} which is not in the public case"
                )

    # --- Build lookup structures ---
    supplied_ids = set(seen_evidence)
    finding_by_id = {f.id: f for f in truth.findings}
    valid_finding_ids = set(finding_by_id)

    # --- Validate links (before attempt_score so malformed links raise
    #     CitationScoringError, not IndexError/TypeError) ---
    n_occ = len(extraction.occurrences)
    link_map = _check_links(links, n_occ, valid_finding_ids, "attempt")

    # --- Validate attempt_score if provided ---
    if attempt_score is not None:
        if attempt_score.case_id != case.id:
            raise CitationScoringError(
                f"attempt_score: case id {attempt_score.case_id!r} does not "
                f"match case {case.id!r}"
            )
        if attempt_score.success != success:
            raise CitationScoringError(
                f"attempt_score: success={attempt_score.success} does not "
                f"match success={success}"
            )
        for mid in attempt_score.matched_ids:
            if mid not in valid_finding_ids:
                raise CitationScoringError(
                    f"attempt_score: matched id {mid!r} is not a valid "
                    f"finding id in the ground truth"
                )
        matched_set = set(attempt_score.matched_ids)
        for idx, fid in link_map.items():
            if fid not in matched_set:
                raise CitationScoringError(
                    f"attempt_score: link at index {idx} points to "
                    f"finding {fid!r} which is not in matched_ids"
                )

    # --- Failed attempt: no credit, all decisions incorrect ---
    if not success:
        decisions = tuple(
            CitationDecision(
                occurrence_index=i,
                raw=occ.raw,
                start=occ.start,
                end=occ.end,
                finding_id=link_map.get(i),
                decision="incorrect",
                reason="failed attempt: no credit",
            )
            for i, occ in enumerate(extraction.occurrences)
        )
        total_required = sum(
            1 for f in truth.findings if f.citation_required
        )
        return CitationAttemptScore(
            case_id=case.id,
            success=False,
            correct_pairs=0,
            assessable_pairs=0,
            correctness=None,
            correct_findings=0,
            required_findings=0,
            coverage=None,
            pending=False,
            provisional=False,
            pending_reasons=(),
            pending_occurrences=0,
            pending_pairs=0,
            total_required_findings=total_required,
            decisions=decisions,
        )

    # --- Score each occurrence ---
    decisions: list[CitationDecision] = []
    pending_reasons: list[str] = []
    correct_pair_keys: set[tuple[str, str]] = set()
    assessable_pair_keys: set[tuple[str, str]] = set()
    correct_finding_ids: set[str] = set()
    pending_pair_keys: set[tuple[str, str]] = set()
    pending_occurrence_count = 0

    for i, occ in enumerate(extraction.occurrences):
        fid = link_map.get(i)
        finding = finding_by_id.get(fid) if fid is not None else None

        # Determine decision and reason.
        if occ.status == "recognised" and occ.parsed_id is not None:
            pid = occ.parsed_id

            if fid is None:
                # Unresolved recognised link: pending.
                decision = "pending"
                reason = (
                    f"recognised id {pid!r} has no linked finding; "
                    "unresolved link"
                )
                pending_reasons.append(reason)
                pending_pair_keys.add(("__unlinked__", pid))
                pending_occurrence_count += 1
            elif finding is None:
                # Should not happen (validated above), but guard.
                decision = "incorrect"
                reason = f"linked finding id {fid!r} not found in ground truth"
            elif finding.manual_review:
                # Manual-review finding: pending.
                decision = "pending"
                reason = (
                    f"finding {fid!r} has manual_review flag: pending"
                )
                pending_reasons.append(reason)
                pending_pair_keys.add((fid, pid))
                pending_occurrence_count += 1
            elif pid not in supplied_ids:
                # Recognised by extraction but not supplied to this case.
                decision = "incorrect"
                reason = (
                    f"recognised id {pid!r} was not supplied to this case"
                )
            elif pid not in finding.supporting_evidence_ids:
                # Genuine id used against the wrong finding.
                decision = "incorrect"
                reason = (
                    f"recognised id {pid!r} is not in supporting_evidence_ids "
                    f"of finding {fid!r}"
                )
            else:
                # Correct.
                decision = "correct"
                reason = (
                    f"recognised id {pid!r} is in supporting_evidence_ids "
                    f"of finding {fid!r}"
                )
                # Deduplicate by (finding, parsed id).
                key = (fid, pid)
                assessable_pair_keys.add(key)
                correct_pair_keys.add(key)
                correct_finding_ids.add(fid)
        elif occ.status == "ambiguous":
            # Ambiguous: pending.
            decision = "pending"
            reason = f"ambiguous reference {occ.raw!r}; {occ.reason}"
            pending_reasons.append(reason)
            if fid is not None:
                pending_pair_keys.add((fid, occ.raw))
            else:
                pending_pair_keys.add(("__unlinked__", occ.raw))
            pending_occurrence_count += 1
        else:
            # Unknown or malformed: incorrect.
            decision = "incorrect"
            reason = (
                f"{occ.status} reference {occ.raw!r}; {occ.reason}"
            )
            # Deduplicate by (finding, raw text) when no parsed id.
            if fid is not None:
                key = (fid, occ.raw)
                assessable_pair_keys.add(key)
            # Unknown/malformed with no link: still assessable as incorrect.
            # Use a sentinel finding key to keep them in the denominator.
            else:
                key = ("__unlinked__", occ.raw)
                assessable_pair_keys.add(key)

        # The verified fix: recognised citations linked to the wrong finding
        # are incorrect but must be in the assessable denominator.
        if decision == "incorrect" and occ.status == "recognised" and occ.parsed_id is not None:
            assessable_pair_keys.add((fid, occ.parsed_id))

        decisions.append(
            CitationDecision(
                occurrence_index=i,
                raw=occ.raw,
                start=occ.start,
                end=occ.end,
                finding_id=fid,
                decision=decision,
                reason=reason,
            )
        )

    # --- Manual-review findings: pending (one consistent reason per finding) ---
    for finding in truth.findings:
        if finding.manual_review:
            reason = (
                f"finding {finding.id!r} has manual_review flag: pending"
            )
            if reason not in pending_reasons:
                pending_reasons.append(reason)

    # --- Deduplicate pending reasons in first-seen order ---
    seen_reasons: set[str] = set()
    unique_pending_reasons: list[str] = []
    for r in pending_reasons:
        if r not in seen_reasons:
            seen_reasons.add(r)
            unique_pending_reasons.append(r)

    # --- Compute counts and ratios ---
    correct_pairs = len(correct_pair_keys)
    assessable_pairs = len(assessable_pair_keys)
    correctness = (
        correct_pairs / assessable_pairs if assessable_pairs > 0 else None
    )

    required_findings = [f for f in truth.findings if f.citation_required]
    n_required = len(required_findings)
    correct_findings = sum(
        1 for f in required_findings if f.id in correct_finding_ids
    )
    coverage = correct_findings / n_required if n_required > 0 else None

    pending = bool(unique_pending_reasons)
    provisional = pending

    return CitationAttemptScore(
        case_id=case.id,
        success=True,
        correct_pairs=correct_pairs,
        assessable_pairs=assessable_pairs,
        correctness=correctness,
        correct_findings=correct_findings,
        required_findings=n_required,
        coverage=coverage,
        pending=pending,
        provisional=provisional,
        pending_reasons=tuple(unique_pending_reasons),
        pending_occurrences=pending_occurrence_count,
        pending_pairs=len(pending_pair_keys),
        total_required_findings=n_required,
        decisions=tuple(decisions),
    )
