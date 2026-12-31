"""Deterministic finding scoring for Phase 5d.1 (offline, stdlib + dataclasses).

Pure functions only: score one attempt, aggregate a case across repetitions,
and compute overall micro scores for one configuration. Ground truth is used
exclusively for matching and counting; no inference, parsing of raw prose,
network, JSON loading, citation assessment or reporting happens here.

Matching rules
--------------
* A claim matches a finding only when its normalised text equals the
  finding's normalised ``canonical_text`` or one of its normalised
  ``accepted_aliases`` (same lowercase + whitespace normalisation as the
  dataset loader). No keyword, substring or fuzzy matching.
* One claim matches at most one finding id. A claim matching two or more
  findings (canonical/alias collision) is flagged for review, never counted.
* Equivalent claims are deduplicated by matched finding id within an attempt;
  repeated unsupported claims are deduplicated by normalised text.
* Repetitions are always kept distinct.

Counting rules
--------------
* TP: each unique confirmed match (one per matched finding id per attempt).
* FP: each distinct confirmed incorrect or unsupported assertion per attempt.
* FN: each expected finding never matched in that attempt.
* Unrecognised paraphrases are never auto-counted; they go to review.
* Failed attempts: no predictions, all expected findings count as FN.
* Abstaining on a benign/insufficient-evidence case is not a TP.
* Attempts with manual review flags or unresolved claims are retained and
  marked pending; final metrics are withheld until resolved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence, Tuple, Union

from evaluation.dataset_loader import DatasetError, Finding, GroundTruth

__all__ = [
    "ScoringError",
    "AttemptInput",
    "AttemptScore",
    "CaseScore",
    "OverallScore",
    "score_attempt",
    "aggregate_case",
    "overall_micro_scores",
]


class ScoringError(ValueError):
    """Raised for any scoring input validation failure."""


def _normalize(text: str) -> str:
    """Same lowercase + whitespace normalisation as the dataset loader."""
    return " ".join(text.lower().split())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ScoringError(message)


def _check_case_id(case_id: Any, context: str) -> str:
    if not isinstance(case_id, str) or not case_id.strip():
        raise ScoringError(f"{context}: case_id must be a non-blank string")
    return case_id


def _check_repetition(repetition: Any, context: str) -> int:
    # bool is a subclass of int; reject it explicitly.
    if isinstance(repetition, bool) or not isinstance(repetition, int) or repetition <= 0:
        raise ScoringError(f"{context}: repetition must be a positive int, got {repetition!r}")
    return repetition


def _check_claims(claims: Any, context: str) -> tuple[str, ...]:
    if not isinstance(claims, (list, tuple)):
        raise ScoringError(f"{context}: claims must be a list or tuple of strings")
    out: list[str] = []
    for i, claim in enumerate(claims):
        if not isinstance(claim, str) or not claim.strip():
            raise ScoringError(
                f"{context}: claims[{i}] must be a non-blank string, got {claim!r}"
            )
        out.append(claim)
    return tuple(out)


def _check_success(success: Any, context: str) -> bool:
    if not isinstance(success, bool):
        raise ScoringError(f"{context}: success must be a bool, got {success!r}")
    return success


@dataclass(frozen=True)
class AttemptInput:
    """Structured, already-classified claims for one attempt of one case.

    ``asserted``: claims classified as asserted findings.
    ``unsupported``: claims classified as explicitly unsupported findings.
    ``unresolved``: claims that could not be classified (paraphrases etc.).
    """

    case_id: str
    repetition: int
    success: bool
    asserted: tuple[str, ...] = ()
    unsupported: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_case_id(self.case_id, "attempt")
        _check_repetition(self.repetition, "attempt")
        _check_success(self.success, "attempt")
        object.__setattr__(self, "asserted", _check_claims(self.asserted, "attempt"))
        object.__setattr__(self, "unsupported", _check_claims(self.unsupported, "attempt"))
        object.__setattr__(self, "unresolved", _check_claims(self.unresolved, "attempt"))


@dataclass(frozen=True)
class AttemptScore:
    """Deterministic TP/FP/FN counts and audit trail for one attempt."""

    case_id: str
    repetition: int
    success: bool
    tp: int
    fp: int
    fn: int
    matched_ids: tuple[str, ...]
    unmatched_ids: tuple[str, ...]
    unsupported_claims: tuple[str, ...]
    review_reasons: tuple[str, ...]
    pending: bool


@dataclass(frozen=True)
class CaseScore:
    """Aggregated counts for one case across its repetitions."""

    case_id: str
    repetitions: int
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    pending: bool
    attempts: tuple[AttemptScore, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class OverallScore:
    """Micro scores for one configuration (summed counts, then ratios)."""

    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    pending: bool
    cases: tuple[CaseScore, ...] = field(default=(), compare=False)


def _finding_targets(finding: Finding) -> dict[str, str]:
    """Map normalised text -> finding id for canonical + aliases."""
    targets: dict[str, str] = {}
    for text in (finding.canonical_text, *finding.accepted_aliases):
        targets[_normalize(text)] = finding.id
    return targets


def _match_claim(
    claim: str,
    truth: GroundTruth,
    targets_by_finding: dict[str, dict[str, str]],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return (matched finding ids, review reasons) for one claim.

    A claim matching zero findings is an unrecognised paraphrase (review).
    A claim matching exactly one finding is a confirmed match.
    A claim matching two or more findings is ambiguous (review).
    """
    norm = _normalize(claim)
    matched: list[str] = []
    for finding in truth.findings:
        if norm in targets_by_finding[finding.id]:
            matched.append(finding.id)
    if not matched:
        return (), (f"unrecognised claim {claim!r}: no exact canonical/alias match",)
    if len(matched) > 1:
        return (), (
            f"ambiguous claim {claim!r}: matches multiple findings {sorted(matched)}",
        )
    return (matched[0],), ()


def _precision(tp: int, fp: int) -> float | None:
    denom = tp + fp
    return tp / denom if denom > 0 else None


def _recall(tp: int, fn: int) -> float | None:
    denom = tp + fn
    return tp / denom if denom > 0 else None


def _f1(tp: int, fp: int, fn: int) -> float | None:
    denom = 2 * tp + fp + fn
    return (2 * tp) / denom if denom > 0 else None


def _check_cross_group_claims(attempt: AttemptInput) -> None:
    """Raise ScoringError if the same normalised claim appears in more than
    one of asserted / unsupported / unresolved groups.
    Repeats *within* a single group are allowed (deduplicated later)."""
    groups = {
        "asserted": {_normalize(c) for c in attempt.asserted},
        "unsupported": {_normalize(c) for c in attempt.unsupported},
        "unresolved": {_normalize(c) for c in attempt.unresolved},
    }
    all_norms = set().union(*groups.values())
    for norm in all_norms:
        present_in = [name for name, s in groups.items() if norm in s]
        if len(present_in) > 1:
            raise ScoringError(
                f"claim {norm!r} appears in both {present_in[0]} and {present_in[1]}"
            )


def score_attempt(attempt: AttemptInput, truth: GroundTruth) -> AttemptScore:
    """Score one attempt against the case's ground truth.

    Pure function: inputs are not mutated; output is deterministic.
    """
    if truth.case_id != attempt.case_id:
        raise ScoringError(
            f"case id mismatch: attempt {attempt.case_id!r} vs truth {truth.case_id!r}"
        )

    # Reject the same normalised claim appearing in multiple groups.
    _check_cross_group_claims(attempt)

    targets_by_finding = {
        f.id: _finding_targets(f) for f in truth.findings
    }

    review_reasons: list[str] = []
    matched_ids: list[str] = []
    unmatched_ids: list[str] = []
    seen_matched: set[str] = set()

    if not attempt.success:
        # Failed attempt: no predictions allowed, all expected findings missed.
        if attempt.asserted or attempt.unsupported or attempt.unresolved:
            raise ScoringError(
                "failed attempt must not contain any claims "
                "(asserted, unsupported, or unresolved)"
            )
        return AttemptScore(
            case_id=attempt.case_id,
            repetition=attempt.repetition,
            success=False,
            tp=0,
            fp=0,
            fn=len(truth.findings),
            matched_ids=(),
            unmatched_ids=tuple(f.id for f in truth.findings),
            unsupported_claims=(),
            review_reasons=(),
            pending=False,
        )

    # Successful attempt: match asserted claims.
    # Deduplicate review reasons by normalised claim (first wording wins).
    seen_asserted_norm: set[str] = set()
    for claim in attempt.asserted:
        norm = _normalize(claim)
        if norm in seen_asserted_norm:
            continue
        seen_asserted_norm.add(norm)
        matched, reasons = _match_claim(claim, truth, targets_by_finding)
        review_reasons.extend(reasons)
        if matched:
            fid = matched[0]
            if fid in seen_matched:
                # Equivalent claim already counted for this finding id.
                continue
            seen_matched.add(fid)
            matched_ids.append(fid)
        # Unrecognised claims stay in review_reasons only; unmatched_ids
        # is computed below as missed expected finding ids in GT order.

    # Unsupported claims: deduplicate by normalised text.
    seen_unsupported: set[str] = set()
    unsupported_claims: list[str] = []
    for claim in attempt.unsupported:
        norm = _normalize(claim)
        if norm in seen_unsupported:
            continue
        seen_unsupported.add(norm)
        unsupported_claims.append(claim)

    # Unresolved claims: always review, never auto-counted.
    # Deduplicate by normalised text, preserving first wording and order.
    seen_unresolved: set[str] = set()
    for claim in attempt.unresolved:
        norm = _normalize(claim)
        if norm in seen_unresolved:
            continue
        seen_unresolved.add(norm)
        review_reasons.append(f"unresolved claim {claim!r}: needs review before counting")

    # Manual review flags on findings: honour them.
    for finding in truth.findings:
        if finding.manual_review:
            review_reasons.append(
                f"finding {finding.id!r} has manual_review flag: pending"
            )

    tp = len(matched_ids)
    fp = len(unsupported_claims)
    # FN: missed expected finding ids in ground truth order.
    unmatched_ids = [f.id for f in truth.findings if f.id not in seen_matched]
    fn = len(unmatched_ids)
    pending = bool(review_reasons)

    return AttemptScore(
        case_id=attempt.case_id,
        repetition=attempt.repetition,
        success=True,
        tp=tp,
        fp=fp,
        fn=fn,
        matched_ids=tuple(matched_ids),
        unmatched_ids=tuple(unmatched_ids),
        unsupported_claims=tuple(unsupported_claims),
        review_reasons=tuple(review_reasons),
        pending=pending,
    )


def aggregate_case(
    case_id: str,
    attempts: Union[Mapping[int, AttemptInput], Sequence[Tuple[int, AttemptInput]]],
    truth: GroundTruth,
) -> CaseScore:
    """Aggregate a case's attempts across repetitions.

    ``attempts`` is either a Mapping[int, AttemptInput] or a sequence of
    (repetition, AttemptInput) pairs. Duplicate (case_id, repetition)
    records are rejected before any dict is built. Repetitions are kept
    distinct; counts are summed before any ratio is computed.
    """
    if truth.case_id != case_id:
        raise ScoringError(
            f"case id mismatch: {case_id!r} vs truth {truth.case_id!r}"
    )
    if not attempts:
        raise ScoringError(f"case {case_id!r}: at least one attempt is required")

    # Normalise to a list of (rep, attempt) pairs, validating keys.
    pairs: list[tuple[int, AttemptInput]]
    if isinstance(attempts, Mapping):
        pairs = [(k, v) for k, v in attempts.items()]
    else:
        if not isinstance(attempts, (list, tuple)):
            raise ScoringError(
                f"case {case_id!r}: attempts must be a Mapping or sequence of pairs"
            )
        pairs = []
        for item in attempts:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ScoringError(
                    f"case {case_id!r}: each pair must be (repetition, AttemptInput)"
                )
            pairs.append((item[0], item[1]))

    # Validate keys and reject duplicates before building a dict.
    seen_reps: set[int] = set()
    for rep, attempt in pairs:
        _check_repetition(rep, f"case {case_id!r}")
        if not isinstance(attempt, AttemptInput):
            raise ScoringError(
                f"case {case_id!r}: value must be AttemptInput, got {type(attempt).__name__}"
            )
        if rep in seen_reps:
            raise ScoringError(f"case {case_id!r}: duplicate repetition {rep}")
        seen_reps.add(rep)

    scored: list[AttemptScore] = []
    for rep, attempt in sorted(pairs, key=lambda p: p[0]):
        if attempt.case_id != case_id:
            raise ScoringError(
                f"case id mismatch: attempt {attempt.case_id!r} vs case {case_id!r}"
            )
        if attempt.repetition != rep:
            raise ScoringError(
                f"repetition mismatch: key {rep} vs attempt.repetition {attempt.repetition}"
            )
        scored.append(score_attempt(attempt, truth))

    tp = sum(a.tp for a in scored)
    fp = sum(a.fp for a in scored)
    fn = sum(a.fn for a in scored)
    pending = any(a.pending for a in scored)

    if pending:
        # Withhold final metrics until all pending attempts are resolved.
        precision = recall = f1 = None
    else:
        precision = _precision(tp, fp)
        recall = _recall(tp, fn)
        f1 = _f1(tp, fp, fn)

    return CaseScore(
        case_id=case_id,
        repetitions=len(scored),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        pending=pending,
        attempts=tuple(scored),
    )


def overall_micro_scores(
    case_scores: Union[Mapping[str, CaseScore], Sequence[Tuple[str, CaseScore]]],
) -> OverallScore:
    """Compute micro scores for one configuration.

    ``case_scores`` is either a Mapping[str, CaseScore] or a sequence of
    (case_id, CaseScore) pairs. Duplicate case ids are rejected before
    any dict is built. Counts are summed across all cases before ratios
    are computed. Precision = TP/(TP+FP), Recall = TP/(TP+FN),
    F1 = 2TP/(2TP+FP+FN). Each undefined denominator independently
    yields None. Zero is retained when the denominator is defined.
    If any case is pending, the overall score is pending and final
    metrics are withheld (all three ratios are None).
    """
    if not case_scores:
        raise ScoringError("at least one case score is required")

    # Normalise to a list of (cid, cs) pairs.
    pairs: list[tuple[str, CaseScore]]
    if isinstance(case_scores, Mapping):
        pairs = [(k, v) for k, v in case_scores.items()]
    else:
        if not isinstance(case_scores, (list, tuple)):
            raise ScoringError(
                "case_scores must be a Mapping or sequence of (case_id, CaseScore) pairs"
            )
        pairs = []
        for item in case_scores:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ScoringError(
                    "each pair must be (case_id, CaseScore)"
                )
            pairs.append((item[0], item[1]))

    # Validate keys, check case_id match, and reject duplicates.
    seen_ids: set[str] = set()
    for cid, cs in pairs:
        if not isinstance(cid, str) or not cid.strip():
            raise ScoringError(f"case id must be a non-blank string, got {cid!r}")
        if not isinstance(cs, CaseScore):
            raise ScoringError(
                f"value must be CaseScore, got {type(cs).__name__}"
            )
        if cid in seen_ids:
            raise ScoringError(f"duplicate case id {cid!r}")
        if cs.case_id != cid:
            raise ScoringError(
                f"case id mismatch: key {cid!r} vs CaseScore.case_id {cs.case_id!r}"
            )
        seen_ids.add(cid)

    # Build sorted list for deterministic output.
    sorted_pairs = sorted(pairs, key=lambda p: p[0])

    tp = sum(cs.tp for _, cs in sorted_pairs)
    fp = sum(cs.fp for _, cs in sorted_pairs)
    fn = sum(cs.fn for _, cs in sorted_pairs)
    pending = any(cs.pending for _, cs in sorted_pairs)

    if pending:
        # Withhold final metrics until all pending cases are resolved.
        precision = recall = f1 = None
    else:
        precision = _precision(tp, fp)
        recall = _recall(tp, fn)
        f1 = _f1(tp, fp, fn)

    return OverallScore(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        pending=pending,
        cases=tuple(cs for _, cs in sorted_pairs),
    )
