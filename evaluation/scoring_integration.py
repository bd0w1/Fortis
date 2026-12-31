"""Phase 5d.3 — offline scoring of previously exported development responses.

Pure, deterministic entry point :func:`score_export` takes a Phase 5c.4 JSON
export (baseline A, development split) and a separately validated
:class:`~evaluation.dataset_loader.Dataset`, and returns a structured result
containing per-attempt extraction audits + scores, per-case scores across
repetitions, and overall micro-averaged TP/FP/FN/precision/recall/F1.

Design goals
------------
* **No inference, no LLM, no network.**  Only the already-recorded raw
  responses are re-read; :func:`~evaluation.extraction.extract_claims`
  (rule-based) and :func:`~evaluation.scoring.score_attempt` /
  :func:`~evaluation.scoring.aggregate_case` /
  :func:`~evaluation.scoring.overall_micro_scores` are reused verbatim.
* **Strict validation before any scoring.**  Malformed JSON, duplicate JSON
  keys, missing/unexpected fields, invalid types (including booleans used as
  integers), non-finite numbers, inconsistent success/response/error
  combinations, and metadata mismatches are all rejected with clear errors
  that never expose raw responses or ground truth.
* **Duplicates detected before lookup dicts are built.**  Duplicate
  (case_id, repetition) pairs are rejected before any per-case dictionary is
  constructed.
* **Deterministic, read-only.**  The export file is never modified and no
  results are written to disk.  Repeated calls on the same input produce
  identical results.
* **Baseline A development exports only.**  Configurations B and C,
  citations, additional reliability metrics, and CSV reporting are deferred.

This module imports no Fortis application modules beyond the evaluation
package and creates no files on import.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation.config import BASELINE_COMMIT, REFERENCE_MODEL
from evaluation.dataset_loader import Dataset
from evaluation.extraction import AuditEntry, extract_claims
from evaluation.scoring import (
    AttemptInput,
    AttemptScore,
    CaseScore,
    OverallScore,
    aggregate_case,
    overall_micro_scores,
    score_attempt,
)

__all__ = [
    "ScoringIntegrationError",
    "AttemptRecord",
    "CaseRecord",
    "ScoreExportResult",
    "score_export",
]


class ScoringIntegrationError(ValueError):
    """Raised for any export-validation or integration failure.

    Messages are deliberately generic: they never include raw response text
    or ground-truth content.
    """


# ---------------------------------------------------------------------------
# Result dataclasses (deterministic, frozen, ordered)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttemptRecord:
    """Extraction audit + score for one attempt of one case.

    ``audit`` preserves the ordered extraction audit trail (raw offsets and
    classification reasons).  ``score`` is the scorer's
    :class:`~evaluation.scoring.AttemptScore`.  ``pending`` and
    ``review_reasons`` are preserved from the scorer.
    """

    case_id: str
    repetition: int
    success: bool
    audit: tuple[AuditEntry, ...]
    score: AttemptScore
    pending: bool
    review_reasons: tuple[str, ...]


@dataclass(frozen=True)
class CaseRecord:
    """Per-case score across its repetitions, with each attempt identifiable."""

    case_id: str
    repetitions: int
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    pending: bool
    attempts: tuple[AttemptRecord, ...]


@dataclass(frozen=True)
class ScoreExportResult:
    """Deterministic structured result for one scored export.

    ``run`` carries the export's run metadata (schema version, baseline,
    reference commit, split, dataset version/fingerprint, reference model,
    repetition count, case ids, total attempts, raw-response review flag).
    ``cases`` is ordered by case id.  ``overall`` is the micro-averaged
    score.  ``pending`` is True when any case is pending (final metrics
    withheld).
    """

    run: dict[str, Any]
    cases: tuple[CaseRecord, ...]
    overall: OverallScore
    pending: bool


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ScoringIntegrationError(message)


def _is_true_int(value: Any) -> bool:
    """True when *value* is a true int (bool is a subclass of int; reject it)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    """True when *value* is a finite real number (int or float, not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a dict from JSON pairs, raising on any duplicate key."""
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ScoringIntegrationError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _read_export_json(path: Path) -> dict[str, Any]:
    """Read and parse the export file, rejecting duplicate JSON keys."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ScoringIntegrationError(f"cannot read export file: {exc}") from exc
    try:
        data = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ScoringIntegrationError(f"invalid JSON in export file: {exc}") from exc
    if not isinstance(data, dict):
        raise ScoringIntegrationError(
            "export file must contain a JSON object at the top level"
        )
    return data


# ---------------------------------------------------------------------------
# Metadata validation
# ---------------------------------------------------------------------------

# The exact top-level keys expected in a Phase 5c.4 export.
_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    (
        "schema_version",
        "baseline",
        "baseline_reference_commit",
        "split",
        "dataset_version",
        "dataset_fingerprint",
        "reference_model",
        "repetition_count",
        "case_ids",
        "total_attempts",
        "raw_response_review_required",
        "attempts",
    )
)

# The exact per-attempt keys expected.
_ATTEMPT_KEYS: frozenset[str] = frozenset(
    (
        "repetition",
        "case_id",
        "response",
        "latency_seconds",
        "success",
        "error",
        "evidence_ids",
    )
)


def _validate_metadata(export: dict[str, Any], dataset: Dataset) -> None:
    """Validate the export's top-level metadata against the dataset and config.

    Checks:
    * exact top-level key set (no missing, no unexpected).
    * schema_version is the Phase 5c.4 version.
    * baseline is A and the reference commit matches config.
    * split is development.
    * dataset_version and dataset_fingerprint match the validated dataset.
    * reference_model matches the config reference model.
    * repetition_count is a positive true int.
    * case_ids is a non-empty list of unique non-blank strings, all present
      in the dataset's development split.
    * total_attempts equals repetition_count * len(case_ids).
    * raw_response_review_required is True.
    """
    # Exact key set.
    keys = set(export)
    missing = _TOP_LEVEL_KEYS - keys
    if missing:
        raise ScoringIntegrationError(f"export missing top-level keys: {sorted(missing)}")
    unexpected = keys - _TOP_LEVEL_KEYS
    if unexpected:
        raise ScoringIntegrationError(
            f"export has unexpected top-level keys: {sorted(unexpected)}"
        )

    # schema_version.
    _require(
        export["schema_version"] == "5c.4",
        f"schema_version must be '5c.4', got {export['schema_version']!r}",
    )

    # baseline + reference commit.
    _require(
        export["baseline"] == "A",
        f"baseline must be 'A', got {export['baseline']!r}",
    )
    _require(
        "A" in BASELINE_COMMIT,
        "baseline A is not in BASELINE_COMMIT",
    )
    _require(
        export["baseline_reference_commit"] == BASELINE_COMMIT["A"],
        f"baseline_reference_commit must be {BASELINE_COMMIT['A']!r}, "
        f"got {export['baseline_reference_commit']!r}",
    )

    # split.
    _require(
        export["split"] == "development",
        f"split must be 'development', got {export['split']!r}",
    )

    # dataset version + fingerprint.
    _require(
        export["dataset_version"] == dataset.version,
        f"dataset_version must be {dataset.version!r}, "
        f"got {export['dataset_version']!r}",
    )
    _require(
        export["dataset_fingerprint"] == dataset.fingerprint,
        "dataset_fingerprint does not match the validated dataset",
    )

    # reference model.
    _require(
        export["reference_model"] == REFERENCE_MODEL,
        f"reference_model must be {REFERENCE_MODEL!r}, "
        f"got {export['reference_model']!r}",
    )

    # repetition_count.
    rep_count = export["repetition_count"]
    _require(
        _is_true_int(rep_count) and rep_count > 0,
        f"repetition_count must be a positive int, got {rep_count!r}",
    )

    # case_ids.
    case_ids = export["case_ids"]
    _require(
        isinstance(case_ids, list) and len(case_ids) > 0,
        "case_ids must be a non-empty list",
    )
    for i, cid in enumerate(case_ids):
        _require(
            isinstance(cid, str) and cid.strip() != "",
            f"case_ids[{i}] must be a non-blank string, got {cid!r}",
        )
    _require(
        len(case_ids) == len(set(case_ids)),
        "case_ids contain duplicates",
    )

    # Every case id must be a development case in the dataset.
    dev_ids = {c.id for c in dataset.cases if c.split == "development"}
    for cid in case_ids:
        _require(
            cid in dev_ids,
            f"case id {cid!r} is not a development case in the dataset",
        )

    # The export must cover every development case in the dataset.
    missing_dev = dev_ids - set(case_ids)
    _require(
        not missing_dev,
        f"export does not cover all development cases; missing: {sorted(missing_dev)}",
    )

    # total_attempts.
    expected_total = rep_count * len(case_ids)
    _require(
        _is_true_int(export["total_attempts"]) and export["total_attempts"] == expected_total,
        f"total_attempts must equal repetition_count * len(case_ids) "
        f"({expected_total}), got {export['total_attempts']!r}",
    )

    # raw_response_review_required.
    _require(
        export["raw_response_review_required"] is True,
        "raw_response_review_required must be True",
    )


# ---------------------------------------------------------------------------
# Attempt validation
# ---------------------------------------------------------------------------


def _validate_attempt(
    index: int,
    attempt: Any,
    case_ids: list[str],
    rep_count: int,
    seen: set[tuple[int, str]],
    dataset: Dataset,
) -> None:
    """Validate one attempt record and register its (repetition, case_id).

    Checks:
    * exact key set (no missing, no unexpected).
    * repetition is a positive true int in 1..rep_count.
    * case_id is a non-blank string present in the manifest.
    * response is str or None.
    * latency_seconds is a finite non-negative number (not bool).
    * success is a bool.
    * error is str or None.
    * success/response/error are mutually consistent:
        - success True  -> error is None.
        - success False -> error is a non-blank string.
    * evidence_ids is a list of strings.
    * (repetition, case_id) is not a duplicate.
    """
    ctx = f"attempts[{index}]"
    _require(isinstance(attempt, dict), f"{ctx} must be an object")

    keys = set(attempt)
    missing = _ATTEMPT_KEYS - keys
    if missing:
        raise ScoringIntegrationError(f"{ctx} missing keys: {sorted(missing)}")
    unexpected = keys - _ATTEMPT_KEYS
    if unexpected:
        raise ScoringIntegrationError(f"{ctx} unexpected keys: {sorted(unexpected)}")

    rep = attempt["repetition"]
    _require(
        _is_true_int(rep) and 1 <= rep <= rep_count,
        f"{ctx} repetition must be a positive int in 1..{rep_count}, got {rep!r}",
    )

    cid = attempt["case_id"]
    _require(
        isinstance(cid, str) and cid.strip() != "",
        f"{ctx} case_id must be a non-blank string, got {cid!r}",
    )
    _require(
        cid in case_ids,
        f"{ctx} case_id {cid!r} is not in the export manifest",
    )

    response = attempt["response"]
    _require(
        response is None or isinstance(response, str),
        f"{ctx} response must be str or None, got {type(response).__name__}",
    )

    latency = attempt["latency_seconds"]
    _require(
        _is_finite_number(latency) and latency >= 0,
        f"{ctx} latency_seconds must be a finite non-negative number, got {latency!r}",
    )

    success = attempt["success"]
    _require(
        isinstance(success, bool),
        f"{ctx} success must be a bool, got {type(success).__name__}",
    )

    error = attempt["error"]
    _require(
        error is None or isinstance(error, str),
        f"{ctx} error must be str or None, got {type(error).__name__}",
    )

    # success/response/error consistency.
    if success:
        _require(
            error is None,
            f"{ctx} succeeded but carries an error",
        )
        _require(
            isinstance(response, str) and response.strip() != "",
            f"{ctx} succeeded but response is not a non-blank string",
        )
    else:
        _require(
            isinstance(error, str) and error.strip() != "",
            f"{ctx} failed without a valid error detail",
        )

    evidence_ids = attempt["evidence_ids"]
    _require(
        isinstance(evidence_ids, list) and all(isinstance(e, str) for e in evidence_ids),
        f"{ctx} evidence_ids must be a list of str",
    )
    # Validate evidence_ids against the actual evidence for this case.
    public_case = dataset.public_case(cid)
    valid_evidence_ids = {e.id for e in public_case.evidence}
    for eid in evidence_ids:
        _require(
            eid in valid_evidence_ids,
            f"{ctx} evidence_ids contains {eid!r} which is not evidence for case {cid!r}",
        )
    seen_evidence: set[str] = set()
    for eid in evidence_ids:
        _require(
            eid not in seen_evidence,
            f"{ctx} evidence_ids contains duplicate id {eid!r}",
        )
        seen_evidence.add(eid)
    if not evidence_ids:
        _require(
            not valid_evidence_ids,
            f"{ctx} evidence_ids is empty but case {cid!r} has evidence",
        )
    _require(
        seen_evidence == valid_evidence_ids,
        f"{ctx} evidence_ids missing required evidence",
    )

    key = (rep, cid)
    _require(
        key not in seen,
        f"duplicate attempt for repetition {rep}, case {cid!r}",
    )
    seen.add(key)


def _validate_attempts(
    attempts: Any,
    case_ids: list[str],
    rep_count: int,
    dataset: Dataset,
) -> list[dict[str, Any]]:
    """Validate the full attempts list and return it in a deterministic order.

    Duplicates are detected before any per-case lookup dict is built.
    Every (repetition, case_id) pair must appear exactly once.
    """
    _require(
        isinstance(attempts, list),
        "attempts must be a list",
    )
    expected_total = rep_count * len(case_ids)
    _require(
        len(attempts) == expected_total,
        f"expected {expected_total} attempts, found {len(attempts)}",
    )

    seen: set[tuple[int, str]] = set()
    for i, attempt in enumerate(attempts):
        _validate_attempt(i, attempt, case_ids, rep_count, seen, dataset)

    # Completeness: every (rep, case) pair present exactly once.
    expected_pairs = {(rep, cid) for rep in range(1, rep_count + 1) for cid in case_ids}
    _require(
        seen == expected_pairs,
        "attempts do not cover every (repetition, case_id) pair exactly once",
    )

    # Deterministic order: sort by (repetition, case_id).
    return sorted(attempts, key=lambda a: (a["repetition"], a["case_id"]))


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _score_attempt_record(
    attempt: dict[str, Any],
    dataset: Dataset,
) -> AttemptRecord:
    """Extract claims and score one attempt against its ground truth.

    Only case_id, repetition, success, and response are passed to
    :func:`~evaluation.extraction.extract_claims`.  The resulting
    :class:`~evaluation.scoring.AttemptInput` is matched to the correct
    ground truth by case id for scoring only.
    """
    case_id = attempt["case_id"]
    repetition = attempt["repetition"]
    success = attempt["success"]
    response = attempt["response"]

    # Extract claims (rule-based, no LLM).
    extraction = extract_claims(
        case_id=case_id,
        repetition=repetition,
        success=success,
        response=response,
    )

    # Match to ground truth by case id (scoring only).
    truth = dataset.truth(case_id)

    # Score using the existing scorer (reused verbatim).
    score = score_attempt(extraction.attempt, truth)

    return AttemptRecord(
        case_id=case_id,
        repetition=repetition,
        success=success,
        audit=extraction.audit,
        score=score,
        pending=score.pending,
        review_reasons=score.review_reasons,
    )


def _build_case_record(
    case_id: str,
    attempt_records: list[AttemptRecord],
    dataset: Dataset,
    response_by_key: dict[tuple[int, str], str | None],
) -> CaseRecord:
    """Aggregate a case's attempts across repetitions using the existing scorer.

    Reuses :func:`~evaluation.scoring.aggregate_case` verbatim.  The
    per-attempt :class:`~evaluation.scoring.AttemptInput` objects are
    reconstructed from the extraction results so the scorer's own
    deduplication, alias, and pending rules apply exactly as defined.
    """
    truth = dataset.truth(case_id)

    # Reconstruct AttemptInput objects in repetition order.
    pairs: list[tuple[int, AttemptInput]] = []
    for record in sorted(attempt_records, key=lambda r: r.repetition):
        response = response_by_key[(record.repetition, record.case_id)]
        extraction = extract_claims(
            case_id=record.case_id,
            repetition=record.repetition,
            success=record.success,
            response=response,
        )
        pairs.append((record.repetition, extraction.attempt))

    # Aggregate using the existing scorer (reused verbatim).
    case_score = aggregate_case(case_id, pairs, truth)

    return CaseRecord(
        case_id=case_id,
        repetitions=case_score.repetitions,
        tp=case_score.tp,
        fp=case_score.fp,
        fn=case_score.fn,
        precision=case_score.precision,
        recall=case_score.recall,
        f1=case_score.f1,
        pending=case_score.pending,
        attempts=tuple(sorted(attempt_records, key=lambda r: r.repetition)),
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def score_export(
    export_path: str | Path,
    dataset: Dataset,
) -> ScoreExportResult:
    """Score a Phase 5c.4 development export offline.

    Parameters
    ----------
    export_path:
        Path to a Phase 5c.4 JSON export file (baseline A, development split).
        The file is read but never modified.
    dataset:
        A separately validated :class:`~evaluation.dataset_loader.Dataset`.
        Its version, fingerprint, development case ids, and ground truth are
        used for validation and scoring.

    Returns
    -------
    ScoreExportResult
        A deterministic structured result with run metadata, per-attempt
        extraction audits + scores, per-case scores across repetitions, and
        overall micro-averaged TP/FP/FN/precision/recall/F1.

    Raises
    ------
    ScoringIntegrationError
        If the export is malformed, has duplicate keys, missing/unexpected
        fields, invalid types, non-finite numbers, inconsistent
        success/response/error combinations, mismatched metadata, or
        duplicate attempts.  Messages never expose raw responses or ground
        truth.

    Notes
    -----
    * No inference, no LLM, no network, no files written.
    * The export file is never modified.
    * Repeated calls on the same input produce identical results.
    * Configurations B and C, citations, additional reliability metrics, and
      CSV reporting are deferred.
    """
    path = Path(export_path)
    export = _read_export_json(path)

    # Validate metadata against the dataset and config.
    _validate_metadata(export, dataset)

    # Validate attempts (duplicates detected before any lookup dict).
    attempts = _validate_attempts(
        export["attempts"],
        export["case_ids"],
        export["repetition_count"],
        dataset,
    )

    # Build a response lookup for re-extraction (deterministic).
    response_by_key: dict[tuple[int, str], str | None] = {
        (a["repetition"], a["case_id"]): a["response"] for a in attempts
    }

    # Score each attempt.
    records_by_case: dict[str, list[AttemptRecord]] = {}
    for attempt in attempts:
        record = _score_attempt_record(attempt, dataset)
        records_by_case.setdefault(record.case_id, []).append(record)

    # Build per-case records (reusing aggregate_case).
    case_records: list[CaseRecord] = []
    for cid in sorted(records_by_case):
        case_records.append(
            _build_case_record(cid, records_by_case[cid], dataset, response_by_key)
        )

    # Overall micro scores (reusing overall_micro_scores).
    case_scores: list[tuple[str, CaseScore]] = []
    for record in case_records:
        truth = dataset.truth(record.case_id)
        pairs = [
            (r.repetition, _reextract_attempt_input(r, response_by_key))
            for r in record.attempts
        ]
        case_score = aggregate_case(record.case_id, pairs, truth)
        case_scores.append((record.case_id, case_score))

    overall = overall_micro_scores(case_scores)

    # Run metadata (deterministic, from the export).
    run: dict[str, Any] = {
        "schema_version": export["schema_version"],
        "baseline": export["baseline"],
        "baseline_reference_commit": export["baseline_reference_commit"],
        "split": export["split"],
        "dataset_version": export["dataset_version"],
        "dataset_fingerprint": export["dataset_fingerprint"],
        "reference_model": export["reference_model"],
        "repetition_count": export["repetition_count"],
        "case_ids": list(export["case_ids"]),
        "total_attempts": export["total_attempts"],
        "raw_response_review_required": export["raw_response_review_required"],
    }

    return ScoreExportResult(
        run=run,
        cases=tuple(case_records),
        overall=overall,
        pending=overall.pending,
    )


def _reextract_attempt_input(
    record: AttemptRecord,
    response_by_key: dict[tuple[int, str], str | None],
) -> AttemptInput:
    """Re-extract the AttemptInput for a record (deterministic, pure)."""
    response = response_by_key[(record.repetition, record.case_id)]
    extraction = extract_claims(
        case_id=record.case_id,
        repetition=record.repetition,
        success=record.success,
        response=response,
    )
    return extraction.attempt
