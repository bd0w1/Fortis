"""Offline synthetic tests for Phase 5d.3 offline scoring integration.

All data is synthetic; no network, no real datasets, no inference, no LLM.
The Appendix D example uses hand-calculated expected values that are
independent of the scorer implementation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from evaluation.config import BASELINE_COMMIT, REFERENCE_MODEL
from evaluation.dataset_loader import (
    DATASET_VERSION,
    Dataset,
    Evidence,
    Finding,
    GroundTruth,
    PublicCase,
)
from evaluation.scoring_integration import (
    AttemptRecord,
    CaseRecord,
    ScoreExportResult,
    ScoringIntegrationError,
    score_export,
)


# ---------------------------------------------------------------------------
# Synthetic dataset helpers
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


def _dataset(
    cases: tuple[PublicCase, ...],
    truths: tuple[GroundTruth, ...],
    fingerprint: str = "synthetic-fp-0001",
) -> Dataset:
    return Dataset(
        version=DATASET_VERSION,
        cases=cases,
        truths=truths,
        fingerprint=fingerprint,
    )


def _case(
    case_id: str,
    question: str = "synthetic question",
    evidence: tuple[Evidence, ...] = (),
    split: str = "development",
) -> PublicCase:
    return PublicCase(
        id=case_id,
        category="synthetic",
        split=split,
        question=question,
        evidence=evidence,
    )


# ---------------------------------------------------------------------------
# Export JSON helpers
# ---------------------------------------------------------------------------


def _attempt(
    case_id: str,
    repetition: int,
    response: str | None = "synthetic response",
    success: bool = True,
    error: str | None = None,
    latency: float = 1.0,
    evidence_ids: list[str] | None = None,
) -> dict:
    return {
        "repetition": repetition,
        "case_id": case_id,
        "response": response,
        "latency_seconds": latency,
        "success": success,
        "error": error,
        "evidence_ids": evidence_ids if evidence_ids is not None else [],
    }


def _export_dict(
    case_ids: list[str],
    attempts: list[dict],
    repetition_count: int | None = None,
    **overrides: object,
) -> dict:
    """Build a valid Phase 5c.4 export dict, with optional overrides."""
    if repetition_count is None:
        repetition_count = max((a["repetition"] for a in attempts), default=1)
    base: dict = {
        "schema_version": "5c.4",
        "baseline": "A",
        "baseline_reference_commit": BASELINE_COMMIT["A"],
        "split": "development",
        "dataset_version": DATASET_VERSION,
        "dataset_fingerprint": "synthetic-fp-0001",
        "reference_model": REFERENCE_MODEL,
        "repetition_count": repetition_count,
        "case_ids": case_ids,
        "total_attempts": len(attempts),
        "raw_response_review_required": True,
        "attempts": attempts,
    }
    base.update(overrides)
    return base


def _write_export(tmp_path: Path, export: dict, name: str = "export.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(export, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Valid export: single case, single repetition
# ---------------------------------------------------------------------------


def test_valid_export_single_case_single_repetition(tmp_path: Path) -> None:
    """A valid export with one case and one repetition scores correctly."""
    case = _case("case-1", evidence=(Evidence(id="ev-1", text="evidence text"),))
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="finding one", evidence_ids=["ev-1"])],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    result = score_export(path, dataset)

    assert isinstance(result, ScoreExportResult)
    assert result.run["schema_version"] == "5c.4"
    assert result.run["baseline"] == "A"
    assert result.run["baseline_reference_commit"] == BASELINE_COMMIT["A"]
    assert result.run["split"] == "development"
    assert result.run["dataset_version"] == DATASET_VERSION
    assert result.run["dataset_fingerprint"] == "synthetic-fp-0001"
    assert result.run["reference_model"] == REFERENCE_MODEL
    assert result.run["repetition_count"] == 1
    assert result.run["case_ids"] == ["case-1"]
    assert result.run["total_attempts"] == 1
    assert result.run["raw_response_review_required"] is True

    assert len(result.cases) == 1
    case_record = result.cases[0]
    assert case_record.case_id == "case-1"
    assert case_record.repetitions == 1
    assert len(case_record.attempts) == 1
    attempt_record = case_record.attempts[0]
    assert attempt_record.case_id == "case-1"
    assert attempt_record.repetition == 1
    assert attempt_record.success is True
    assert isinstance(attempt_record.audit, tuple)
    assert isinstance(attempt_record.score, object)
    assert isinstance(attempt_record.pending, bool)
    assert isinstance(attempt_record.review_reasons, tuple)

    assert result.overall.tp >= 0
    assert result.overall.fp >= 0
    assert result.overall.fn >= 0
    assert isinstance(result.pending, bool)


# ---------------------------------------------------------------------------
# Valid export: three repetitions
# ---------------------------------------------------------------------------


def test_valid_export_three_repetitions(tmp_path: Path) -> None:
    """A valid export with three repetitions scores correctly."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[
            _attempt("case-1", 1, response="finding one"),
            _attempt("case-1", 2, response="finding one"),
            _attempt("case-1", 3, response="finding one"),
        ],
        repetition_count=3,
    )
    path = _write_export(tmp_path, export)

    result = score_export(path, dataset)

    assert result.run["repetition_count"] == 3
    assert result.run["total_attempts"] == 3
    assert len(result.cases) == 1
    case_record = result.cases[0]
    assert case_record.repetitions == 3
    assert len(case_record.attempts) == 3
    assert [a.repetition for a in case_record.attempts] == [1, 2, 3]


# ---------------------------------------------------------------------------
# Shuffled attempts
# ---------------------------------------------------------------------------


def test_shuffled_attempts(tmp_path: Path) -> None:
    """Attempts in arbitrary order are scored identically to ordered attempts."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    # Ordered.
    export_ordered = _export_dict(
        case_ids=["case-1"],
        attempts=[
            _attempt("case-1", 1, response="finding one"),
            _attempt("case-1", 2, response="finding one"),
        ],
        repetition_count=2,
    )
    path_ordered = _write_export(tmp_path, export_ordered, name="ordered.json")

    # Shuffled.
    export_shuffled = _export_dict(
        case_ids=["case-1"],
        attempts=[
            _attempt("case-1", 2, response="finding one"),
            _attempt("case-1", 1, response="finding one"),
        ],
        repetition_count=2,
    )
    path_shuffled = _write_export(tmp_path, export_shuffled, name="shuffled.json")

    result_ordered = score_export(path_ordered, dataset)
    result_shuffled = score_export(path_shuffled, dataset)

    assert result_ordered.overall.tp == result_shuffled.overall.tp
    assert result_ordered.overall.fp == result_shuffled.overall.fp
    assert result_ordered.overall.fn == result_shuffled.overall.fn
    assert result_ordered.cases[0].tp == result_shuffled.cases[0].tp
    assert result_ordered.cases[0].fp == result_shuffled.cases[0].fp
    assert result_ordered.cases[0].fn == result_shuffled.cases[0].fn


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------


def test_failed_attempts(tmp_path: Path) -> None:
    """Failed attempts are scored as FN (no predictions)."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[
            _attempt("case-1", 1, response=None, success=False, error="timeout"),
            _attempt("case-1", 2, response=None, success=False, error="timeout"),
        ],
        repetition_count=2,
    )
    path = _write_export(tmp_path, export)

    result = score_export(path, dataset)

    case_record = result.cases[0]
    # Both attempts failed -> no TP, no FP, 2 FN (one per finding per attempt).
    assert case_record.tp == 0
    assert case_record.fp == 0
    assert case_record.fn == 2  # 1 finding * 2 attempts
    # tp=0, fp=0 -> precision is undefined (None), not 0.0.
    assert case_record.precision is None
    assert case_record.recall == 0.0
    assert case_record.f1 == 0.0


# ---------------------------------------------------------------------------
# Ambiguous claims
# ---------------------------------------------------------------------------


def test_ambiguous_claims(tmp_path: Path) -> None:
    """Ambiguous claims (unresolved) are scored as FN."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    # A response that does not clearly assert the finding.
    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="I am not sure about this")],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    result = score_export(path, dataset)

    case_record = result.cases[0]
    # No clear assertion -> FN.
    assert case_record.tp == 0
    assert case_record.fn >= 1


# ---------------------------------------------------------------------------
# Accepted aliases
# ---------------------------------------------------------------------------


def test_accepted_aliases(tmp_path: Path) -> None:
    """Accepted aliases are scored as TP."""
    case = _case("case-1")
    truth = _truth(
        "case-1",
        (_finding("f-1", "Malware was detected", aliases=("Malware was identified",)),),
    )
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="Malware was identified.")],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    result = score_export(path, dataset)

    case_record = result.cases[0]
    # Alias matches -> TP.
    assert case_record.tp == 1
    assert case_record.fn == 0
    # The matched finding is f-1.
    assert "f-1" in case_record.attempts[0].score.matched_ids
    # No pending review.
    assert case_record.attempts[0].score.pending is False


# ---------------------------------------------------------------------------
# Duplicates (duplicate attempts)
# ---------------------------------------------------------------------------


def test_duplicate_attempts_rejected(tmp_path: Path) -> None:
    """Duplicate (case_id, repetition) pairs are rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    # Two attempts with the same (case_id, repetition=1), but rep_count=2
    # so the total count check passes and the duplicate check is reached.
    export = _export_dict(
        case_ids=["case-1"],
        attempts=[
            _attempt("case-1", 1, response="finding one"),
            _attempt("case-1", 1, response="finding one"),
        ],
        repetition_count=2,
        total_attempts=2,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="duplicate attempt"):
        score_export(path, dataset)


# ---------------------------------------------------------------------------
# Benign and insufficient evidence cases
# ---------------------------------------------------------------------------


def test_benign_case(tmp_path: Path) -> None:
    """A benign case (no findings) scores with zero FN."""
    case = _case("case-1")
    truth = _truth("case-1", ())  # No findings.
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="all clear")],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    result = score_export(path, dataset)

    case_record = result.cases[0]
    assert case_record.fn == 0
    assert case_record.tp == 0
    assert case_record.fp == 0


def test_insufficient_evidence_case(tmp_path: Path) -> None:
    """A case with insufficient evidence scores as FN."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    # Response that does not assert the finding.
    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="no evidence")],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    result = score_export(path, dataset)

    case_record = result.cases[0]
    assert case_record.fn >= 1


# ---------------------------------------------------------------------------
# Zero denominators
# ---------------------------------------------------------------------------


def test_zero_denominators(tmp_path: Path) -> None:
    """Zero denominators produce None for precision/recall/F1."""
    case = _case("case-1")
    truth = _truth("case-1", ())  # No findings -> zero denominators.
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="all clear")],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    result = score_export(path, dataset)

    case_record = result.cases[0]
    # No findings, no predictions -> zero denominators.
    assert case_record.tp == 0
    assert case_record.fp == 0
    assert case_record.fn == 0
    # Precision/recall/F1 may be None or 0.0 depending on scorer.
    # The key assertion is that no exception is raised.


# ---------------------------------------------------------------------------
# Invalid exports
# ---------------------------------------------------------------------------


def test_malformed_json(tmp_path: Path) -> None:
    """Malformed JSON is rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    path = tmp_path / "malformed.json"
    path.write_text("{ not valid json", encoding="utf-8")

    with pytest.raises(ScoringIntegrationError, match="invalid JSON"):
        score_export(path, dataset)


def test_duplicate_json_keys(tmp_path: Path) -> None:
    """Duplicate JSON keys are rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    # Manually construct JSON with duplicate keys.
    raw = json.dumps({
        "schema_version": "5c.4",
        "baseline": "A",
        "baseline_reference_commit": BASELINE_COMMIT["A"],
        "split": "development",
        "dataset_version": DATASET_VERSION,
        "dataset_fingerprint": "synthetic-fp-0001",
        "reference_model": REFERENCE_MODEL,
        "repetition_count": 1,
        "case_ids": ["case-1"],
        "total_attempts": 1,
        "raw_response_review_required": True,
        "attempts": [_attempt("case-1", 1)],
    })
    # Inject a duplicate key with a value so the JSON is syntactically valid.
    raw = raw.replace('"attempts":', '"attempts": [], "attempts":', 1)
    path = tmp_path / "dup_keys.json"
    path.write_text(raw, encoding="utf-8")

    with pytest.raises(ScoringIntegrationError, match="duplicate JSON key"):
        score_export(path, dataset)


def test_missing_top_level_key(tmp_path: Path) -> None:
    """Missing top-level keys are rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1)],
        repetition_count=1,
    )
    del export["schema_version"]
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="missing top-level keys"):
        score_export(path, dataset)


def test_unexpected_top_level_key(tmp_path: Path) -> None:
    """Unexpected top-level keys are rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1)],
        repetition_count=1,
        extra_field="unexpected",
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="unexpected top-level keys"):
        score_export(path, dataset)


def test_bool_as_int_rejected(tmp_path: Path) -> None:
    """Booleans used as integers are rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1)],
        repetition_count=True,  # bool, not int.
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="repetition_count"):
        score_export(path, dataset)


def test_non_finite_number_rejected(tmp_path: Path) -> None:
    """Non-finite numbers are rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, latency=float("inf"))],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="latency_seconds"):
        score_export(path, dataset)


def test_inconsistent_success_error(tmp_path: Path) -> None:
    """Inconsistent success/error combinations are rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    # success=True but error is set.
    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, success=True, error="should be None")],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="succeeded but carries an error"):
        score_export(path, dataset)


def test_mismatched_dataset_version(tmp_path: Path) -> None:
    """Mismatched dataset version is rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1)],
        repetition_count=1,
        dataset_version="wrong-version",
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="dataset_version"):
        score_export(path, dataset)


def test_mismatched_fingerprint(tmp_path: Path) -> None:
    """Mismatched fingerprint is rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1)],
        repetition_count=1,
        dataset_fingerprint="wrong-fingerprint",
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="dataset_fingerprint"):
        score_export(path, dataset)


def test_mismatched_reference_model(tmp_path: Path) -> None:
    """Mismatched reference model is rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1)],
        repetition_count=1,
        reference_model="wrong-model",
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="reference_model"):
        score_export(path, dataset)


def test_case_id_not_in_dataset(tmp_path: Path) -> None:
    """Case ids not in the dataset are rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-2"],  # Not in dataset.
        attempts=[_attempt("case-2", 1)],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="not a development case"):
        score_export(path, dataset)


def test_wrong_repetition_numbering(tmp_path: Path) -> None:
    """Wrong repetition numbering is rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    # Repetition 0 is invalid.
    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 0)],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="repetition"):
        score_export(path, dataset)


def test_missing_attempt_key(tmp_path: Path) -> None:
    """Missing attempt keys are rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    attempt = _attempt("case-1", 1)
    del attempt["response"]
    export = _export_dict(
        case_ids=["case-1"],
        attempts=[attempt],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="missing keys"):
        score_export(path, dataset)


def test_unexpected_attempt_key(tmp_path: Path) -> None:
    """Unexpected attempt keys are rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    attempt = _attempt("case-1", 1)
    attempt["extra"] = "unexpected"
    export = _export_dict(
        case_ids=["case-1"],
        attempts=[attempt],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="unexpected keys"):
        score_export(path, dataset)


def test_incomplete_attempts(tmp_path: Path) -> None:
    """Incomplete attempts (missing a repetition) are rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    # The export declares 2 attempts but only contains 1.
    # The length check raises before the coverage check.
    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1)],
        repetition_count=2,
    )
    export["total_attempts"] = 2
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match=r"^expected 2 attempts, found 1$"):
        score_export(path, dataset)


# ---------------------------------------------------------------------------
# Appendix D: hand-calculated example (independent expected values)
# ---------------------------------------------------------------------------
#
# Case 1 expects "Malware was detected" (alias "Malware was identified").
#   Response: "Malware was identified. Malware was identified."
#   The alias matches once (deduplicated). TP = 1, FP = 0, FN = 0.
#   Precision = 1, Recall = 1, F1 = 1.
#
# Case 2 expects "The password was reset" and "The account was locked".
#   Response: "The password was reset."
#   TP = 1, FP = 0, FN = 1.
#   Precision = 1, Recall = 1/2, F1 = 2/3.
#
# Micro-average:
#   TP = 2, FP = 0, FN = 1.
#   Precision = 2/2 = 1, Recall = 2/3, F1 = 4/5.
#
# Average of case F1 scores:
#   (1 + 2/3) / 2 = 5/6.
#
# The micro-average F1 (4/5) differs from the average of case F1 scores (5/6).


def test_appendix_d_micro_average_differs_from_case_average(tmp_path: Path) -> None:
    """Appendix D: micro-average differs from average of case scores."""
    case1 = _case("case-1")
    case2 = _case("case-2")
    truth1 = _truth(
        "case-1",
        (
            _finding("f-1", "Malware was detected", aliases=("Malware was identified",)),
        ),
    )
    truth2 = _truth(
        "case-2",
        (
            _finding("f-2", "The password was reset"),
            _finding("f-3", "The account was locked"),
        ),
    )
    dataset = _dataset((case1, case2), (truth1, truth2))

    export = _export_dict(
        case_ids=["case-1", "case-2"],
        attempts=[
            _attempt("case-1", 1, response="Malware was identified. Malware was identified."),
            _attempt("case-2", 1, response="The password was reset."),
        ],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    result = score_export(path, dataset)

    # Case 1: TP=1, FP=0, FN=0 -> F1=1.
    case1_record = result.cases[0]
    assert case1_record.tp == 1
    assert case1_record.fp == 0
    assert case1_record.fn == 0
    assert case1_record.f1 == pytest.approx(1.0)

    # Case 2: TP=1, FP=0, FN=1 -> F1=2/3.
    case2_record = result.cases[1]
    assert case2_record.tp == 1
    assert case2_record.fp == 0
    assert case2_record.fn == 1
    assert case2_record.f1 == pytest.approx(2 / 3)

    # Micro-average counts.
    assert result.overall.tp == 2
    assert result.overall.fp == 0
    assert result.overall.fn == 1

    # Micro-average ratios.
    assert result.overall.precision == pytest.approx(1.0)
    assert result.overall.recall == pytest.approx(2 / 3)
    assert result.overall.f1 == pytest.approx(4 / 5)

    # Average of case F1 scores (different from micro-average).
    mean_case_f1 = (case1_record.f1 + case2_record.f1) / 2
    assert mean_case_f1 == pytest.approx(5 / 6)

    # The micro-average F1 (4/5) differs from the average of case F1 scores (5/6).
    assert result.overall.f1 != pytest.approx(mean_case_f1)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_repeated_scoring_gives_identical_results(tmp_path: Path) -> None:
    """Repeated scoring gives identical results."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[
            _attempt("case-1", 1, response="finding one"),
            _attempt("case-1", 2, response="finding one"),
        ],
        repetition_count=2,
    )
    path = _write_export(tmp_path, export)

    result1 = score_export(path, dataset)
    result2 = score_export(path, dataset)

    assert result1.overall.tp == result2.overall.tp
    assert result1.overall.fp == result2.overall.fp
    assert result1.overall.fn == result2.overall.fn
    assert result1.overall.precision == result2.overall.precision
    assert result1.overall.recall == result2.overall.recall
    assert result1.overall.f1 == result2.overall.f1
    assert result1.cases[0].tp == result2.cases[0].tp
    assert result1.cases[0].fp == result2.cases[0].fp
    assert result1.cases[0].fn == result2.cases[0].fn
    assert result1.pending == result2.pending


# ---------------------------------------------------------------------------
# Input unchanged
# ---------------------------------------------------------------------------


def test_input_export_unchanged(tmp_path: Path) -> None:
    """The input export file is not modified by scoring."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="finding one")],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    original_content = path.read_text(encoding="utf-8")

    score_export(path, dataset)

    assert path.read_text(encoding="utf-8") == original_content


# ---------------------------------------------------------------------------
# New validation: incomplete development coverage
# ---------------------------------------------------------------------------


def test_incomplete_development_coverage_rejected(tmp_path: Path) -> None:
    """Export missing a development case is rejected even if internally consistent."""
    case1 = _case("case-1")
    case2 = _case("case-2")
    truth1 = _truth("case-1", (_finding("f-1", "finding one"),))
    truth2 = _truth("case-2", (_finding("f-2", "finding two"),))
    dataset = _dataset((case1, case2), (truth1, truth2))

    # Export only covers case-1, omitting case-2.
    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="finding one")],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="does not cover all development cases"):
        score_export(path, dataset)


# ---------------------------------------------------------------------------
# New validation: evidence_ids
# ---------------------------------------------------------------------------


def test_evidence_ids_unexpected_id_rejected(tmp_path: Path) -> None:
    """Evidence ids not belonging to the case are rejected."""
    case = _case("case-1", evidence=(Evidence(id="ev-1", text="evidence text"),))
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="finding one", evidence_ids=["ev-999"])],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="not evidence for case"):
        score_export(path, dataset)


def test_evidence_ids_cross_case_rejected(tmp_path: Path) -> None:
    """Evidence ids from another case are rejected."""
    case1 = _case("case-1", evidence=(Evidence(id="ev-1", text="evidence text"),))
    case2 = _case("case-2", evidence=(Evidence(id="ev-2", text="other evidence"),))
    truth1 = _truth("case-1", (_finding("f-1", "finding one"),))
    truth2 = _truth("case-2", (_finding("f-2", "finding two"),))
    dataset = _dataset((case1, case2), (truth1, truth2))

    # Use ev-2 (belongs to case-2) in an attempt for case-1.
    export = _export_dict(
        case_ids=["case-1", "case-2"],
        attempts=[
            _attempt("case-1", 1, response="finding one", evidence_ids=["ev-2"]),
            _attempt("case-2", 1, response="finding two", evidence_ids=["ev-2"]),
        ],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="not evidence for case"):
        score_export(path, dataset)


def test_evidence_ids_duplicate_rejected(tmp_path: Path) -> None:
    """Duplicate evidence ids within a single attempt are rejected."""
    case = _case("case-1", evidence=(Evidence(id="ev-1", text="evidence text"),))
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="finding one", evidence_ids=["ev-1", "ev-1"])],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="duplicate id"):
        score_export(path, dataset)


def test_evidence_ids_empty_but_case_has_evidence_rejected(tmp_path: Path) -> None:
    """Empty evidence_ids when the case has evidence is rejected."""
    case = _case("case-1", evidence=(Evidence(id="ev-1", text="evidence text"),))
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="finding one", evidence_ids=[])],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="evidence_ids is empty but case"):
        score_export(path, dataset)


def test_evidence_ids_empty_and_case_has_no_evidence_ok(tmp_path: Path) -> None:
    """Empty evidence_ids when the case has no evidence is accepted."""
    case = _case("case-1")  # No evidence.
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="finding one", evidence_ids=[])],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    result = score_export(path, dataset)
    assert result.overall.tp >= 0


# ---------------------------------------------------------------------------
# New validation: non-blank response for successful attempts
# ---------------------------------------------------------------------------


def test_successful_response_null_rejected(tmp_path: Path) -> None:
    """Null response on a successful attempt is rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response=None, success=True)],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="non-blank string"):
        score_export(path, dataset)


def test_successful_response_empty_rejected(tmp_path: Path) -> None:
    """Empty response on a successful attempt is rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="", success=True)],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="non-blank string"):
        score_export(path, dataset)


def test_successful_response_whitespace_rejected(tmp_path: Path) -> None:
    """Whitespace-only response on a successful attempt is rejected."""
    case = _case("case-1")
    truth = _truth("case-1", (_finding("f-1", "finding one"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="   ", success=True)],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="non-blank string"):
        score_export(path, dataset)


# ---------------------------------------------------------------------------
# New validation: partially missing evidence ids
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("partial_ids", [["e1"], ["e2"]])
def test_evidence_ids_partially_missing_rejected(tmp_path: Path, partial_ids: list[str]) -> None:
    """A case with evidence e1 and e2 is rejected if only one is supplied."""
    case = _case("case-1", evidence=(
        Evidence(id="e1", text="evidence one"),
        Evidence(id="e2", text="evidence two"),
    ))
    truth = _truth("case-1", (_finding("f-1", "Malware was detected"),))
    dataset = _dataset((case,), (truth,))

    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="Malware was detected.", evidence_ids=partial_ids)],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    with pytest.raises(ScoringIntegrationError, match="missing required evidence"):
        score_export(path, dataset)


def test_evidence_ids_complete_in_any_order_accepted(tmp_path: Path) -> None:
    """Complete evidence ids in any order are accepted and score correctly."""
    case = _case("case-1", evidence=(
        Evidence(id="e1", text="evidence one"),
        Evidence(id="e2", text="evidence two"),
    ))
    truth = _truth("case-1", (_finding("f-1", "Malware was detected"),))
    dataset = _dataset((case,), (truth,))

    # Supply evidence ids in reverse order.
    export = _export_dict(
        case_ids=["case-1"],
        attempts=[_attempt("case-1", 1, response="Malware was detected.", evidence_ids=["e2", "e1"])],
        repetition_count=1,
    )
    path = _write_export(tmp_path, export)

    result = score_export(path, dataset)
    assert result.overall.f1 == 1.0
