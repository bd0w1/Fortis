"""Phase 5c.3 — development repetitions for the isolated evaluation runner.

This module adds a thin, sequential repetition loop on top of the existing
Phase 5c.2 ``run_evaluation`` entry point.  It deliberately does **not**
implement scoring, result export, held-out execution, or any of the future
enhancements — those arrive in later phases.

Design goals
------------
* **Sequential, in-memory repetitions.**  ``run_development_repetitions``
  calls ``run_evaluation`` once per repetition, in order, and returns every
  numbered :class:`~evaluation.runner.EvaluationRun` in memory.  Nothing is
  written to disk, scored, or exported.
* **Baseline A only.**  Baselines B and C are rejected *before* any
  inference is started, reusing the existing
  :class:`~evaluation.runner.ConfigurationUnavailableError` guard.  The
  baseline reference commit ``d1ecd38`` is the agreed baseline; this harness
  does **not** check out or run that commit.
* **Windows process isolation preserved.**  Each repetition runs in its own
  fresh ``multiprocessing`` child process via the existing
  ``run_evaluation``.  The parent's ``os.environ`` is never modified, the
  temporary directory is cleaned up on every path, and the reference model
  and local-only Ollama endpoint are enforced by the existing guards.
* **Ground-truth separation preserved.**  Only the analyst question and
  supporting evidence cross into the child; ground truth stays in the parent
  process.  Case identifiers and repetition numbers are retained exclusively
  in the parent.
* **Failed attempts are preserved, never retried or dropped.**  A failed
  repetition is recorded with its original exception and the run is reported
  as incomplete — it is never silently retried, dropped, or overwritten.
* **Consistency checks.**  The baseline, development split, reference model,
  dataset version, fingerprint and ordered case ids are verified to be
  consistent across every completed repetition.  Missing, duplicate or
  unexpected case ids and incomplete result sets are rejected.

This module imports no Fortis application modules at module level and creates
no temporary directories on import.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from evaluation.config import BASELINE_COMMIT, REFERENCE_MODEL
from evaluation.runner import (
    ConfigurationUnavailableError,
    EvaluationEnvironmentError,
    EvaluationRun,
    run_evaluation,
)

__all__ = [
    "RepetitionFailure",
    "RepetitionConsistencyError",
    "RepetitionResult",
    "run_development_repetitions",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class RepetitionFailure(EvaluationEnvironmentError):
    """Raised when a single development repetition fails.

    Carries the 1-based repetition number and the original exception so the
    caller can report *which* repetition failed and preserve the original
    error.  The failed attempt is preserved (never retried or dropped) and
    the overall run is reported as incomplete.
    """

    def __init__(self, repetition_number: int, original: BaseException) -> None:
        self.repetition_number = repetition_number
        self.original = original
        super().__init__(
            f"development repetition {repetition_number} failed: "
            f"{type(original).__name__}: {original}"
        )


class RepetitionConsistencyError(EvaluationEnvironmentError):
    """Raised when completed repetitions are not mutually consistent.

    Raised when the baseline, development split, reference model, dataset
    version, fingerprint or ordered case ids differ across repetitions, or
    when a result set is incomplete (missing, duplicate or unexpected case
    ids).
    """


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepetitionResult:
    """Outcome of a full development-repetition run.

    ``runs`` holds every *completed* numbered :class:`EvaluationRun` in
    order (1-based).  ``numbered_runs`` pairs each 1-based repetition number
    with its :class:`EvaluationRun`, recorded in the parent process.
    ``failures`` holds every failed repetition as a
    ``(repetition_number, original_exception)`` pair, in order.  ``complete``
    is ``True`` only when every repetition succeeded and the consistency
    checks passed; a run with any failure is never reported as complete.
    """

    baseline: str
    split: str
    dataset_version: str
    dataset_fingerprint: str
    reference_model: str
    case_ids: tuple[str, ...]
    runs: tuple[EvaluationRun, ...]
    numbered_runs: tuple[tuple[int, EvaluationRun], ...]
    failures: tuple[tuple[int, BaseException], ...]
    complete: bool


# ---------------------------------------------------------------------------
# Consistency checks
# ---------------------------------------------------------------------------


def _validate_run(run: EvaluationRun, expected_case_ids: tuple[str, ...]) -> None:
    """Validate a single completed run against the expected case manifest.

    Checks the development split, reference model, ordered case ids and the
    completeness of the result set.  Raises
    :class:`RepetitionConsistencyError` on any violation.
    """
    if run.split != "development":
        raise RepetitionConsistencyError(
            f"expected split 'development', got {run.split!r}"
        )
    if run.reference_model != REFERENCE_MODEL:
        raise RepetitionConsistencyError(
            f"expected reference model {REFERENCE_MODEL!r}, got {run.reference_model!r}"
        )
    if run.case_ids != expected_case_ids:
        raise RepetitionConsistencyError(
            "case ids are not consistent: "
            f"expected {expected_case_ids!r}, got {run.case_ids!r}"
        )
    # Incomplete result set: every case id must have exactly one result.
    if len(run.results) != len(expected_case_ids):
        raise RepetitionConsistencyError(
            f"incomplete result set: expected {len(expected_case_ids)} results, "
            f"got {len(run.results)}"
        )
    for case_id in expected_case_ids:
        if case_id not in run.results:
            raise RepetitionConsistencyError(
                f"missing result for case id {case_id!r}"
            )
    # Reject unexpected result keys (results for case ids not in the manifest).
    expected_set = set(expected_case_ids)
    for key in run.results:
        if key not in expected_set:
            raise RepetitionConsistencyError(
                f"unexpected result key {key!r} not in case ids"
            )


def _check_consistency(runs: tuple[EvaluationRun, ...]) -> None:
    """Verify all completed repetitions are mutually consistent.

    The baseline, dataset version, fingerprint and ordered case ids must be
    identical across every run.  Each run is also validated for split,
    reference model, baseline A, non-empty unique case ids and result-set
    completeness.
    """
    if not runs:
        raise RepetitionConsistencyError("no completed repetitions to validate")

    first = runs[0]

    # Require baseline A on every run.
    for run in runs:
        if run.baseline != "A":
            raise RepetitionConsistencyError(
                f"expected baseline 'A', got {run.baseline!r}"
            )

    # Require non-empty, unique case ids on the first run.
    if not first.case_ids:
        raise RepetitionConsistencyError("case ids must not be empty")
    if len(first.case_ids) != len(set(first.case_ids)):
        raise RepetitionConsistencyError("case ids contain duplicates")

    # Cross-run consistency: dataset version, fingerprint, case ids.
    for run in runs[1:]:
        if run.dataset_version != first.dataset_version:
            raise RepetitionConsistencyError(
                f"dataset version mismatch: {first.dataset_version!r} vs {run.dataset_version!r}"
            )
        if run.dataset_fingerprint != first.dataset_fingerprint:
            raise RepetitionConsistencyError(
                "dataset fingerprint mismatch across repetitions"
            )
        if run.case_ids != first.case_ids:
            raise RepetitionConsistencyError(
                "case ids are not consistent across repetitions"
            )

    # Validate each run against the shared case manifest.
    for run in runs:
        _validate_run(run, first.case_ids)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_development_repetitions(
    settings: Any,
    *,
    development_inputs_path: str,
    development_truths_path: str,
    inference_fn: Callable[[dict[str, Any]], Any] | None = None,
    timeout_seconds: float | None = None,
) -> RepetitionResult:
    """Run the development evaluation ``settings.repetitions.development`` times.

    Each repetition calls :func:`evaluation.runner.run_evaluation` once,
    sequentially, in a fresh isolated child process.  The existing inference
    function (``inference_fn``) is used by default; a picklable mock callback
    may be supplied for offline tests.

    Parameters
    ----------
    settings:
        A frozen :class:`~evaluation.config.EvaluationSettings` object.  The
        number of repetitions is read from
        ``settings.repetitions.development`` (defaulting to 1 through the
        existing config).
    development_inputs_path:
        Path to the physically separate development input file.
    development_truths_path:
        Path to the physically separate development ground-truth file.
    inference_fn:
        Optional picklable inference callback.  When ``None`` (the default)
        the existing :func:`evaluation.inference.inference_fn` is used.
    timeout_seconds:
        Optional per-repetition timeout forwarded to ``run_evaluation``.

    Returns
    -------
    RepetitionResult
        Every completed numbered :class:`EvaluationRun` (1-based), any
        failed repetitions with their original exceptions, and a ``complete``
        flag.  A run with any failure is never reported as complete.

    Raises
    ------
    ConfigurationUnavailableError
        If the baseline is not A (B and C are rejected before inference).
    RepetitionFailure
        If any repetition fails.  Carries the 1-based repetition number and
        the original exception.  The failed attempt is preserved and the run
        is reported as incomplete.
    RepetitionConsistencyError
        If completed repetitions are not mutually consistent.
    """
    # Reject B and C *before* any inference is started.  The baseline
    # reference commit d1ecd38 is the agreed baseline; this harness does not
    # check out or run that commit.
    if settings.baseline not in BASELINE_COMMIT:
        raise ConfigurationUnavailableError(settings.baseline)

    repetitions = settings.repetitions.development
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions <= 0:
        raise RepetitionConsistencyError(
            f"repetitions.development must be a positive int, got {repetitions!r}"
        )

    # When no callback is supplied, use the existing inference function.
    if inference_fn is None:
        from evaluation.inference import inference_fn as effective_inference_fn
    else:
        effective_inference_fn = inference_fn

    runs: list[EvaluationRun] = []
    failures: list[tuple[int, BaseException]] = []

    for number in range(1, repetitions + 1):
        try:
            run = run_evaluation(
                settings,
                development_inputs_path=development_inputs_path,
                development_truths_path=development_truths_path,
                inference_fn=effective_inference_fn,
                timeout_seconds=timeout_seconds,
            )
        except BaseException as exc:  # noqa: BLE001 - preserve original exception
            # Preserve the failed attempt; do not retry, drop or overwrite.
            failures.append((number, exc))
            raise RepetitionFailure(number, exc) from exc
        runs.append(run)

    # Verify all completed repetitions are mutually consistent.
    _check_consistency(tuple(runs))

    first = runs[0]
    numbered_runs = tuple(
        (number, run) for number, run in zip(range(1, len(runs) + 1), runs)
    )
    return RepetitionResult(
        baseline=first.baseline,
        split=first.split,
        dataset_version=first.dataset_version,
        dataset_fingerprint=first.dataset_fingerprint,
        reference_model=first.reference_model,
        case_ids=first.case_ids,
        runs=tuple(runs),
        numbered_runs=numbered_runs,
        failures=tuple(failures),
        complete=True,
    )
