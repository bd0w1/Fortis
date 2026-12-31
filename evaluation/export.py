"""Phase 5c.4 — offline export of completed development repetitions.

This module serialises an existing :class:`~evaluation.repetitions.RepetitionResult`
to a single versioned UTF-8 JSON file so the same responses can be scored
later without re-running Ollama.

Design goals
------------
* **No inference, no datasets.**  The export function only reads the in-memory
  result object and the frozen settings; it never triggers inference, loads
  datasets, or opens the development input / ground-truth files.
* **Explicit allowlist of exported fields.**  Only the fields listed in
  :data:`EXPORTED_TOP_LEVEL_FIELDS` and :data:`EXPORTED_ATTEMPT_FIELDS` are
  written.  Whole objects, ground truth, input prompts, source evidence text,
  environment variables, local paths and credentials are never dumped.
* **Raw responses preserved verbatim.**  The raw model response text is
  written exactly as recorded.  It is flagged in the file metadata as
  requiring review before publication.
* **Errors sanitised.**  Error messages are reduced to a safe, allowlisted
  category string (e.g. ``"timeout"``, ``"connection_error"``) so no local
  paths, environment values, credentials, or arbitrary exception text leak
  into the export.
* **Failures preserved.**  Failed attempts (``success == False`` with a valid
  error) are recorded exactly like successes — no retries, no drops.
* **Validate before writing.**  The result is fully validated (baseline A,
  development split, reference model, repetition count, complete and
  consistent attempts, finite non-negative latencies) *before* any file is
  created.  A malformed or inconsistent result never leaves a partial file.
* **Never overwrite.**  If the target path already exists (file, directory or
  anything else), the export is refused and nothing is written.
* **Atomic, never overwrites.**  The file is written to a temporary sibling
  and then published into place.  On Windows ``os.rename`` is atomic within
  the same volume and fails if the target already exists (never overwrites);
  the temporary path is consumed by the rename and is not unlinked
  afterwards.  On POSIX ``os.link`` is used for the same guarantee
  (``os.rename`` would silently overwrite); the temporary path is removed
  after the link succeeds.  On any failure the temporary file is removed
  and the target is untouched.

This module imports no Fortis application modules and creates no files on
import.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from evaluation.config import BASELINE_COMMIT, REFERENCE_MODEL
from evaluation.repetitions import RepetitionResult
from evaluation.runner import EvaluationRun

__all__ = [
    "ExportError",
    "export_development_results",
    "EXPORT_SCHEMA_VERSION",
    "EXPORTED_TOP_LEVEL_FIELDS",
    "EXPORTED_ATTEMPT_FIELDS",
]

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

EXPORT_SCHEMA_VERSION = "5c.4"

# The exact top-level keys written to the export file, in order.
EXPORTED_TOP_LEVEL_FIELDS: tuple[str, ...] = (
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

# The exact per-attempt keys written, in order.
EXPORTED_ATTEMPT_FIELDS: tuple[str, ...] = (
    "repetition",
    "case_id",
    "response",
    "latency_seconds",
    "success",
    "error",
    "evidence_ids",
)

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ExportError(ValueError):
    """Raised when a result cannot be exported.

    Carries a human-readable reason.  No file is created or modified when
    this is raised.
    """


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ExportError(message)


def _is_finite_non_negative(value: Any) -> bool:
    """True when *value* is a finite, non-negative real number (int or float)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, float):
        return math.isfinite(value) and value >= 0.0
    return value >= 0


def _validate_attempt(
    repetition: int,
    case_id: str,
    result: Any,
    seen: set[tuple[int, str]],
) -> None:
    """Validate a single recorded attempt and register it in *seen*."""
    _require(
        isinstance(result, dict),
        f"attempt (repetition {repetition}, case {case_id!r}) is not a dict",
    )

    # Required keys must be present.
    for key in ("response", "latency_seconds", "success", "error", "evidence_ids"):
        _require(
            key in result,
            f"attempt (repetition {repetition}, case {case_id!r}) missing key {key!r}",
        )

    latency = result["latency_seconds"]
    _require(
        _is_finite_non_negative(latency),
        f"attempt (repetition {repetition}, case {case_id!r}) has invalid "
        f"latency_seconds: {latency!r}",
    )

    success = result["success"]
    _require(
        isinstance(success, bool),
        f"attempt (repetition {repetition}, case {case_id!r}) success is not a bool",
    )

    response = result["response"]
    _require(
        response is None or isinstance(response, str),
        f"attempt (repetition {repetition}, case {case_id!r}) response must be "
        f"str or None, got {type(response).__name__}",
    )

    error = result["error"]
    _require(
        error is None or isinstance(error, str),
        f"attempt (repetition {repetition}, case {case_id!r}) error must be "
        f"str or None, got {type(error).__name__}",
    )

    # A failed attempt must carry a non-empty error detail; a successful
    # attempt must not.
    if success:
        _require(
            error is None,
            f"attempt (repetition {repetition}, case {case_id!r}) succeeded "
            f"but carries an error: {error!r}",
        )
    else:
        _require(
            isinstance(error, str) and error.strip() != "",
            f"attempt (repetition {repetition}, case {case_id!r}) failed "
            f"without a valid error detail",
        )

    evidence_ids = result["evidence_ids"]
    _require(
        isinstance(evidence_ids, (list, tuple))
        and all(isinstance(e, str) for e in evidence_ids),
        f"attempt (repetition {repetition}, case {case_id!r}) evidence_ids "
        f"must be a list of str",
    )

    key = (repetition, case_id)
    _require(
        key not in seen,
        f"duplicate attempt for repetition {repetition}, case {case_id!r}",
    )
    seen.add(key)


def _validate_result(
    result: RepetitionResult,
    settings: Any,
) -> None:
    """Validate the full result before any file is written.

    Checks:
    * baseline is A (the only executable baseline).
    * split is development.
    * reference model matches the configured reference model.
    * repetition count matches ``settings.repetitions.development``.
    * numbered runs are exactly 1..N in order, each paired with a run.
    * every run has the same case ids, in the same order, as the result.
    * every (repetition, case) pair appears exactly once.
    * every attempt is well-formed (see :func:`_validate_attempt`).
    * no failures are recorded (a failed repetition would have raised in
      Phase 5c.3, so a complete result has none).
    """
    _require(
        isinstance(result, RepetitionResult),
        "result must be a RepetitionResult",
    )

    # Baseline must be A on settings, result, and every run.
    _require(
        getattr(settings, "baseline", None) == "A",
        f"settings.baseline must be 'A', got {getattr(settings, 'baseline', None)!r}",
    )
    _require(
        result.baseline == "A",
        f"baseline must be 'A', got {result.baseline!r}",
    )
    _require(
        "A" in BASELINE_COMMIT,
        "baseline A is not in BASELINE_COMMIT",
    )

    # Split must be development.
    _require(
        result.split == "development",
        f"split must be 'development', got {result.split!r}",
    )

    # Reference model must match the configured reference model.
    _require(
        result.reference_model == REFERENCE_MODEL,
        f"reference model must be {REFERENCE_MODEL!r}, got {result.reference_model!r}",
    )
    _require(
        getattr(settings, "ollama", None) is not None
        and settings.ollama.model == REFERENCE_MODEL,
        "settings.ollama.model does not match the reference model",
    )

    # Repetition count must match settings.
    configured_reps = getattr(settings, "repetitions", None)
    configured_reps = getattr(configured_reps, "development", None)
    _require(
        isinstance(configured_reps, int) and not isinstance(configured_reps, bool)
        and configured_reps > 0,
        "settings.repetitions.development must be a positive int",
    )
    _require(
        len(result.numbered_runs) == configured_reps,
        f"repetition count mismatch: result has {len(result.numbered_runs)} "
        f"runs, settings expect {configured_reps}",
    )

    # No failures recorded (checked before completeness so the specific
    # "failed repetitions" message is the one the caller sees).
    _require(
        len(result.failures) == 0,
        f"result has {len(result.failures)} failed repetitions; only complete "
        f"results can be exported",
    )

    # Result must be complete.
    _require(
        result.complete is True,
        "result must be complete (complete is True)",
    )

    # Case ids must be non-empty and unique.
    case_ids = result.case_ids
    _require(
        len(case_ids) > 0,
        "case_ids must not be empty",
    )
    _require(
        len(case_ids) == len(set(case_ids)),
        "case_ids contain duplicates",
    )
    _require(
        all(isinstance(c, str) and c != "" for c in case_ids),
        "case_ids must be non-empty strings",
    )

    # runs and numbered_runs must have the same count.
    _require(
        len(result.runs) == len(result.numbered_runs),
        f"runs ({len(result.runs)}) and numbered_runs ({len(result.numbered_runs)}) "
        f"have different lengths",
    )

    # Numbered runs must be exactly 1..N in order, with true int types.
    # (Checked before the identity check so the "1..N" message is the one
    # the caller sees for reordered runs.)
    actual_numbers = [number for number, _ in result.numbered_runs]
    for number in actual_numbers:
        _require(
            isinstance(number, int) and not isinstance(number, bool),
            f"repetition number must be a true int, got {type(number).__name__} ({number!r})",
        )
    _require(
        actual_numbers == list(range(1, len(result.numbered_runs) + 1)),
        f"numbered runs must be 1..N in order, got {actual_numbers!r}",
    )

    # Each numbered run must reference the same EvaluationRun object as
    # the corresponding entry in runs, in the same order.
    for i, (number, run) in enumerate(result.numbered_runs):
        _require(
            result.runs[i] is run,
            f"numbered_runs[{i}] does not reference the same run as runs[{i}]",
        )

    # Each run must be an EvaluationRun with the same case ids.
    for number, run in result.numbered_runs:
        _require(
            isinstance(run, EvaluationRun),
            f"run {number} is not an EvaluationRun",
        )
        _require(
            run.case_ids == case_ids,
            f"run {number} case_ids {run.case_ids!r} do not match result "
            f"case_ids {case_ids!r}",
        )
        _require(
            run.baseline == "A",
            f"run {number} baseline must be 'A', got {run.baseline!r}",
        )
        _require(
            run.split == "development",
            f"run {number} split must be 'development', got {run.split!r}",
        )
        _require(
            run.reference_model == REFERENCE_MODEL,
            f"run {number} reference model must be {REFERENCE_MODEL!r}, "
            f"got {run.reference_model!r}",
        )
        _require(
            run.dataset_version == result.dataset_version,
            f"run {number} dataset_version {run.dataset_version!r} does not "
            f"match result {result.dataset_version!r}",
        )
        _require(
            run.dataset_fingerprint == result.dataset_fingerprint,
            f"run {number} dataset_fingerprint does not match result",
        )

    # Every (repetition, case) pair must appear exactly once.
    seen: set[tuple[int, str]] = set()
    for number, run in result.numbered_runs:
        for case_id in case_ids:
            _require(
                case_id in run.results,
                f"run {number} missing result for case {case_id!r}",
            )
            _validate_attempt(number, case_id, run.results[case_id], seen)

    # Reject unexpected result keys (results for case ids not in the manifest).
    expected_set = set(case_ids)
    for number, run in result.numbered_runs:
        for key in run.results:
            _require(
                key in expected_set,
                f"run {number} has unexpected result key {key!r}",
            )

    # Total attempts must be repetitions x cases.
    expected_total = len(result.numbered_runs) * len(case_ids)
    _require(
        len(seen) == expected_total,
        f"expected {expected_total} attempts, found {len(seen)}",
    )


# ---------------------------------------------------------------------------
# Error sanitisation
# ---------------------------------------------------------------------------

# Allowlisted error categories.  Only these safe, generic strings may appear
# in the export.  Arbitrary exception text, paths, and credentials are never
# included.
_ERROR_CATEGORIES: dict[type[BaseException], str] = {
    TimeoutError: "timeout",
    ConnectionError: "connection_error",
    OSError: "os_error",
    ValueError: "invalid_value",
    TypeError: "type_error",
    KeyError: "missing_key",
    IndexError: "index_error",
    RuntimeError: "runtime_error",
    json.JSONDecodeError: "invalid_json",
    UnicodeDecodeError: "encoding_error",
}

# Fallback category for any exception type not in the allowlist.
_GENERIC_ERROR_CATEGORY = "error"


def _sanitise_error(error: str) -> str:
    """Reduce an error message to a safe, allowlisted category string.

    The original error text is never included in the export.  Instead, a
    short, generic category is returned based on the exception type name
    extracted from the error string.  If the type cannot be determined,
    a generic fallback is used.

    This ensures no local paths, credentials, environment values, or
    arbitrary exception text can leak into the export.
    """
    if not error:
        return ""

    # Match the exception type name against the allowlist.
    # Common formats: "RuntimeError: message", "ConnectionError: ...",
    # or just the type name.
    for exc_type, category in _ERROR_CATEGORIES.items():
        if exc_type.__name__ in error:
            return category

    # Fallback: return a generic category.
    return _GENERIC_ERROR_CATEGORY


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def _build_export_dict(
    result: RepetitionResult,
    settings: Any,
) -> dict[str, Any]:
    """Build the export dict from a validated result.

    Only the allowlisted fields are included.  The raw response text is
    preserved verbatim.  Error messages are sanitised.
    """
    attempts: list[dict[str, Any]] = []
    for number, run in result.numbered_runs:
        for case_id in run.case_ids:
            r = run.results[case_id]
            attempts.append(
                {
                    "repetition": number,
                    "case_id": case_id,
                    "response": r["response"],
                    "latency_seconds": r["latency_seconds"],
                    "success": r["success"],
                    "error": _sanitise_error(r["error"]) if r["error"] else None,
                    "evidence_ids": list(r["evidence_ids"]),
                }
            )

    return {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "baseline": result.baseline,
        "baseline_reference_commit": BASELINE_COMMIT["A"],
        "split": result.split,
        "dataset_version": result.dataset_version,
        "dataset_fingerprint": result.dataset_fingerprint,
        "reference_model": result.reference_model,
        "repetition_count": len(result.numbered_runs),
        "case_ids": list(result.case_ids),
        "total_attempts": len(attempts),
        "raw_response_review_required": True,
        "attempts": attempts,
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def export_development_results(
    result: RepetitionResult,
    settings: Any,
    output_path: str | Path,
) -> Path:
    """Export a completed development-repetition result to a JSON file.

    Parameters
    ----------
    result:
        A :class:`~evaluation.repetitions.RepetitionResult` produced by
        :func:`~evaluation.repetitions.run_development_repetitions`.  Must be
        complete (no failures) and consistent.
    settings:
        The frozen :class:`~evaluation.config.EvaluationSettings` object used
        for the run.  Used to verify the reference model and repetition count.
    output_path:
        Explicit local path for the output file.  Must not already exist.

    Returns
    -------
    Path
        The path to the written file.

    Raises
    ------
    ExportError
        If the result is malformed, inconsistent, or the output path already
        exists.  No file is created or modified in this case.

    Notes
    -----
    * No inference is triggered and no datasets are loaded.
    * The raw response text is preserved verbatim and flagged as requiring
      review before publication.
    * Error messages are sanitised to remove paths and credentials.
    * The file is written atomically (temp file + ``os.link``) so a
      failure never leaves a partial file.
    * The existing file at *output_path* is never overwritten.
    """
    # Validate before writing anything.
    _validate_result(result, settings)

    target = Path(output_path)

    # Never overwrite an existing file (or directory, or anything else).
    if target.exists() or target.is_symlink():
        raise ExportError(
            f"output path already exists: {target}; refusing to overwrite"
        )

    # Ensure the parent directory exists.
    parent = target.parent
    if not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)

    # Build the export dict (allowlisted fields only).
    export_dict = _build_export_dict(result, settings)

    # Write to a temporary file in the same directory, then atomically
    # publish it to the target.
    #
    # On Windows, os.rename() is atomic within the same volume and fails
    # with FileExistsError if the target already exists (it does NOT
    # overwrite), so we never clobber an existing file.
    #
    # On POSIX, os.rename() silently overwrites the target, so we use
    # os.link() instead: it is atomic and raises FileExistsError if the
    # target already exists.  After the link succeeds we remove the
    # temporary source file.
    #
    # In both cases the temporary file is cleaned up on any failure.
    fd, tmp_path = tempfile.mkstemp(
        prefix=".export-",
        suffix=".json.tmp",
        dir=str(parent),
    )
    fd_owned = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            fd_owned = True
            json.dump(export_dict, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        # Atomic publish without overwriting.
        if os.name == "nt":
            # os.rename on Windows moves the file; the temporary path no
            # longer exists.  Do NOT unlink it afterwards — another
            # process could have reused the filename by then.
            os.rename(tmp_path, str(target))
        else:
            # os.link creates a second hard link to the same inode; the
            # temporary path still exists and must be removed.
            os.link(tmp_path, str(target))
    except BaseException:
        # If os.fdopen raised before taking ownership of the descriptor,
        # close it explicitly to avoid leaking the fd.
        if not fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        # Clean up the temporary file on any failure.
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    else:
        # Publish succeeded.  On POSIX the temporary path still exists
        # (os.link created a second hard link); remove it.  On Windows
        # os.rename already moved the file, so the temporary path no
        # longer exists and must NOT be unlinked.
        if os.name != "nt":
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return target
