"""Phase 5c.1 — isolated execution environment and evaluation-runner foundation.

This module provides the *environment* in which a future inference process
will run.  It deliberately does **not** implement live inference, evidence
ingestion, scoring, benchmarking, result export, MITRE ATT&CK integration or
guided SOC investigation — those arrive in later phases.

Design goals
------------
* **Process isolation.**  Every evaluation run executes in a fresh
  ``multiprocessing`` child process.  Previously imported modules, cached
  ``Settings`` objects and inherited environment variables in the parent
  cannot contaminate the run.
* **Path redirection *before* import.**  All Fortis storage paths
  (``FORTIS_DATA_DIR``, ``FORTIS_MODELS_DIR``, ``DB_PATH``,
  ``CHROMA_PERSIST_DIR``, ``UPLOAD_DIR``, ``REPORT_DIR``) are pointed at a
  per-run temporary directory *before* any ``core.*`` module is imported,
  because ``core.config`` reads them at import time.  The redirection is
  applied only inside the child process; the parent's ``os.environ`` is
  never modified.
* **User data is never touched.**  The temporary directory is created under
  the OS temp area, so the user's real ``active_model.json``, downloaded
  models, engagements, documents, reports and database are unreachable.
* **Development-only by default.**  The runner uses the physically separate
  development input / ground-truth files and never opens held-out files.
* **Ground-truth separation.**  Only the analyst question and supporting
  evidence are exposed to the (future) inference process; ground truth stays
  in the parent process and is never passed to the child.
* **Explicit backend configuration.**  The child is explicitly configured to
  use the Ollama backend, the local loopback endpoint and the reference
  model *before* importing any Fortis application module.  Conflicting
  inherited environment variables cannot override these settings.
* **No silent fallback.**  Configurations B and C are explicitly unavailable
  and raise; the reference model and local-only Ollama endpoint are enforced
  and the stub backend is never substituted.
* **No import side effects.**  Importing this module creates no temporary
  directories, sets no environment variables and imports no Fortis
  application modules.
"""

from __future__ import annotations

import multiprocessing
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from evaluation.config import (
    BASELINE_COMMIT,
    EvaluationSettings,
    REFERENCE_MODEL,
    build_settings,
)
from evaluation.dataset_loader import (
    DATASET_VERSION,
    Dataset,
    DatasetError,
    PublicCase,
    load_dataset,
)

__all__ = [
    "EvaluationEnvironmentError",
    "ConfigurationUnavailableError",
    "ReferenceModelViolationError",
    "EvaluationRun",
    "prepare_environment",
    "run_evaluation",
    "run_evaluation_in_process",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class EvaluationEnvironmentError(RuntimeError):
    """Raised when the isolated environment cannot be prepared or validated."""


class ConfigurationUnavailableError(EvaluationEnvironmentError):
    """Raised when a baseline configuration is not yet implemented.

    B and C must never silently execute as A, so this is raised *before* any
    temporary resources are created.
    """

    def __init__(self, baseline: str) -> None:
        self.baseline = baseline
        super().__init__(
            f"baseline configuration {baseline!r} is not implemented; "
            f"only {sorted(BASELINE_COMMIT)} is available. "
            "Refusing to silently execute as A."
        )


class ReferenceModelViolationError(EvaluationEnvironmentError):
    """Raised when the reference model or local-only endpoint is not honoured."""


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluationRun:
    """Outcome of a single isolated evaluation run.

    ``results`` is intentionally a placeholder: scoring is a later phase.
    The important guarantees here are that the run happened in an isolated
    environment with the correct configuration and dataset.
    """

    baseline: str
    split: str
    dataset_version: str
    dataset_fingerprint: str
    reference_model: str
    case_ids: tuple[str, ...]
    results: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Environment preparation (parent process)
# ---------------------------------------------------------------------------

# The exact Fortis storage keys that must be redirected before import.
_STORAGE_KEYS = (
    "FORTIS_DATA_DIR",
    "FORTIS_MODELS_DIR",
    "DB_PATH",
    "CHROMA_PERSIST_DIR",
    "UPLOAD_DIR",
    "REPORT_DIR",
)


def _validate_settings(settings: EvaluationSettings) -> None:
    """Enforce the reference model and local-only endpoint.

    ``EvaluationSettings`` is frozen and already rejects non-reference models
    and non-loopback hosts at construction time; this is a defensive second
    check so a hand-built settings object cannot sneak a different model in.
    """
    if settings.ollama.model != REFERENCE_MODEL:
        raise ReferenceModelViolationError(
            f"reference model must be {REFERENCE_MODEL!r}, got {settings.ollama.model!r}"
        )
    if not settings.ollama.base_url.startswith(("http://127.0.0.1", "http://localhost")):
        raise ReferenceModelViolationError(
            f"Ollama endpoint must be loopback, got {settings.ollama.base_url!r}"
        )


def _build_child_env(tmp_root: Path) -> dict[str, str]:
    """Build the explicit environment for the isolated child process.

    This dict is passed to the child via ``multiprocessing.Process(env=...)``
    or set inside the child before importing any Fortis module.  It includes:

    * All six Fortis storage paths redirected into the temporary root.
    * ``FORTIS_LLM_BACKEND=ollama`` — forces the Ollama backend, overriding
      any inherited ``stub`` or ``auto`` setting.
    * ``FORTIS_OLLAMA_HOST`` — the local loopback endpoint.
    * ``FORTIS_OLLAMA_MODEL`` — the agreed reference model.

    The parent's ``os.environ`` is never modified.
    """
    env: dict[str, str] = {
        "FORTIS_DATA_DIR": str(tmp_root),
        "FORTIS_MODELS_DIR": str(tmp_root / "models"),
        "DB_PATH": str(tmp_root / "engagements.sqlite3"),
        "CHROMA_PERSIST_DIR": str(tmp_root / "chroma"),
        "UPLOAD_DIR": str(tmp_root / "uploads"),
        "REPORT_DIR": str(tmp_root / "reports"),
        # Explicit backend configuration — overrides any inherited values.
        "FORTIS_LLM_BACKEND": "ollama",
        "FORTIS_OLLAMA_HOST": "http://127.0.0.1:11434",
        "FORTIS_OLLAMA_MODEL": REFERENCE_MODEL,
    }
    return env


def prepare_environment(
    settings: EvaluationSettings,
    *,
    development_inputs_path: str | Path,
    development_truths_path: str | Path,
) -> tuple[Path, Dataset]:
    """Prepare an isolated environment for one evaluation run.

    Creates a fresh temporary directory and loads the *development-only*
    dataset from the physically separate development files (held-out files
    are never opened).  The parent's ``os.environ`` is **not** modified;
    the child process receives its own explicit environment dict.

    Returns the temporary root and the loaded dataset.  The caller is
    responsible for cleaning up the temporary directory.
    """
    _validate_settings(settings)

    if settings.baseline not in BASELINE_COMMIT:
        raise ConfigurationUnavailableError(settings.baseline)

    tmp_root = Path(tempfile.mkdtemp(prefix="fortis-eval-"))
    try:
        # Development-only: physically separate files, held-out never touched.
        dataset = load_dataset(
            inputs_path=development_inputs_path,
            truths_path=development_truths_path,
            include_held_out=False,
            development_inputs_path=development_inputs_path,
            development_truths_path=development_truths_path,
        )
    except BaseException:
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise

    return tmp_root, dataset


# ---------------------------------------------------------------------------
# In-process execution (runs inside the isolated child)
# ---------------------------------------------------------------------------


def _public_payload(case: PublicCase) -> dict[str, Any]:
    """Serialise only what the inference process may see.

    Only the analyst question and supporting evidence are exposed.  Case
    identifiers, category labels, dataset splits and ground truth (expected
    action, justification, findings) are deliberately excluded — they never
    cross into the inference side.
    """
    return {
        "question": case.question,
        "evidence": [{"id": e.id, "text": e.text} for e in case.evidence],
    }


def run_evaluation_in_process(
    settings: EvaluationSettings,
    dataset: Dataset,
    inference_fn: Callable[[dict[str, Any]], Any] | None = None,
) -> EvaluationRun:
    """Execute one evaluation run in the *current* process.

    This is the function that runs inside the isolated child process.  It
    receives only the public cases (question + evidence) — never ground
    truth — and an optional ``inference_fn`` that performs the actual
    inference.  When ``inference_fn`` is ``None`` (the default for Phase
    5c.1) no inference is performed; the run simply validates the
    environment and returns the case manifest.

    The inference callback receives only ``question`` and ``evidence``.
    Case identifiers are retained separately in the parent for matching
    results to cases.
    """
    _validate_settings(settings)

    if settings.baseline not in BASELINE_COMMIT:
        raise ConfigurationUnavailableError(settings.baseline)

    # Only public cases are exposed; ground truth is never passed here.
    public_cases = [_public_payload(c) for c in dataset.cases]
    case_ids = tuple(c.id for c in dataset.cases)

    results: dict[str, Any] = {}
    if inference_fn is not None:
        for case_id, payload in zip(case_ids, public_cases):
            results[case_id] = inference_fn(payload)

    return EvaluationRun(
        baseline=settings.baseline,
        split="development",
        dataset_version=dataset.version,
        dataset_fingerprint=dataset.fingerprint,
        reference_model=settings.ollama.model,
        case_ids=case_ids,
        results=results,
    )


def _execute_public_cases(
    public_cases: list[dict[str, Any]],
    inference_fn: Callable[[dict[str, Any]], Any] | None,
) -> list[Any]:
    """Execute inference over public cases and return results in order.

    The child never receives case identifiers — results are returned as an
    ordered list that the parent matches to case IDs by position.
    """
    if inference_fn is None:
        return []
    return [inference_fn(payload) for payload in public_cases]


# ---------------------------------------------------------------------------
# Process-isolated entry point (parent process)
# ---------------------------------------------------------------------------


def _child_main(
    settings: EvaluationSettings,
    child_env: dict[str, str],
    public_cases: list[dict[str, Any]],
    inference_fn: Callable[[dict[str, Any]], Any] | None,
    result_queue: "multiprocessing.Queue",
) -> None:
    """Entry point executed in the fresh child process.

    The child receives:
    * ``settings`` — the frozen evaluation settings.
    * ``child_env`` — the explicit environment dict (storage paths, backend,
      model).  This is applied to the child's ``os.environ`` *before* any
      Fortis module is imported, so ``core.config`` reads the correct values
      at import time.  Conflicting inherited environment variables are
      overridden.
    * ``public_cases`` — the public inference inputs (question + evidence
      per case).  Ground truth is never present.
    * ``inference_fn`` — optional picklable inference callback.
    * ``result_queue`` — the queue for returning the result to the parent.

    The child does **not** receive case identifiers, category labels,
    dataset splits, ground truth objects or ground truth file paths.
    Results are returned as an ordered list; the parent matches them to
    case IDs by position.

    Any exception is captured and forwarded to the parent through the queue
    so the parent can re-raise it in its own context.
    """
    try:
        # Apply the explicit environment BEFORE importing any Fortis module.
        # This ensures core.config reads the correct values at import time.
        # The parent's os.environ is never modified.
        os.environ.update(child_env)

        ordered_results = _execute_public_cases(public_cases, inference_fn)
        result_queue.put(("ok", ordered_results))
    except BaseException as exc:  # noqa: BLE001 - forward to parent
        result_queue.put(("error", exc))


def run_evaluation(
    settings: EvaluationSettings,
    *,
    development_inputs_path: str | Path,
    development_truths_path: str | Path,
    inference_fn: Callable[[dict[str, Any]], Any] | None = None,
    timeout_seconds: float | None = None,
) -> EvaluationRun:
    """Run one isolated evaluation in a fresh child process.

    * A temporary environment is prepared in the parent (development dataset
      validated) and the public inference inputs (question + evidence per
      case) are extracted.  Ground truth stays in the parent.
    * The child is a brand-new interpreter: no previously imported Fortis
      modules, no cached ``Settings``, no inherited evaluation state.
    * The child's environment is explicitly configured (storage paths,
      Ollama backend, reference model) before importing any Fortis module.
      Conflicting inherited environment variables cannot override these.
    * On success, exception or timeout the temporary directory is removed.
    * ``inference_fn`` must be picklable (a top-level function) because it
      is sent to the child.  Pass ``None`` for Phase 5c.1 (no inference yet).
    * The result queue is drained *before* joining the child to avoid the
      pipe-buffer deadlock that occurs with large payloads.
    """
    # Validate configuration *before* creating any temporary resources so an
    # unavailable baseline never leaves a stray directory behind.
    _validate_settings(settings)
    if settings.baseline not in BASELINE_COMMIT:
        raise ConfigurationUnavailableError(settings.baseline)

    tmp_root, dataset = prepare_environment(
        settings,
        development_inputs_path=development_inputs_path,
        development_truths_path=development_truths_path,
    )
    try:
        # Extract public inference inputs in the parent.  Ground truth is
        # never passed to the child.  Case IDs remain exclusively in the
        # parent for result matching.
        public_cases = [_public_payload(c) for c in dataset.cases]
        case_ids = tuple(c.id for c in dataset.cases)

        ctx = multiprocessing.get_context("spawn")
        result_queue: multiprocessing.Queue = ctx.Queue()

        # Build the child's explicit environment.  This is passed to the
        # child process so that core.config reads the correct values at
        # import time.  The parent's os.environ is never modified.
        child_env = _build_child_env(tmp_root)

        child = ctx.Process(
            target=_child_main,
            args=(
                settings,
                child_env,
                public_cases,
                inference_fn,
                result_queue,
            ),
            daemon=True,
        )
        child.start()

        # Drain the result queue BEFORE joining the child.  This avoids the
        # pipe-buffer deadlock: if the child writes a large payload and the
        # parent joins first, the child can block on flushing the pipe.
        try:
            status, payload = result_queue.get(timeout=timeout_seconds)
        except Exception as exc:  # noqa: BLE001
            # Timeout or no result — clean up the child.
            if child.is_alive():
                child.terminate()
                child.join(timeout=5)
                if child.is_alive():
                    child.kill()
                    child.join(timeout=5)
            if timeout_seconds is not None:
                raise EvaluationEnvironmentError(
                    f"evaluation run timed out after {timeout_seconds}s"
                ) from exc
            raise EvaluationEnvironmentError(
                "evaluation child produced no result"
            ) from exc

        # Now that the queue is drained, join the child to reap it.
        child.join(timeout=5)
        if child.is_alive():
            child.terminate()
            child.join(timeout=5)
            if child.is_alive():
                child.kill()
                child.join(timeout=5)

        if status == "error":
            raise payload

        # Match ordered results to case IDs in the parent.  Validate the
        # count to prevent silent mismatches or missing results.
        ordered_results: list[Any] = payload
        if inference_fn is not None and len(ordered_results) != len(case_ids):
            raise EvaluationEnvironmentError(
                f"result count mismatch: child returned {len(ordered_results)} "
                f"results for {len(case_ids)} cases"
            )

        results: dict[str, Any] = {}
        if inference_fn is not None:
            for case_id, result in zip(case_ids, ordered_results):
                results[case_id] = result

        return EvaluationRun(
            baseline=settings.baseline,
            split="development",
            dataset_version=dataset.version,
            dataset_fingerprint=dataset.fingerprint,
            reference_model=settings.ollama.model,
            case_ids=case_ids,
            results=results,
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Convenience: build a development-only settings object
# ---------------------------------------------------------------------------


def development_settings(baseline: str = "A") -> EvaluationSettings:
    """Build a frozen, development-only settings object for baseline A.

    Raises :class:`ConfigurationUnavailableError` for B and C so they can
    never silently execute as A.
    """
    if baseline not in BASELINE_COMMIT:
        raise ConfigurationUnavailableError(baseline)
    return build_settings(baseline=baseline)
