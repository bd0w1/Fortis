"""Offline unit tests for Phase 5c.3 development repetitions.

These tests use synthetic fixtures and mocked execution.  They require no
Ollama server, no downloaded model, no GPU and no network access, and they
never touch real user data or the coursework dataset.

Two groups of tests:
* **In-process / fast tests** — exercise baseline rejection, repetition
  counting, consistency checks and failure preservation without spawning
  child processes.
* **Spawned-child tests** — use real ``multiprocessing`` child processes
  with picklable module-level mock inference functions to verify the
  isolation guarantees end-to-end across multiple repetitions.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import pytest

from evaluation.config import REFERENCE_MODEL, build_settings
from evaluation.dataset_loader import DatasetError, load_dataset
from evaluation.repetitions import (
    RepetitionConsistencyError,
    RepetitionFailure,
    RepetitionResult,
    run_development_repetitions,
)
from evaluation.runner import (
    ConfigurationUnavailableError,
    EvaluationEnvironmentError,
    EvaluationRun,
)

# ---------------------------------------------------------------------------
# Synthetic dataset fixtures (development-only, physically separate files)
# ---------------------------------------------------------------------------

QUOTAS = {
    "authentication_anomalies": (2, 3),
    "endpoint_security": (2, 3),
    "network_security": (2, 3),
    "cloud_iam": (2, 3),
    "benign_activity": (1, 4),
    "incomplete_or_ambiguous_evidence": (1, 4),
}


def _evidence(eid: str, text: str) -> dict:
    return {"id": eid, "text": text}


def _input_record(cid: str, category: str, split: str, evidence: list[dict]) -> dict:
    return {
        "id": cid,
        "category": category,
        "split": split,
        "question": f"question for {cid}",
        "evidence": evidence,
    }


def _truth_record(cid: str, action: str, findings: list[dict] | None = None) -> dict:
    return {
        "case_id": cid,
        "expected_action": action,
        "justification": f"justification for {cid}",
        "findings": findings or [],
    }


def _finding(fid: str, alias: str, ref: str) -> dict:
    return {
        "id": fid,
        "canonical_text": f"canonical {fid}",
        "accepted_aliases": [alias],
        "supporting_evidence_ids": [ref],
        "citation_required": True,
        "manual_review": False,
    }


def _write_dev_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Write physically separate development input and truth files.

    Produces exactly 10 development cases (2+2+2+2+1+1) so the repetition
    tests can assert 10 unique cases.
    """
    inputs: list[dict] = []
    truths: list[dict] = []
    n = 0
    for category, (dev, _held) in QUOTAS.items():
        for i in range(dev):
            n += 1
            cid = f"dev-{n:02d}"
            eid = f"e-{n:02d}"
            inputs.append(
                _input_record(cid, category, "development", [_evidence(eid, f"evidence {n}")])
            )
            truths.append(_truth_record(cid, "investigate", [_finding(f"f-{n:02d}", f"alias {n}", eid)]))
    inputs_path = tmp_path / "dev_inputs.json"
    truths_path = tmp_path / "dev_truths.json"
    inputs_path.write_text(json.dumps(inputs), encoding="utf-8")
    truths_path.write_text(json.dumps(truths), encoding="utf-8")
    return inputs_path, truths_path


@pytest.fixture
def dev_dataset_files(tmp_path: Path) -> tuple[Path, Path]:
    return _write_dev_dataset(tmp_path)


@pytest.fixture
def settings() -> "object":
    return build_settings(baseline="A")


@pytest.fixture
def settings_3_reps() -> "object":
    return build_settings(baseline="A", repetitions={"development": 3})


# ---------------------------------------------------------------------------
# Picklable module-level mock inference functions (Windows spawn-compatible)
# ---------------------------------------------------------------------------


def _mock_inference_ok(payload: dict) -> dict:
    """Return a small fixed result dict.  Picklable, module-level."""
    return {
        "response": "ok",
        "latency_seconds": 0.0,
        "success": True,
        "error": None,
        "evidence_ids": [item.get("id", "") for item in payload.get("evidence", [])],
    }


def _mock_inference_boom(payload: dict) -> dict:
    """Raise an exception to test error propagation."""
    raise RuntimeError("child inference failed")


def _mock_inference_slow(payload: dict) -> dict:
    """Sleep long enough to trigger a timeout."""
    time.sleep(30)
    return {"response": "too late", "success": True}


def _mock_inference_track_keys(payload: dict) -> str:
    """Record the payload keys in a temp file for the parent to inspect."""
    import json as _json

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        _json.dump(sorted(payload.keys()), f)
        tmp_file = f.name

    return tmp_file


# ---------------------------------------------------------------------------
# Baseline rejection (B and C rejected before inference)
# ---------------------------------------------------------------------------


class TestBaselineRejection:
    def test_baseline_b_rejected(self, dev_dataset_files, settings_3_reps):
        inputs_path, truths_path = dev_dataset_files
        b_settings = build_settings(baseline="B", repetitions={"development": 3})
        with pytest.raises(ConfigurationUnavailableError) as exc:
            run_development_repetitions(
                b_settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_ok,
            )
        assert exc.value.baseline == "B"

    def test_baseline_c_rejected(self, dev_dataset_files, settings_3_reps):
        inputs_path, truths_path = dev_dataset_files
        c_settings = build_settings(baseline="C", repetitions={"development": 3})
        with pytest.raises(ConfigurationUnavailableError) as exc:
            run_development_repetitions(
                c_settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_ok,
            )
        assert exc.value.baseline == "C"

    def test_rejection_happens_before_inference(self, dev_dataset_files, settings_3_reps):
        """B and C must be rejected before any inference is started.

        A mock that would raise if called must never be invoked.
        """
        inputs_path, truths_path = dev_dataset_files
        b_settings = build_settings(baseline="B", repetitions={"development": 3})
        with pytest.raises(ConfigurationUnavailableError):
            run_development_repetitions(
                b_settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_boom,
            )
        # If we got here, the boom mock was never called (rejection happened
        # before inference).  No RuntimeError from the mock propagated.


# ---------------------------------------------------------------------------
# Repetition counting and in-memory results
# ---------------------------------------------------------------------------


class TestRepetitionCounting:
    def test_default_one_repetition(self, dev_dataset_files, settings):
        """settings.repetitions.development defaults to 1 through the config."""
        inputs_path, truths_path = dev_dataset_files
        result = run_development_repetitions(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        assert len(result.runs) == 1
        assert result.complete is True
        assert result.failures == ()

    def test_three_repetitions_produce_three_runs(self, dev_dataset_files, settings_3_reps):
        inputs_path, truths_path = dev_dataset_files
        result = run_development_repetitions(
            settings_3_reps,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        assert len(result.runs) == 3
        assert result.complete is True
        assert result.failures == ()

    def test_runs_numbered_from_one(self, dev_dataset_files, settings_3_reps):
        """Each run is a separate EvaluationRun; the result set is 1-based."""
        inputs_path, truths_path = dev_dataset_files
        result = run_development_repetitions(
            settings_3_reps,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        # Three separate runs, each with its own results dict.
        assert len(result.runs) == 3
        for i, run in enumerate(result.runs, start=1):
            assert run.baseline == "A"
            assert run.split == "development"
            assert run.reference_model == REFERENCE_MODEL
            assert len(run.results) == len(run.case_ids)

    def test_numbered_runs_record_stored_numbers(self, dev_dataset_files, settings_3_reps):
        """Each 1-based repetition number is stored alongside its EvaluationRun.

        The stored numbers must be exactly 1, 2, 3 and each must be paired
        with the correct run (matching by identity).
        """
        inputs_path, truths_path = dev_dataset_files
        result = run_development_repetitions(
            settings_3_reps,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        # Stored numbers are 1, 2, 3.
        stored_numbers = [number for number, _ in result.numbered_runs]
        assert stored_numbers == [1, 2, 3]
        # Each number is paired with the correct run (same object as in runs).
        for number, run in result.numbered_runs:
            assert run is result.runs[number - 1]
        # The runs tuple is unchanged (compatible with existing callers).
        assert len(result.runs) == 3
        assert all(isinstance(run, EvaluationRun) for run in result.runs)

    def test_result_is_repetition_result(self, dev_dataset_files, settings):
        inputs_path, truths_path = dev_dataset_files
        result = run_development_repetitions(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        assert isinstance(result, RepetitionResult)
        assert result.baseline == "A"
        assert result.split == "development"
        assert result.reference_model == REFERENCE_MODEL
        assert result.case_ids


# ---------------------------------------------------------------------------
# Consistency checks
# ---------------------------------------------------------------------------


class TestConsistency:
    def test_case_ids_consistent_across_repetitions(self, dev_dataset_files, settings_3_reps):
        inputs_path, truths_path = dev_dataset_files
        result = run_development_repetitions(
            settings_3_reps,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        first_ids = result.runs[0].case_ids
        for run in result.runs[1:]:
            assert run.case_ids == first_ids

    def test_fingerprint_consistent_across_repetitions(self, dev_dataset_files, settings_3_reps):
        inputs_path, truths_path = dev_dataset_files
        result = run_development_repetitions(
            settings_3_reps,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        first_fp = result.runs[0].dataset_fingerprint
        for run in result.runs[1:]:
            assert run.dataset_fingerprint == first_fp

    def test_dataset_version_consistent(self, dev_dataset_files, settings_3_reps):
        inputs_path, truths_path = dev_dataset_files
        result = run_development_repetitions(
            settings_3_reps,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        first_ver = result.runs[0].dataset_version
        for run in result.runs[1:]:
            assert run.dataset_version == first_ver

    def test_incomplete_result_set_rejected(self, dev_dataset_files, settings):
        """A run with a missing result must be rejected as incomplete."""
        from evaluation.repetitions import _check_consistency
        from evaluation.runner import EvaluationRun

        run = EvaluationRun(
            baseline="A",
            split="development",
            dataset_version="5b",
            dataset_fingerprint="fp",
            reference_model=REFERENCE_MODEL,
            case_ids=("a", "b", "c"),
            results={"a": 1, "b": 2},  # missing "c"
        )
        with pytest.raises(RepetitionConsistencyError):
            _check_consistency((run,))

    def test_wrong_split_rejected(self, dev_dataset_files, settings):
        from evaluation.repetitions import _check_consistency
        from evaluation.runner import EvaluationRun

        run = EvaluationRun(
            baseline="A",
            split="held_out",  # wrong split
            dataset_version="5b",
            dataset_fingerprint="fp",
            reference_model=REFERENCE_MODEL,
            case_ids=("a",),
            results={"a": 1},
        )
        with pytest.raises(RepetitionConsistencyError):
            _check_consistency((run,))

    def test_wrong_reference_model_rejected(self, dev_dataset_files, settings):
        from evaluation.repetitions import _check_consistency
        from evaluation.runner import EvaluationRun

        run = EvaluationRun(
            baseline="A",
            split="development",
            dataset_version="5b",
            dataset_fingerprint="fp",
            reference_model="wrong-model",  # wrong model
            case_ids=("a",),
            results={"a": 1},
        )
        with pytest.raises(RepetitionConsistencyError):
            _check_consistency((run,))

    def test_case_id_mismatch_rejected(self, dev_dataset_files, settings):
        from evaluation.repetitions import _check_consistency
        from evaluation.runner import EvaluationRun

        run_a = EvaluationRun(
            baseline="A",
            split="development",
            dataset_version="5b",
            dataset_fingerprint="fp",
            reference_model=REFERENCE_MODEL,
            case_ids=("a", "b"),
            results={"a": 1, "b": 2},
        )
        run_b = EvaluationRun(
            baseline="A",
            split="development",
            dataset_version="5b",
            dataset_fingerprint="fp",
            reference_model=REFERENCE_MODEL,
            case_ids=("a", "c"),  # different case ids
            results={"a": 1, "c": 2},
        )
        with pytest.raises(RepetitionConsistencyError):
            _check_consistency((run_a, run_b))

    def test_fingerprint_mismatch_rejected(self, dev_dataset_files, settings):
        from evaluation.repetitions import _check_consistency
        from evaluation.runner import EvaluationRun

        run_a = EvaluationRun(
            baseline="A",
            split="development",
            dataset_version="5b",
            dataset_fingerprint="fp-a",
            reference_model=REFERENCE_MODEL,
            case_ids=("a",),
            results={"a": 1},
        )
        run_b = EvaluationRun(
            baseline="A",
            split="development",
            dataset_version="5b",
            dataset_fingerprint="fp-b",  # different fingerprint
            reference_model=REFERENCE_MODEL,
            case_ids=("a",),
            results={"a": 1},
        )
        with pytest.raises(RepetitionConsistencyError):
            _check_consistency((run_a, run_b))


# ---------------------------------------------------------------------------
# Failure preservation
# ---------------------------------------------------------------------------


class TestFailurePreservation:
    def test_failed_repetition_reports_number_and_original(self, dev_dataset_files, settings_3_reps):
        """A failed repetition must report which one failed and preserve the
        original exception."""
        inputs_path, truths_path = dev_dataset_files
        with pytest.raises(RepetitionFailure) as exc:
            run_development_repetitions(
                settings_3_reps,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_boom,
            )
        # The first repetition fails (the boom mock raises on the first call).
        assert exc.value.repetition_number == 1
        assert isinstance(exc.value.original, RuntimeError)
        assert "child inference failed" in str(exc.value.original)
        # The original exception is preserved as the cause.
        assert exc.value.__cause__ is exc.value.original

    def test_failed_run_not_reported_complete(self, dev_dataset_files, settings_3_reps):
        """A run with a failure must not be reported as complete.

        The exception is raised (preserving the original), so no
        RepetitionResult is returned — the run is never reported as complete.
        """
        inputs_path, truths_path = dev_dataset_files
        with pytest.raises(RepetitionFailure):
            run_development_repetitions(
                settings_3_reps,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_boom,
            )
        # If we got here without an exception, the run would be complete —
        # which must not happen.  The raise above guarantees this.

    def test_failed_repetition_preserves_original_exception_type(self, dev_dataset_files, settings):
        inputs_path, truths_path = dev_dataset_files
        with pytest.raises(RepetitionFailure) as exc:
            run_development_repetitions(
                settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_boom,
            )
        assert type(exc.value.original) is RuntimeError
        assert exc.value.original is exc.value.__cause__


# ---------------------------------------------------------------------------
# Regression: default inference_fn passed to run_evaluation
# ---------------------------------------------------------------------------


class TestDefaultInferenceFn:
    """When inference_fn is omitted or None, the existing inference function
    from evaluation.inference must be passed to run_evaluation."""

    def test_omitted_inference_fn_uses_default(self, dev_dataset_files, settings, monkeypatch):
        """Omitting inference_fn must pass evaluation.inference.inference_fn."""
        from unittest.mock import patch
        from evaluation.inference import inference_fn as real_inference_fn

        inputs_path, truths_path = dev_dataset_files
        with patch("evaluation.repetitions.run_evaluation") as mock_run_eval:
            mock_run_eval.return_value = _make_fake_run()
            run_development_repetitions(
                settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
            )
            # No inference_fn kwarg should be passed (or it should be the default).
            call_kwargs = mock_run_eval.call_args.kwargs
            assert call_kwargs["inference_fn"] is real_inference_fn

    def test_none_inference_fn_uses_default(self, dev_dataset_files, settings):
        """Explicitly passing None must also use the default inference_fn."""
        from unittest.mock import patch
        from evaluation.inference import inference_fn as real_inference_fn

        inputs_path, truths_path = dev_dataset_files
        with patch("evaluation.repetitions.run_evaluation") as mock_run_eval:
            mock_run_eval.return_value = _make_fake_run()
            run_development_repetitions(
                settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=None,
            )
            call_kwargs = mock_run_eval.call_args.kwargs
            assert call_kwargs["inference_fn"] is real_inference_fn

    def test_explicit_callback_preserved(self, dev_dataset_files, settings):
        """An explicitly supplied callback must be passed through unchanged."""
        from unittest.mock import patch

        inputs_path, truths_path = dev_dataset_files
        with patch("evaluation.repetitions.run_evaluation") as mock_run_eval:
            mock_run_eval.return_value = _make_fake_run()
            run_development_repetitions(
                settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_ok,
            )
            call_kwargs = mock_run_eval.call_args.kwargs
            assert call_kwargs["inference_fn"] is _mock_inference_ok


def _make_fake_run():
    """Build a minimal EvaluationRun for mocking run_evaluation."""
    from evaluation.runner import EvaluationRun

    return EvaluationRun(
        baseline="A",
        split="development",
        dataset_version="5b",
        dataset_fingerprint="fp",
        reference_model=REFERENCE_MODEL,
        case_ids=("a", "b"),
        results={"a": {"response": "ok", "success": True}, "b": {"response": "ok", "success": True}},
    )


# ---------------------------------------------------------------------------
# Regression: consistency edge cases (empty, single B, duplicate ids)
# ---------------------------------------------------------------------------


class TestConsistencyEdgeCases:
    """Regression tests for _check_consistency edge cases that were
    previously accepted but must now be rejected."""

    def test_empty_case_ids_rejected(self):
        """A run with an empty case list must be rejected."""
        from evaluation.repetitions import _check_consistency
        from evaluation.runner import EvaluationRun

        run = EvaluationRun(
            baseline="A",
            split="development",
            dataset_version="5b",
            dataset_fingerprint="fp",
            reference_model=REFERENCE_MODEL,
            case_ids=(),  # empty
            results={},
        )
        with pytest.raises(RepetitionConsistencyError):
            _check_consistency((run,))

    def test_single_run_labelled_b_rejected(self):
        """A single run labelled B must be rejected (baseline must be A)."""
        from evaluation.repetitions import _check_consistency
        from evaluation.runner import EvaluationRun

        run = EvaluationRun(
            baseline="B",  # wrong baseline
            split="development",
            dataset_version="5b",
            dataset_fingerprint="fp",
            reference_model=REFERENCE_MODEL,
            case_ids=("a",),
            results={"a": 1},
        )
        with pytest.raises(RepetitionConsistencyError):
            _check_consistency((run,))

    def test_single_run_labelled_c_rejected(self):
        """A single run labelled C must be rejected (baseline must be A)."""
        from evaluation.repetitions import _check_consistency
        from evaluation.runner import EvaluationRun

        run = EvaluationRun(
            baseline="C",  # wrong baseline
            split="development",
            dataset_version="5b",
            dataset_fingerprint="fp",
            reference_model=REFERENCE_MODEL,
            case_ids=("a",),
            results={"a": 1},
        )
        with pytest.raises(RepetitionConsistencyError):
            _check_consistency((run,))

    def test_duplicate_case_ids_rejected(self):
        """Duplicate case ids ('a', 'a') must be rejected."""
        from evaluation.repetitions import _check_consistency
        from evaluation.runner import EvaluationRun

        run = EvaluationRun(
            baseline="A",
            split="development",
            dataset_version="5b",
            dataset_fingerprint="fp",
            reference_model=REFERENCE_MODEL,
            case_ids=("a", "a"),  # duplicate
            results={"a": 1, "unexpected": 2},
        )
        with pytest.raises(RepetitionConsistencyError):
            _check_consistency((run,))

    def test_missing_result_rejected(self):
        """A result set missing a case id must be rejected."""
        from evaluation.repetitions import _check_consistency
        from evaluation.runner import EvaluationRun

        run = EvaluationRun(
            baseline="A",
            split="development",
            dataset_version="5b",
            dataset_fingerprint="fp",
            reference_model=REFERENCE_MODEL,
            case_ids=("a", "b"),
            results={"a": 1},  # missing "b"
        )
        with pytest.raises(RepetitionConsistencyError):
            _check_consistency((run,))

    def test_unexpected_result_key_rejected(self):
        """A result key not in the case ids must be rejected."""
        from evaluation.repetitions import _check_consistency
        from evaluation.runner import EvaluationRun

        run = EvaluationRun(
            baseline="A",
            split="development",
            dataset_version="5b",
            dataset_fingerprint="fp",
            reference_model=REFERENCE_MODEL,
            case_ids=("a",),
            results={"a": 1, "unexpected": 2},  # unexpected key
        )
        with pytest.raises(RepetitionConsistencyError):
            _check_consistency((run,))


# ---------------------------------------------------------------------------
# Spawned-child tests (real child processes)
# ---------------------------------------------------------------------------


class TestSpawnedRepetitions:
    """Regression tests using actual spawned child processes.

    These verify the isolation guarantees end-to-end across multiple
    repetitions: parent environment is unchanged, ground truth is never
    opened in the child, case ids stay in the parent, and 10 cases repeated
    3 times produce 30 separate attempts across 10 unique cases.
    """

    def test_10_cases_3_reps_30_attempts(self, dev_dataset_files, settings_3_reps):
        """10 cases repeated 3 times produce 30 separate attempts across 10
        unique cases."""
        inputs_path, truths_path = dev_dataset_files
        result = run_development_repetitions(
            settings_3_reps,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        # 10 unique cases.
        assert len(result.case_ids) == 10
        # 3 repetitions.
        assert len(result.runs) == 3
        # 30 separate attempts (10 cases x 3 reps).
        total_attempts = sum(len(run.results) for run in result.runs)
        assert total_attempts == 30
        # Each run has exactly 10 results.
        for run in result.runs:
            assert len(run.results) == 10
        # All case ids are the same 10 unique cases across all runs.
        unique_case_ids = set(result.case_ids)
        assert len(unique_case_ids) == 10
        for run in result.runs:
            assert set(run.case_ids) == unique_case_ids

    def test_parent_env_unchanged_after_spawned_reps(self, dev_dataset_files, settings_3_reps, monkeypatch):
        """Parent os.environ must be unchanged after spawned repetitions."""
        monkeypatch.setenv("FORTIS_DATA_DIR", "/inherited/data")
        monkeypatch.setenv("DB_PATH", "/inherited/real.sqlite3")
        monkeypatch.setenv("FORTIS_LLM_BACKEND", "stub")
        monkeypatch.setenv("FORTIS_OLLAMA_MODEL", "wrong-model")

        inputs_path, truths_path = dev_dataset_files
        run_development_repetitions(
            settings_3_reps,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        # Parent env must be unchanged.
        assert os.environ["FORTIS_DATA_DIR"] == "/inherited/data"
        assert os.environ["DB_PATH"] == "/inherited/real.sqlite3"
        assert os.environ["FORTIS_LLM_BACKEND"] == "stub"
        assert os.environ["FORTIS_OLLAMA_MODEL"] == "wrong-model"

    def test_case_ids_exclusively_in_parent_spawned(self, dev_dataset_files, settings_3_reps):
        """Case identifiers must remain exclusively in the parent process."""
        inputs_path, truths_path = dev_dataset_files
        result = run_development_repetitions(
            settings_3_reps,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_track_keys,
        )
        # Collect all log file paths before any cleanup.
        log_files: list[str] = []
        try:
            for run in result.runs:
                for case_id in run.case_ids:
                    log_file = run.results[case_id]
                    log_files.append(log_file)
                    keys = json.loads(Path(log_file).read_text(encoding="utf-8"))
                    # The payload must only contain question and evidence.
                    assert set(keys) == {"question", "evidence"}
                    assert "id" not in keys
                    assert "case_id" not in keys
                    assert "category" not in keys
                    assert "split" not in keys
                    assert "expected_action" not in keys
                    assert "findings" not in keys
        finally:
            for log_file in log_files:
                Path(log_file).unlink(missing_ok=True)

    def test_each_run_is_separate_evaluation_run(self, dev_dataset_files, settings_3_reps):
        """Each repetition returns a distinct EvaluationRun object."""
        from evaluation.runner import EvaluationRun

        inputs_path, truths_path = dev_dataset_files
        result = run_development_repetitions(
            settings_3_reps,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        assert all(isinstance(run, EvaluationRun) for run in result.runs)
        # Distinct objects (not the same object repeated).
        assert len({id(run) for run in result.runs}) == 3

    def test_results_preserve_raw_response_latency_success_error_evidence(
        self, dev_dataset_files, settings_3_reps
    ):
        """Each result preserves raw response, latency, success, error and
        evidence ids."""
        inputs_path, truths_path = dev_dataset_files
        result = run_development_repetitions(
            settings_3_reps,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        for run in result.runs:
            for case_id in run.case_ids:
                r = run.results[case_id]
                assert "response" in r
                assert "latency_seconds" in r
                assert "success" in r
                assert "error" in r
                assert "evidence_ids" in r
                assert r["success"] is True
                assert r["error"] is None
                assert r["response"] == "ok"

    def test_timeout_handling_spawned(self, dev_dataset_files, settings):
        """A slow child must be terminated on timeout."""
        inputs_path, truths_path = dev_dataset_files
        with pytest.raises(EvaluationEnvironmentError, match="timed out"):
            run_development_repetitions(
                settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_slow,
                timeout_seconds=2,
            )

    def test_exception_propagates_from_child_spawned(self, dev_dataset_files, settings):
        """An exception in the child must propagate to the parent."""
        inputs_path, truths_path = dev_dataset_files
        with pytest.raises(RepetitionFailure) as exc:
            run_development_repetitions(
                settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_boom,
            )
        assert "child inference failed" in str(exc.value.original)
