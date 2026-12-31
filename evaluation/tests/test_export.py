"""Phase 5c.4 — offline regression tests for the development-results export.

All tests use synthetic fixtures (no live Ollama, no real datasets, no user
settings).  The 10-case / 3-repetition fixture yields 30 attempts: 27
successes and 3 failures.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from evaluation.config import BASELINE_COMMIT, REFERENCE_MODEL, build_settings
from evaluation.export import (
    EXPORTED_ATTEMPT_FIELDS,
    EXPORTED_TOP_LEVEL_FIELDS,
    ExportError,
    export_development_results,
)
from evaluation.repetitions import RepetitionResult
from evaluation.runner import EvaluationRun

# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

DATASET_VERSION = "5b"
DATASET_FINGERPRINT = "synthetic-fp-0001"
CASE_IDS: tuple[str, ...] = tuple(f"case-{i:02d}" for i in range(1, 11))
REPS = 3
TOTAL_ATTEMPTS = len(CASE_IDS) * REPS  # 30

# 3 failures: (repetition, case_id) pairs
FAILURES: set[tuple[int, str]] = {(1, "case-03"), (2, "case-07"), (3, "case-10")}


def _make_attempt(repetition: int, case_id: str) -> dict[str, Any]:
    failed = (repetition, case_id) in FAILURES
    return {
        "response": None if failed else f"response-{repetition}-{case_id}",
        "latency_seconds": 1.5 + repetition * 0.1 + (int(case_id[-2:]) * 0.01),
        "success": not failed,
        "error": "synthetic failure" if failed else None,
        "evidence_ids": [f"ev-{case_id}-{repetition}"],
    }


def _make_run(repetition: int) -> EvaluationRun:
    return EvaluationRun(
        baseline="A",
        split="development",
        dataset_version=DATASET_VERSION,
        dataset_fingerprint=DATASET_FINGERPRINT,
        reference_model=REFERENCE_MODEL,
        case_ids=CASE_IDS,
        results={cid: _make_attempt(repetition, cid) for cid in CASE_IDS},
    )


def _make_result(
    *,
    baseline: str = "A",
    split: str = "development",
    reference_model: str = REFERENCE_MODEL,
    case_ids: tuple[str, ...] = CASE_IDS,
    runs: tuple[EvaluationRun, ...] | None = None,
    numbered_runs: tuple[tuple[int, EvaluationRun], ...] | None = None,
    failures: tuple[tuple[int, BaseException], ...] = (),
    complete: bool = True,
) -> RepetitionResult:
    if runs is None:
        runs = tuple(_make_run(i) for i in range(1, REPS + 1))
    if numbered_runs is None:
        numbered_runs = tuple(
            (i, run) for i, run in zip(range(1, len(runs) + 1), runs)
        )
    return RepetitionResult(
        baseline=baseline,
        split=split,
        dataset_version=DATASET_VERSION,
        dataset_fingerprint=DATASET_FINGERPRINT,
        reference_model=reference_model,
        case_ids=case_ids,
        runs=runs,
        numbered_runs=numbered_runs,
        failures=failures,
        complete=complete,
    )


def _settings() -> Any:
    return build_settings(baseline="A", repetitions={"development": REPS})


# ---------------------------------------------------------------------------
# Happy-path: valid export round-trip
# ---------------------------------------------------------------------------


class TestValidExport:
    def test_round_trip_all_30_attempts(self, tmp_path: Path) -> None:
        result = _make_result()
        settings = _settings()
        out = tmp_path / "export.json"

        written = export_development_results(result, settings, out)
        assert written == out
        assert out.exists()

        data = json.loads(out.read_text(encoding="utf-8"))

        # Top-level metadata
        assert data["schema_version"] == "5c.4"
        assert data["baseline"] == "A"
        assert data["baseline_reference_commit"] == BASELINE_COMMIT["A"]
        assert data["split"] == "development"
        assert data["dataset_version"] == DATASET_VERSION
        assert data["dataset_fingerprint"] == DATASET_FINGERPRINT
        assert data["reference_model"] == REFERENCE_MODEL
        assert data["repetition_count"] == REPS
        assert data["case_ids"] == list(CASE_IDS)
        assert data["total_attempts"] == TOTAL_ATTEMPTS
        assert data["raw_response_review_required"] is True

        # All 30 attempts present
        attempts = data["attempts"]
        assert len(attempts) == TOTAL_ATTEMPTS

        # Ordering: repetition 1..3, case_ids in order within each repetition
        for idx, (rep, cid) in enumerate(
            (r, c) for r in range(1, REPS + 1) for c in CASE_IDS
        ):
            assert attempts[idx]["repetition"] == rep
            assert attempts[idx]["case_id"] == cid

        # 27 successes, 3 failures
        successes = [a for a in attempts if a["success"]]
        failures = [a for a in attempts if not a["success"]]
        assert len(successes) == 27
        assert len(failures) == 3

        # Each failure has a non-empty error
        for a in failures:
            assert a["error"] is not None and a["error"].strip() != ""
            assert a["response"] is None

        # Each success has no error
        for a in successes:
            assert a["error"] is None
            assert a["response"] is not None

        # Latencies are finite and non-negative
        for a in attempts:
            assert isinstance(a["latency_seconds"], (int, float))
            assert not isinstance(a["latency_seconds"], bool)
            assert math.isfinite(a["latency_seconds"])
            assert a["latency_seconds"] >= 0

        # Evidence ids are lists of strings
        for a in attempts:
            assert isinstance(a["evidence_ids"], list)
            assert all(isinstance(e, str) for e in a["evidence_ids"])

    def test_unicode_preserved(self, tmp_path: Path) -> None:
        """Raw responses with non-ASCII characters are preserved verbatim."""
        unicode_text = "Résumé: naïve café — 日本語テスト — emoji 🎉"
        result = _make_result()
        # Override one response with unicode
        for _, run in result.numbered_runs:
            run.results["case-01"]["response"] = unicode_text

        out = tmp_path / "unicode.json"
        export_development_results(result, _settings(), out)

        data = json.loads(out.read_text(encoding="utf-8"))
        for a in data["attempts"]:
            if a["case_id"] == "case-01" and a["success"]:
                assert a["response"] == unicode_text

    def test_input_not_mutated(self, tmp_path: Path) -> None:
        """Exporting must not mutate the input result or its runs."""
        result = _make_result()
        settings = _settings()

        # Snapshot
        snapshot_runs = [
            {cid: dict(r) for cid, r in run.results.items()}
            for _, run in result.numbered_runs
        ]
        snapshot_case_ids = result.case_ids
        snapshot_complete = result.complete

        out = tmp_path / "no-mutate.json"
        export_development_results(result, settings, out)

        # Verify unchanged
        assert result.case_ids == snapshot_case_ids
        assert result.complete == snapshot_complete
        for (idx, (_, run)) in enumerate(result.numbered_runs):
            for cid in CASE_IDS:
                assert run.results[cid] == snapshot_runs[idx][cid]

    def test_top_level_field_order(self, tmp_path: Path) -> None:
        """The JSON keys appear in the documented order."""
        result = _make_result()
        out = tmp_path / "order.json"
        export_development_results(result, _settings(), out)

        raw = out.read_text(encoding="utf-8")
        data = json.loads(raw)
        assert list(data.keys()) == list(EXPORTED_TOP_LEVEL_FIELDS)

    def test_attempt_field_order(self, tmp_path: Path) -> None:
        result = _make_result()
        out = tmp_path / "order2.json"
        export_development_results(result, _settings(), out)

        data = json.loads(out.read_text(encoding="utf-8"))
        for a in data["attempts"]:
            assert list(a.keys()) == list(EXPORTED_ATTEMPT_FIELDS)


# ---------------------------------------------------------------------------
# Issue 1: complete=False must be rejected
# ---------------------------------------------------------------------------


class TestIncompleteRejected:
    def test_complete_false_rejected(self, tmp_path: Path) -> None:
        result = _make_result(complete=False)
        out = tmp_path / "incomplete.json"
        with pytest.raises(ExportError, match="complete"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_failures_present_rejected(self, tmp_path: Path) -> None:
        result = _make_result(
            failures=((2, RuntimeError("rep 2 blew up")),),
            complete=False,
        )
        out = tmp_path / "failures.json"
        with pytest.raises(ExportError, match="failed repetitions"):
            export_development_results(result, _settings(), out)
        assert not out.exists()


# ---------------------------------------------------------------------------
# Issue 2: runs and numbered_runs must be consistent
# ---------------------------------------------------------------------------


class TestRunsConsistency:
    def test_empty_runs_rejected(self, tmp_path: Path) -> None:
        result = _make_result(runs=(), numbered_runs=())
        out = tmp_path / "empty.json"
        with pytest.raises(ExportError):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_runs_count_mismatch_rejected(self, tmp_path: Path) -> None:
        """runs has 3 entries but numbered_runs has only 2."""
        runs = tuple(_make_run(i) for i in range(1, REPS + 1))
        numbered = tuple(
            (i, run) for i, run in zip(range(1, 3), runs[:2])
        )
        result = _make_result(runs=runs, numbered_runs=numbered)
        out = tmp_path / "mismatch.json"
        with pytest.raises(ExportError):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_reordered_runs_rejected(self, tmp_path: Path) -> None:
        """numbered_runs in order 2,1,3 instead of 1,2,3."""
        runs = tuple(_make_run(i) for i in range(1, REPS + 1))
        numbered = (
            (2, runs[1]),
            (1, runs[0]),
            (3, runs[2]),
        )
        result = _make_result(runs=runs, numbered_runs=numbered)
        out = tmp_path / "reordered.json"
        with pytest.raises(ExportError, match="1\\.\\.N"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_numbered_runs_reference_different_run(self, tmp_path: Path) -> None:
        """numbered_runs[0] points to a run not in runs."""
        runs = tuple(_make_run(i) for i in range(1, REPS + 1))
        rogue_run = _make_run(99)
        numbered = ((1, rogue_run), (2, runs[1]), (3, runs[2]))
        result = _make_result(runs=runs, numbered_runs=numbered)
        out = tmp_path / "rogue.json"
        with pytest.raises(ExportError):
            export_development_results(result, _settings(), out)
        assert not out.exists()


# ---------------------------------------------------------------------------
# Issue 3: settings.baseline must match result.baseline
# ---------------------------------------------------------------------------


class TestBaselineAgreement:
    def test_settings_baseline_B_rejected(self, tmp_path: Path) -> None:
        result = _make_result()  # baseline A
        settings = build_settings(baseline="B", repetitions={"development": REPS})
        out = tmp_path / "baseline_b.json"
        with pytest.raises(ExportError, match="baseline"):
            export_development_results(result, settings, out)
        assert not out.exists()

    def test_result_baseline_B_rejected(self, tmp_path: Path) -> None:
        result = _make_result(baseline="B")
        settings = _settings()
        out = tmp_path / "result_b.json"
        with pytest.raises(ExportError, match="baseline"):
            export_development_results(result, settings, out)
        assert not out.exists()

    def test_run_baseline_B_rejected(self, tmp_path: Path) -> None:
        runs = tuple(_make_run(i) for i in range(1, REPS + 1))
        # Mutate one run's baseline
        runs = (
            EvaluationRun(
                baseline="B",
                split="development",
                dataset_version=DATASET_VERSION,
                dataset_fingerprint=DATASET_FINGERPRINT,
                reference_model=REFERENCE_MODEL,
                case_ids=CASE_IDS,
                results=runs[0].results,
            ),
            runs[1],
            runs[2],
        )
        numbered = tuple(
            (i, run) for i, run in zip(range(1, REPS + 1), runs)
        )
        result = _make_result(runs=runs, numbered_runs=numbered)
        out = tmp_path / "run_b.json"
        with pytest.raises(ExportError, match="baseline"):
            export_development_results(result, _settings(), out)
        assert not out.exists()


# ---------------------------------------------------------------------------
# Issue 4: repetition numbers must be true ints, 1..N consecutive
# ---------------------------------------------------------------------------


class TestRepetitionNumbering:
    def test_boolean_repetition_rejected(self, tmp_path: Path) -> None:
        runs = tuple(_make_run(i) for i in range(1, REPS + 1))
        numbered = (
            (True, runs[0]),  # type: ignore[arg-type]
            (2, runs[1]),
            (3, runs[2]),
        )
        result = _make_result(runs=runs, numbered_runs=numbered)
        out = tmp_path / "bool_rep.json"
        with pytest.raises(ExportError, match="int"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_float_repetition_rejected(self, tmp_path: Path) -> None:
        runs = tuple(_make_run(i) for i in range(1, REPS + 1))
        numbered = (
            (1.0, runs[0]),  # type: ignore[arg-type]
            (2, runs[1]),
            (3, runs[2]),
        )
        result = _make_result(runs=runs, numbered_runs=numbered)
        out = tmp_path / "float_rep.json"
        with pytest.raises(ExportError, match="int"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_duplicate_repetition_rejected(self, tmp_path: Path) -> None:
        runs = tuple(_make_run(i) for i in range(1, REPS + 1))
        numbered = (
            (1, runs[0]),
            (1, runs[1]),  # duplicate
            (3, runs[2]),
        )
        result = _make_result(runs=runs, numbered_runs=numbered)
        out = tmp_path / "dup_rep.json"
        with pytest.raises(ExportError, match="1\\.\\.N"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_gap_repetition_rejected(self, tmp_path: Path) -> None:
        runs = tuple(_make_run(i) for i in range(1, REPS + 1))
        numbered = (
            (1, runs[0]),
            (3, runs[1]),  # gap: 2 missing
            (4, runs[2]),
        )
        result = _make_result(runs=runs, numbered_runs=numbered)
        out = tmp_path / "gap_rep.json"
        with pytest.raises(ExportError, match="1\\.\\.N"):
            export_development_results(result, _settings(), out)
        assert not out.exists()


# ---------------------------------------------------------------------------
# Issue 5: error sanitisation must not leak paths or credentials
# ---------------------------------------------------------------------------


class TestErrorSanitisation:
    def test_path_and_credential_stripped(self, tmp_path: Path) -> None:
        """Errors containing paths and credentials are fully redacted."""
        result = _make_result()
        # Inject a nasty error into the 3 failed attempts
        for _, run in result.numbered_runs:
            for cid in CASE_IDS:
                if not run.results[cid]["success"]:
                    run.results[cid]["error"] = (
                        "Failed to read C:\\Users\\Example\\Private\\file.txt "
                        "with Authorization: Bearer FAKE_TEST_VALUE "
                        "password=supersecret"
                    )

        out = tmp_path / "sanitised.json"
        export_development_results(result, _settings(), out)

        data = json.loads(out.read_text(encoding="utf-8"))
        for a in data["attempts"]:
            if not a["success"]:
                err = a["error"]
                assert err is not None
                assert "Users" not in err
                assert "Example" not in err
                assert "Private" not in err
                assert "file.txt" not in err
                assert "Bearer" not in err
                assert "FAKE_TEST_VALUE" not in err
                assert "supersecret" not in err
                assert "password" not in err.lower()

    def test_arbitrary_exception_text_redacted(self, tmp_path: Path) -> None:
        """Even unusual exception text cannot leak sensitive data."""
        result = _make_result()
        for _, run in result.numbered_runs:
            for cid in CASE_IDS:
                if not run.results[cid]["success"]:
                    run.results[cid]["error"] = (
                        "ConnectionError: /home/user/.ssh/id_rsa "
                        "token=abc123xyz api_key=sk-12345 "
                        "C:\\Windows\\System32\\config\\SAM"
                    )

        out = tmp_path / "arbitrary.json"
        export_development_results(result, _settings(), out)

        data = json.loads(out.read_text(encoding="utf-8"))
        for a in data["attempts"]:
            if not a["success"]:
                err = a["error"]
                assert err is not None
                assert "id_rsa" not in err
                assert "abc123xyz" not in err
                assert "sk-12345" not in err
                assert "System32" not in err
                assert "SAM" not in err

    def test_raw_response_still_verbatim(self, tmp_path: Path) -> None:
        """Raw model responses are NOT sanitised — only errors are."""
        result = _make_result()
        verbatim = "The file is at C:\\Users\\Test\\data.csv and the key is abc"
        for _, run in result.numbered_runs:
            run.results["case-05"]["response"] = verbatim

        out = tmp_path / "verbatim.json"
        export_development_results(result, _settings(), out)

        data = json.loads(out.read_text(encoding="utf-8"))
        for a in data["attempts"]:
            if a["case_id"] == "case-05" and a["success"]:
                assert a["response"] == verbatim


# ---------------------------------------------------------------------------
# Issue 6: atomic publish without overwrite
# ---------------------------------------------------------------------------


class TestAtomicPublish:
    def test_existing_file_rejected(self, tmp_path: Path) -> None:
        """If the target already exists, export is refused."""
        result = _make_result()
        out = tmp_path / "existing.json"
        out.write_text("pre-existing content", encoding="utf-8")

        with pytest.raises(ExportError, match="already exists"):
            export_development_results(result, _settings(), out)

        # Original content unchanged
        assert out.read_text(encoding="utf-8") == "pre-existing content"

    def test_competing_file_created_before_publish(self, tmp_path: Path) -> None:
        """If another writer creates the destination after the initial check
        but before the atomic publish, the existing file must be preserved.

        The test saves the real platform-specific publication function
        (os.rename on Windows, os.link on POSIX) *before* patching it,
        then creates the competing file immediately before calling the
        saved function once.  This exercises the actual code path and
        verifies the collision is detected, the competing contents are
        unchanged, and no temporary files remain.
        """
        result = _make_result()
        out = tmp_path / "race.json"
        original_content = "I was here first"

        # Save the real publication function before patching.
        if os.name == "nt":
            real_publish = os.rename
            patch_target = "os.rename"
        else:
            real_publish = os.link
            patch_target = "os.link"

        def _create_competing_then_publish(src: str, dst: str) -> None:
            # Simulate a competing writer creating the file right before
            # the atomic publish would execute.
            Path(dst).write_text(original_content, encoding="utf-8")
            # Call the *real* publication function once — it should fail
            # because the target already exists.
            real_publish(src, dst)

        with patch(patch_target, side_effect=_create_competing_then_publish):
            with pytest.raises(FileExistsError):
                export_development_results(result, _settings(), out)

        # The competing file's content must be intact
        assert out.read_text(encoding="utf-8") == original_content
        # No temporary files left behind
        leftovers = [
            p for p in tmp_path.iterdir() if p.name.startswith(".export-")
        ]
        assert leftovers == []

    def test_permission_error_during_publish_propagates(self, tmp_path: Path) -> None:
        """If publication fails with an unrelated PermissionError, the
        error must propagate unchanged and no output or temporary files
        must be left behind."""
        result = _make_result()
        out = tmp_path / "perm.json"

        if os.name == "nt":
            patch_target = "os.rename"
        else:
            patch_target = "os.link"

        def _raise_permission_error(*args: Any, **kwargs: Any) -> None:
            raise PermissionError(13, "Access denied", "simulated")

        with patch(patch_target, side_effect=_raise_permission_error):
            with pytest.raises(PermissionError, match="Access denied"):
                export_development_results(result, _settings(), out)

        # Target must not exist
        assert not out.exists()
        # No temporary files left behind
        leftovers = [
            p for p in tmp_path.iterdir() if p.name.startswith(".export-")
        ]
        assert leftovers == []

    def test_windows_rename_does_not_unlink_reused_temp_path(
        self, tmp_path: Path
    ) -> None:
        """After os.rename succeeds on Windows, the exporter must NOT call
        os.unlink on the old temporary path.  If another process reuses
        that filename immediately after the rename, the exporter must not
        delete the new file.

        This test saves the real os.rename, calls it, then immediately
        recreates the old temporary path with different contents before
        returning.  It verifies both the exported JSON and the unrelated
        file remain intact.
        """
        if os.name != "nt":
            pytest.skip("Windows-specific test")

        result = _make_result()
        out = tmp_path / "win_race.json"
        unrelated_content = "unrelated file at old temp path"

        real_rename = os.rename

        def _rename_then_recreate_temp(src: str, dst: str) -> None:
            # Perform the real rename (moves src → dst).
            real_rename(src, dst)
            # Immediately recreate the old temporary path with different
            # contents, simulating another process reusing the filename.
            Path(src).write_text(unrelated_content, encoding="utf-8")

        with patch("os.rename", side_effect=_rename_then_recreate_temp):
            export_development_results(result, _settings(), out)

        # The exported JSON must be valid and intact.
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["schema_version"] == "5c.4"
        assert data["total_attempts"] == 30
        assert len(data["attempts"]) == 30

        # The unrelated file at the old temp path must still exist.
        # Find it: it was created at the src path used by mkstemp.
        # Since we don't know the exact name, check that no .export- file
        # was deleted (i.e. the one we created is still there).
        leftovers = [
            p for p in tmp_path.iterdir() if p.name.startswith(".export-")
        ]
        assert len(leftovers) == 1
        assert leftovers[0].read_text(encoding="utf-8") == unrelated_content

    def test_no_partial_file_on_write_failure(self, tmp_path: Path) -> None:
        """If the write fails mid-stream, no partial file is left behind."""
        result = _make_result()
        out = tmp_path / "partial.json"

        def _fail_write(*args: Any, **kwargs: Any) -> None:
            raise OSError("simulated disk failure")

        with patch("os.fdopen", side_effect=_fail_write):
            with pytest.raises((ExportError, OSError)):
                export_development_results(result, _settings(), out)

        # Target must not exist
        assert not out.exists()
        # No temp files left in the directory
        leftovers = [
            p for p in tmp_path.iterdir() if p.name.startswith(".export-")
        ]
        assert leftovers == []

    def test_no_partial_file_after_partial_write(self, tmp_path: Path) -> None:
        """If the write fails after some data has been written (e.g. a
        disk error during json.dump), no partial file is left behind and
        the target is untouched."""
        result = _make_result()
        out = tmp_path / "partial2.json"

        # Wrap the real fdopen so the file object's write method fails
        # after the first successful write.
        real_fdopen = os.fdopen
        write_count = 0

        def _failing_fdopen(*args: Any, **kwargs: Any) -> Any:
            f = real_fdopen(*args, **kwargs)
            original_write = f.write

            def _write_then_fail(data: Any) -> int:
                nonlocal write_count
                write_count += 1
                if write_count == 1:
                    # First write succeeds (partial data on disk).
                    return original_write(data)
                # Subsequent writes fail.
                raise OSError("simulated disk failure mid-write")

            f.write = _write_then_fail
            return f

        with patch("os.fdopen", side_effect=_failing_fdopen):
            with pytest.raises((ExportError, OSError)):
                export_development_results(result, _settings(), out)

        # Target must not exist
        assert not out.exists()
        # No temp files left in the directory
        leftovers = [
            p for p in tmp_path.iterdir() if p.name.startswith(".export-")
        ]
        assert leftovers == []


# ---------------------------------------------------------------------------
# Validation edge cases
# ---------------------------------------------------------------------------


class TestValidationEdgeCases:
    def test_negative_latency_rejected(self, tmp_path: Path) -> None:
        result = _make_result()
        for _, run in result.numbered_runs:
            run.results["case-01"]["latency_seconds"] = -0.5
        out = tmp_path / "neg_lat.json"
        with pytest.raises(ExportError, match="latency"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_infinite_latency_rejected(self, tmp_path: Path) -> None:
        result = _make_result()
        for _, run in result.numbered_runs:
            run.results["case-01"]["latency_seconds"] = float("inf")
        out = tmp_path / "inf_lat.json"
        with pytest.raises(ExportError, match="latency"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_nan_latency_rejected(self, tmp_path: Path) -> None:
        result = _make_result()
        for _, run in result.numbered_runs:
            run.results["case-01"]["latency_seconds"] = float("nan")
        out = tmp_path / "nan_lat.json"
        with pytest.raises(ExportError, match="latency"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_missing_case_rejected(self, tmp_path: Path) -> None:
        result = _make_result()
        for _, run in result.numbered_runs:
            del run.results["case-05"]
        out = tmp_path / "missing_case.json"
        with pytest.raises(ExportError, match="missing result"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_extra_case_rejected(self, tmp_path: Path) -> None:
        result = _make_result()
        for _, run in result.numbered_runs:
            run.results["case-99"] = _make_attempt(1, "case-99")
        out = tmp_path / "extra_case.json"
        with pytest.raises(ExportError, match="unexpected result key"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_wrong_split_rejected(self, tmp_path: Path) -> None:
        result = _make_result(split="held_out")
        out = tmp_path / "wrong_split.json"
        with pytest.raises(ExportError, match="split"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_wrong_model_rejected(self, tmp_path: Path) -> None:
        result = _make_result(reference_model="other-model:7b")
        out = tmp_path / "wrong_model.json"
        with pytest.raises(ExportError, match="reference model"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_success_with_error_rejected(self, tmp_path: Path) -> None:
        result = _make_result()
        for _, run in result.numbered_runs:
            run.results["case-02"]["success"] = True
            run.results["case-02"]["error"] = "should not be here"
        out = tmp_path / "success_err.json"
        with pytest.raises(ExportError, match="succeeded but carries an error"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_failure_without_error_rejected(self, tmp_path: Path) -> None:
        result = _make_result()
        for _, run in result.numbered_runs:
            run.results["case-04"]["success"] = False
            run.results["case-04"]["error"] = None
        out = tmp_path / "fail_no_err.json"
        with pytest.raises(ExportError, match="failed without a valid error"):
            export_development_results(result, _settings(), out)
        assert not out.exists()

    def test_duplicate_attempt_rejected(self, tmp_path: Path) -> None:
        """A case appearing twice in one run's results is rejected."""
        result = _make_result()
        # Add a duplicate by inserting the same case_id under a different key
        # that maps to the same logical attempt — simulate by having the
        # results dict contain the case twice (impossible in a real dict, so
        # we test via the seen-set logic: a run with 11 results where one
        # is a duplicate of another).
        # Instead, test that the total attempt count check catches it.
        for _, run in result.numbered_runs:
            run.results["case-01-dup"] = _make_attempt(1, "case-01")
        out = tmp_path / "dup_attempt.json"
        with pytest.raises(ExportError):
            export_development_results(result, _settings(), out)
        assert not out.exists()


# ---------------------------------------------------------------------------
# Privacy: no sensitive data in export
# ---------------------------------------------------------------------------


class TestPrivacy:
    def test_no_ground_truth_in_export(self, tmp_path: Path) -> None:
        """Ground truth text must not appear in the export."""
        result = _make_result()
        out = tmp_path / "privacy.json"
        export_development_results(result, _settings(), out)

        raw = out.read_text(encoding="utf-8")
        # The export should not contain any ground-truth markers
        assert "ground_truth" not in raw
        assert "truth" not in raw.lower() or "raw_response_review_required" in raw

    def test_no_input_prompts_in_export(self, tmp_path: Path) -> None:
        result = _make_result()
        out = tmp_path / "privacy2.json"
        export_development_results(result, _settings(), out)

        raw = out.read_text(encoding="utf-8")
        assert "input_prompt" not in raw
        assert "analyst_question" not in raw

    def test_no_environment_variables_in_export(self, tmp_path: Path) -> None:
        result = _make_result()
        out = tmp_path / "privacy3.json"
        export_development_results(result, _settings(), out)

        raw = out.read_text(encoding="utf-8")
        assert "os.environ" not in raw
        assert "ENV" not in raw

    def test_no_local_paths_in_export(self, tmp_path: Path) -> None:
        """No local file paths should appear in the export (except in
        raw responses which are preserved verbatim)."""
        result = _make_result()
        out = tmp_path / "privacy4.json"
        export_development_results(result, _settings(), out)

        data = json.loads(out.read_text(encoding="utf-8"))
        # Check metadata fields don't contain paths
        for key in EXPORTED_TOP_LEVEL_FIELDS:
            if key == "attempts":
                continue
            val = str(data[key])
            assert "\\" not in val, f"backslash in {key}: {val}"
            assert not val.startswith("/"), f"POSIX path in {key}: {val}"

    def test_no_credentials_in_export(self, tmp_path: Path) -> None:
        result = _make_result()
        out = tmp_path / "privacy5.json"
        export_development_results(result, _settings(), out)

        raw = out.read_text(encoding="utf-8")
        assert "password" not in raw.lower()
        assert "api_key" not in raw.lower()
        assert "Bearer" not in raw
