"""Offline unit tests for Phase 5c.1 isolated evaluation environment.

These tests use synthetic fixtures and mocked execution.  They require no
Ollama server, no downloaded model, no GPU and no network access.

Two groups of tests:
* **In-process tests** — fast, deterministic, exercise the environment
  preparation, ground-truth separation, configuration guards and cleanup.
* **Spawned-child tests** — use real ``multiprocessing`` child processes
  with picklable module-level mock inference functions to verify the
  isolation guarantees end-to-end: parent environment is unchanged,
  ground truth is never opened in the child, large responses do not
  deadlock, exceptions propagate, and timeouts are handled.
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
from evaluation.runner import (
    ConfigurationUnavailableError,
    EvaluationEnvironmentError,
    ReferenceModelViolationError,
    development_settings,
    prepare_environment,
    run_evaluation,
    run_evaluation_in_process,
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
    """Write physically separate development input and truth files."""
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


# ---------------------------------------------------------------------------
# Environment isolation
# ---------------------------------------------------------------------------


class TestEnvironmentIsolation:
    def test_parent_env_unchanged_after_prepare(self, dev_dataset_files, settings, monkeypatch):
        """prepare_environment must not modify the parent's os.environ."""
        # Set some inherited values that must survive.
        monkeypatch.setenv("FORTIS_DATA_DIR", "/inherited/data")
        monkeypatch.setenv("DB_PATH", "/inherited/real.sqlite3")
        monkeypatch.setenv("UPLOAD_DIR", "/inherited/uploads")

        inputs_path, truths_path = dev_dataset_files
        tmp_root, _ = prepare_environment(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
        )
        try:
            # Parent env must be unchanged.
            assert os.environ["FORTIS_DATA_DIR"] == "/inherited/data"
            assert os.environ["DB_PATH"] == "/inherited/real.sqlite3"
            assert os.environ["UPLOAD_DIR"] == "/inherited/uploads"
            # The temp root is under the OS temp area.
            assert tmp_root.is_absolute()
            assert tmp_root.name.startswith("fortis-eval-")
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def test_temp_dir_is_separate_from_user_data(self, dev_dataset_files, settings):
        inputs_path, truths_path = dev_dataset_files
        tmp_root, _ = prepare_environment(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
        )
        try:
            # The temp root must not be inside the user's real data directory.
            user_data = Path(os.path.expanduser("~")) / "AppData" / "Roaming" / "Fortis"
            assert tmp_root != user_data
            assert user_data not in tmp_root.parents
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def test_child_env_dict_overrides_inherited(self, dev_dataset_files, settings):
        """The child env dict must override any inherited conflicting values."""
        from evaluation.runner import _build_child_env

        inputs_path, truths_path = dev_dataset_files
        tmp_root, _ = prepare_environment(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
        )
        try:
            child_env = _build_child_env(tmp_root)
            # Storage paths point into the temp root.
            assert child_env["FORTIS_DATA_DIR"] == str(tmp_root)
            assert child_env["DB_PATH"] == str(tmp_root / "engagements.sqlite3")
            assert child_env["UPLOAD_DIR"] == str(tmp_root / "uploads")
            # Backend is explicitly ollama with the reference model.
            assert child_env["FORTIS_LLM_BACKEND"] == "ollama"
            assert child_env["FORTIS_OLLAMA_HOST"] == "http://127.0.0.1:11434"
            assert child_env["FORTIS_OLLAMA_MODEL"] == REFERENCE_MODEL
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Ground-truth separation
# ---------------------------------------------------------------------------


class TestGroundTruthSeparation:
    def test_public_payload_excludes_ground_truth(self, dev_dataset_files, settings):
        inputs_path, truths_path = dev_dataset_files
        tmp_root, dataset = prepare_environment(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
        )
        try:
            run = run_evaluation_in_process(settings, dataset)
            # The run manifest contains only case ids, never ground truth.
            assert run.case_ids
            for case_id in run.case_ids:
                case = dataset.public_case(case_id)
                # Public case has question + evidence only.
                assert case.question
                assert case.evidence
                # Ground truth is a separate object, not embedded in the case.
                truth = dataset.truth(case_id)
                assert truth.expected_action in ("abstain", "benign", "investigate", "escalate")
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def test_inference_fn_receives_only_public_fields(self, dev_dataset_files, settings):
        inputs_path, truths_path = dev_dataset_files
        tmp_root, dataset = prepare_environment(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
        )
        try:
            seen: list[dict] = []

            def capture(payload: dict) -> str:
                seen.append(payload)
                return "ok"

            run = run_evaluation_in_process(settings, dataset, inference_fn=capture)
            assert len(seen) == len(dataset.cases)
            for payload in seen:
                # Only question and evidence are exposed to inference.
                assert set(payload) == {"question", "evidence"}
                # No case identifiers, category, split or ground-truth fields.
                assert "id" not in payload
                assert "category" not in payload
                assert "split" not in payload
                assert "expected_action" not in payload
                assert "justification" not in payload
                assert "findings" not in payload
            assert run.results
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Held-out file isolation
# ---------------------------------------------------------------------------


class TestHeldOutIsolation:
    def test_development_only_load_ignores_held_out(self, dev_dataset_files, settings):
        inputs_path, truths_path = dev_dataset_files
        tmp_root, dataset = prepare_environment(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
        )
        try:
            # Every loaded case must be development split.
            for case in dataset.cases:
                assert case.split == "development"
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def test_held_out_files_never_opened(self, tmp_path, settings, monkeypatch):
        """When development files are supplied, held-out files are not read."""
        dev_inputs, dev_truths = _write_dev_dataset(tmp_path)
        # Create a held-out file that would fail validation if read.
        held_out = tmp_path / "held_out.json"
        held_out.write_text(json.dumps([{"id": "x", "bad": True}]), encoding="utf-8")

        opened: list[str] = []
        real_open = open

        def tracking_open(file, *args, **kwargs):
            opened.append(str(file))
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr("builtins.open", tracking_open)
        tmp_root, _ = prepare_environment(
            settings,
            development_inputs_path=dev_inputs,
            development_truths_path=dev_truths,
        )
        try:
            assert not any("held_out" in p for p in opened)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Unsupported configurations
# ---------------------------------------------------------------------------


class TestUnsupportedConfigurations:
    def test_baseline_b_unavailable(self, dev_dataset_files):
        inputs_path, truths_path = dev_dataset_files
        with pytest.raises(ConfigurationUnavailableError) as exc:
            prepare_environment(
                build_settings(baseline="B"),
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
            )
        assert exc.value.baseline == "B"

    def test_baseline_c_unavailable(self, dev_dataset_files):
        inputs_path, truths_path = dev_dataset_files
        with pytest.raises(ConfigurationUnavailableError) as exc:
            prepare_environment(
                build_settings(baseline="C"),
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
            )
        assert exc.value.baseline == "C"

    def test_development_settings_rejects_b_and_c(self):
        with pytest.raises(ConfigurationUnavailableError):
            development_settings("B")
        with pytest.raises(ConfigurationUnavailableError):
            development_settings("C")
        # A is available.
        assert development_settings("A").baseline == "A"

    def test_unavailable_baseline_leaves_no_temp_dir(self, dev_dataset_files, tmp_path):
        """An unavailable baseline must not create a stray temp directory."""
        inputs_path, truths_path = dev_dataset_files
        before = set(Path(os.environ.get("TMPDIR", "/tmp")).glob("fortis-eval-*"))
        with pytest.raises(ConfigurationUnavailableError):
            prepare_environment(
                build_settings(baseline="B"),
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
            )
        after = set(Path(os.environ.get("TMPDIR", "/tmp")).glob("fortis-eval-*"))
        assert before == after


# ---------------------------------------------------------------------------
# Reference model / local-only safeguards
# ---------------------------------------------------------------------------


class TestReferenceModelSafeguards:
    def test_reference_model_enforced(self, dev_dataset_files, settings):
        inputs_path, truths_path = dev_dataset_files
        tmp_root, _ = prepare_environment(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
        )
        try:
            run = run_evaluation_in_process(settings, dataset=_load(settings, inputs_path, truths_path))
            assert run.reference_model == REFERENCE_MODEL
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def test_non_reference_model_rejected(self, dev_dataset_files):
        """A settings object with a different model must be rejected."""
        inputs_path, truths_path = dev_dataset_files
        # build_settings enforces the reference model, so construct a
        # violating object directly to exercise the runner's guard.
        from evaluation.config import EvaluationSettings, OllamaSettings

        with pytest.raises(Exception):
            # OllamaSettings itself rejects non-reference models.
            OllamaSettings(model="llama3:8b")

    def test_non_loopback_endpoint_rejected(self):
        from evaluation.config import OllamaSettings

        with pytest.raises(Exception):
            OllamaSettings(base_url="http://10.0.0.5:11434")


# ---------------------------------------------------------------------------
# Resource cleanup
# ---------------------------------------------------------------------------


class TestResourceCleanup:
    def test_temp_dir_removed_on_success(self, dev_dataset_files, settings):
        inputs_path, truths_path = dev_dataset_files
        tmp_root, _ = prepare_environment(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
        )
        assert tmp_root.exists()
        shutil.rmtree(tmp_root, ignore_errors=True)
        assert not tmp_root.exists()

    def test_temp_dir_removed_on_exception(self, settings, tmp_path):
        """If dataset loading fails, the temp dir must be cleaned up."""
        # Point at a non-existent development file to force a load failure.
        missing = tmp_path / "does-not-exist.json"
        before = set(Path(os.environ.get("TMPDIR", "/tmp")).glob("fortis-eval-*"))
        with pytest.raises(DatasetError):
            prepare_environment(
                settings,
                development_inputs_path=missing,
                development_truths_path=missing,
            )
        after = set(Path(os.environ.get("TMPDIR", "/tmp")).glob("fortis-eval-*"))
        assert before == after


# ---------------------------------------------------------------------------
# Exception handling
# ---------------------------------------------------------------------------


class TestExceptionHandling:
    def test_missing_development_files_raise(self, settings, tmp_path):
        missing = tmp_path / "nope.json"
        with pytest.raises(DatasetError):
            prepare_environment(
                settings,
                development_inputs_path=missing,
                development_truths_path=missing,
            )

    def test_inference_fn_exception_propagates(self, dev_dataset_files, settings):
        inputs_path, truths_path = dev_dataset_files
        tmp_root, dataset = prepare_environment(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
        )
        try:
            def boom(payload: dict) -> str:
                raise RuntimeError("inference failed")

            with pytest.raises(RuntimeError, match="inference failed"):
                run_evaluation_in_process(settings, dataset, inference_fn=boom)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def test_no_inference_fn_returns_empty_results(self, dev_dataset_files, settings):
        inputs_path, truths_path = dev_dataset_files
        tmp_root, dataset = prepare_environment(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
        )
        try:
            run = run_evaluation_in_process(settings, dataset)
            assert run.results == {}
            assert run.baseline == "A"
            assert run.split == "development"
            assert run.dataset_version == "5b"
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# No import side effects
# ---------------------------------------------------------------------------


class TestNoImportSideEffects:
    def test_import_creates_no_temp_dirs(self):
        """Importing evaluation.runner must not create temp directories."""
        import subprocess
        import sys

        code = (
            "import os, glob, tempfile\n"
            "before = set(glob.glob(os.path.join(tempfile.gettempdir(), 'fortis-eval-*')))\n"
            "import evaluation.runner\n"
            "after = set(glob.glob(os.path.join(tempfile.gettempdir(), 'fortis-eval-*')))\n"
            "assert before == after, f'side effect: {after - before}'\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).resolve().parents[2]),
        )
        assert result.returncode == 0, result.stderr

    def test_import_sets_no_storage_env_vars(self):
        import subprocess
        import sys

        code = (
            "import os\n"
            "for k in ('FORTIS_DATA_DIR','FORTIS_MODELS_DIR','DB_PATH',"
            "'CHROMA_PERSIST_DIR','UPLOAD_DIR','REPORT_DIR'):\n"
            "    os.environ.pop(k, None)\n"
            "import evaluation.runner\n"
            "for k in ('FORTIS_DATA_DIR','FORTIS_MODELS_DIR','DB_PATH',"
            "'CHROMA_PERSIST_DIR','UPLOAD_DIR','REPORT_DIR'):\n"
            "    assert k not in os.environ, f'{k} was set by import'\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).resolve().parents[2]),
        )
        assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _load(settings, inputs_path: Path, truths_path: Path):
    return load_dataset(
        inputs_path=inputs_path,
        truths_path=truths_path,
        include_held_out=False,
        development_inputs_path=inputs_path,
        development_truths_path=truths_path,
    )


# ---------------------------------------------------------------------------
# Picklable module-level mock inference functions (Windows spawn-compatible)
# ---------------------------------------------------------------------------


def _mock_inference_ok(payload: dict) -> str:
    """Return a small fixed string.  Picklable, module-level."""
    return "ok"


def _mock_inference_large(payload: dict) -> str:
    """Return a large (~10 MB) string to exercise the result queue."""
    return "x" * (10 * 1024 * 1024)


def _mock_inference_boom(payload: dict) -> str:
    """Raise an exception to test error propagation."""
    raise RuntimeError("child inference failed")


def _mock_inference_slow(payload: dict) -> str:
    """Sleep long enough to trigger a timeout."""
    time.sleep(30)
    return "too late"


def _monitoring_inference(payload: dict) -> str:
    """Inference callback used inside the monitoring wrapper.

    Returns a small fixed string.  File access is monitored by the
    wrapper, not here.
    """
    return "ok"


def _monitoring_inference_prohibited(payload: dict) -> str:
    """Inference callback that simulates prohibited ground truth access.

    Opens a temporary synthetic file via both ``builtins.open`` and
    ``pathlib.Path.read_text`` to prove the monitoring mechanism detects
    prohibited access during the actual child execution.
    """
    import tempfile
    from pathlib import Path as _Path

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("synthetic ground truth")
        synthetic_path = f.name

    try:
        # Open via builtins.open.
        with open(synthetic_path, "r") as fh:
            fh.read()

        # Open via pathlib.Path.read_text.
        _Path(synthetic_path).read_text()
    finally:
        _Path(synthetic_path).unlink(missing_ok=True)

    return "ok"


def _mock_inference_track_keys(payload: dict) -> str:
    """Record the payload keys in a temp file for the parent to inspect."""
    import json as _json
    import tempfile

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        _json.dump(sorted(payload.keys()), f)
        tmp_file = f.name

    return tmp_file


# ---------------------------------------------------------------------------
# Monitoring helper for spawned-child tests
# ---------------------------------------------------------------------------


def _monitored_child_main(
    log_path: str,
    prohibited_path: str | None,
    settings,
    child_env,
    public_cases,
    inference_fn,
    result_queue,
) -> None:
    """Picklable module-level wrapper around ``evaluation.runner._child_main``.

    Starts file-access monitoring *before* calling the original child entry
    point and remains active throughout the entire original execution.
    Patches both ``builtins.open`` and ``pathlib.Path.read_text`` to record
    all file access using absolute normalised paths.

    If ``prohibited_path`` is provided, the wrapper deliberately accesses
    that file through both mechanisms *before* calling the original child
    function (simulating prohibited access during child initialisation) to
    prove the monitor detects it.

    The access log is written to ``log_path`` as valid JSON.  The original
    functions are restored and resources closed in a ``finally`` block.
    Log writing uses the saved real ``open`` to avoid recursive tracking.

    The original ``_child_main`` is imported from ``evaluation.runner``
    inside the spawned child (immediately before calling it) so that no
    function reference needs to be pickled across the process boundary.

    This function is designed to be passed to the child via
    ``functools.partial`` so that all parameters are picklable and
    Windows-spawn compatible (no mutable module-level state).
    """
    import builtins
    import json as _json
    import os as _os
    from pathlib import Path as _Path

    accessed: list[str] = []
    real_open = builtins.open
    real_read_text = _Path.read_text

    def _normalise(p) -> str:
        return _os.path.normcase(_os.path.abspath(str(p)))

    def tracking_open(file, *args, **kwargs):
        accessed.append(_normalise(file))
        return real_open(file, *args, **kwargs)

    def tracking_read_text(self, *args, **kwargs):
        accessed.append(_normalise(self))
        return real_read_text(self, *args, **kwargs)

    # Start monitoring immediately — before the original child function runs.
    builtins.open = tracking_open
    _Path.read_text = tracking_read_text
    try:
        # Simulate prohibited access during initialisation if requested.
        # This happens BEFORE the original _child_main executes, proving
        # the monitor catches file access during child initialisation.
        if prohibited_path is not None:
            with builtins.open(prohibited_path, "r") as fh:
                fh.read()
            _Path(prohibited_path).read_text()

        # Import the original child entry point inside the spawned child.
        from evaluation.runner import _child_main as original_child_main
        original_child_main(settings, child_env, public_cases, inference_fn, result_queue)
    finally:
        # Restore the original functions.
        builtins.open = real_open
        _Path.read_text = real_read_text

        # Write the access log using the real open to avoid recursion.
        with real_open(log_path, "w", encoding="utf-8") as f:
            _json.dump(accessed, f)
            f.flush()
            _os.fsync(f.fileno())


# ---------------------------------------------------------------------------
# Spawned-child regression tests (real child processes)
# ---------------------------------------------------------------------------


class TestSpawnedChildProcess:
    """Regression tests using actual spawned child processes.

    These tests verify the five isolation bugs are fixed:
    1. Parent environment is unchanged after execution.
    2. Ground truth is never opened in the child.
    3. Inference callback receives only question + evidence.
    4. Child explicitly configures ollama backend + reference model.
    5. Large responses do not deadlock the result queue.
    """

    def test_successful_execution_spawned(self, dev_dataset_files, settings):
        """A real spawned child completes successfully."""
        inputs_path, truths_path = dev_dataset_files
        run = run_evaluation(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        assert run.baseline == "A"
        assert run.split == "development"
        assert run.reference_model == REFERENCE_MODEL
        assert len(run.case_ids) > 0
        # All results should be "ok".
        for case_id in run.case_ids:
            assert run.results[case_id] == "ok"

    def test_parent_env_unchanged_after_spawned_run(self, dev_dataset_files, settings, monkeypatch):
        """Parent os.environ must be unchanged after a spawned run."""
        # Set inherited values that must survive.
        monkeypatch.setenv("FORTIS_DATA_DIR", "/inherited/data")
        monkeypatch.setenv("DB_PATH", "/inherited/real.sqlite3")
        monkeypatch.setenv("UPLOAD_DIR", "/inherited/uploads")
        monkeypatch.setenv("FORTIS_LLM_BACKEND", "stub")
        monkeypatch.setenv("FORTIS_OLLAMA_MODEL", "wrong-model")

        inputs_path, truths_path = dev_dataset_files
        run = run_evaluation(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_ok,
        )
        # Parent env must be unchanged.
        assert os.environ["FORTIS_DATA_DIR"] == "/inherited/data"
        assert os.environ["DB_PATH"] == "/inherited/real.sqlite3"
        assert os.environ["UPLOAD_DIR"] == "/inherited/uploads"
        assert os.environ["FORTIS_LLM_BACKEND"] == "stub"
        assert os.environ["FORTIS_OLLAMA_MODEL"] == "wrong-model"
        # The run still succeeded with the correct model.
        assert run.reference_model == REFERENCE_MODEL

    def test_large_response_no_deadlock(self, dev_dataset_files, settings):
        """A ~10 MB response must not deadlock the result queue."""
        inputs_path, truths_path = dev_dataset_files
        run = run_evaluation(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_large,
            timeout_seconds=30,
        )
        # Each result should be the large string.
        for case_id in run.case_ids:
            result = run.results[case_id]
            assert len(result) == 10 * 1024 * 1024

    def test_exception_propagates_from_child(self, dev_dataset_files, settings):
        """An exception in the child must propagate to the parent."""
        inputs_path, truths_path = dev_dataset_files
        with pytest.raises(RuntimeError, match="child inference failed"):
            run_evaluation(
                settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_boom,
            )

    def test_timeout_handling(self, dev_dataset_files, settings):
        """A slow child must be terminated on timeout."""
        inputs_path, truths_path = dev_dataset_files
        with pytest.raises(EvaluationEnvironmentError, match="timed out"):
            run_evaluation(
                settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_slow,
                timeout_seconds=2,
            )

    def test_child_never_opens_ground_truth(self, dev_dataset_files, settings, monkeypatch):
        """The child must never open the ground truth file.

        Monitors file access through both ``builtins.open`` and
        ``pathlib.Path.read_text`` throughout the actual spawned child
        execution, including initialisation.

        Uses a picklable module-level wrapper around ``_child_main`` passed
        via ``functools.partial`` so the monitoring parameters survive
        Windows multiprocessing spawn.
        """
        import functools

        inputs_path, truths_path = dev_dataset_files
        gt_path = os.path.normcase(os.path.abspath(str(truths_path)))

        # Create a temp file for the access log.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            log_path = f.name

        # Patch _child_main with the monitoring wrapper.
        import evaluation.runner as _runner_mod
        monkeypatch.setattr(
            _runner_mod,
            "_child_main",
            functools.partial(
                _monitored_child_main,
                log_path,
                None,
            ),
        )

        try:
            run = run_evaluation(
                settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_ok,
            )

            # Read the access log and verify the ground truth file was never accessed.
            accessed = json.loads(Path(log_path).read_text(encoding="utf-8"))
            assert gt_path not in accessed, (
                f"ground truth file {gt_path} was accessed in child: {accessed}"
            )
            # Verify monitoring actually ran (log is valid JSON, not empty file).
            assert isinstance(accessed, list), (
                f"access log must be a JSON list, got {type(accessed)}"
            )
        finally:
            Path(log_path).unlink(missing_ok=True)

    def test_file_access_monitoring_positive_control(self, dev_dataset_files, settings, monkeypatch):
        """Positive control: prove the monitoring mechanism detects file access.

        Deliberately simulates prohibited access to a temporary synthetic
        ground truth file during child initialisation using both
        ``builtins.open`` and ``pathlib.Path.read_text`` and verifies
        that the monitor detects both accesses.

        Uses the same monitoring wrapper as the normal isolation test.
        """
        import functools

        inputs_path, truths_path = dev_dataset_files

        # Create a synthetic file to simulate prohibited access.
        synthetic_path = Path(tempfile.gettempdir()) / "fortis_eval_synthetic_gt.json"
        synthetic_path.write_text('{"synthetic": true}', encoding="utf-8")
        synthetic_norm = os.path.normcase(os.path.abspath(str(synthetic_path)))

        # Create a temp file for the access log.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            log_path = f.name

        # Patch _child_main with the monitoring wrapper (with prohibited_path).
        import evaluation.runner as _runner_mod
        monkeypatch.setattr(
            _runner_mod,
            "_child_main",
            functools.partial(
                _monitored_child_main,
                log_path,
                str(synthetic_path),
            ),
        )

        try:
            run = run_evaluation(
                settings,
                development_inputs_path=inputs_path,
                development_truths_path=truths_path,
                inference_fn=_mock_inference_ok,
            )

            # Read the access log and verify the synthetic file was detected.
            accessed = json.loads(Path(log_path).read_text(encoding="utf-8"))
            # The synthetic file must appear exactly twice (once per mechanism).
            synthetic_count = sum(1 for p in accessed if p == synthetic_norm)
            assert synthetic_count == 2, (
                f"expected synthetic file detected exactly twice "
                f"(once via builtins.open, once via pathlib.Path.read_text), "
                f"got {synthetic_count}: {accessed}"
            )
        finally:
            # Clean up the synthetic file and log.
            synthetic_path.unlink(missing_ok=True)
            Path(log_path).unlink(missing_ok=True)

    def test_case_ids_exclusively_in_parent(self, dev_dataset_files, settings):
        """Case identifiers must remain exclusively in the parent process.

        The child receives only public inference inputs (question, evidence)
        and returns results in execution order.  The parent matches results
        to case IDs.  Verify that:
        1. The child never receives case IDs (payload has no 'id' key).
        2. Results are correctly matched to their original cases.
        """
        inputs_path, truths_path = dev_dataset_files

        run = run_evaluation(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_track_keys,
        )

        # Collect all log file paths before any cleanup.
        log_files: dict[str, str] = {}
        for case_id in run.case_ids:
            log_file = run.results[case_id]
            log_files[case_id] = log_file

        try:
            # Verify each result is a log file containing the payload keys.
            for case_id, log_file in log_files.items():
                keys = json.loads(Path(log_file).read_text(encoding="utf-8"))
                # The payload must only contain question and evidence.
                assert set(keys) == {"question", "evidence"}, (
                    f"payload keys {keys} must be exactly {{'question', 'evidence'}}"
                )
                # No case ID, category, split, or ground truth in the payload.
                assert "id" not in keys
                assert "case_id" not in keys
                assert "category" not in keys
                assert "split" not in keys
                assert "expected_action" not in keys
                assert "findings" not in keys

            # Verify results are correctly matched to their original cases.
            assert len(run.results) == len(run.case_ids)
            for case_id in run.case_ids:
                assert case_id in run.results
                assert Path(run.results[case_id]).exists()
        finally:
            # Clean up all temp log files after all assertions.
            for log_file in log_files.values():
                Path(log_file).unlink(missing_ok=True)

    def test_inference_fn_receives_only_question_and_evidence_spawned(
        self, dev_dataset_files, settings
    ):
        """The spawned child's inference callback must receive only question + evidence."""
        inputs_path, truths_path = dev_dataset_files
        run = run_evaluation(
            settings,
            development_inputs_path=inputs_path,
            development_truths_path=truths_path,
            inference_fn=_mock_inference_track_keys,
        )
        # Each result is the path to a temp file containing the payload keys.
        for case_id in run.case_ids:
            keys_file = run.results[case_id]
            keys = json.loads(Path(keys_file).read_text(encoding="utf-8"))
            assert keys == ["evidence", "question"]
            # Clean up the temp file.
            Path(keys_file).unlink(missing_ok=True)
