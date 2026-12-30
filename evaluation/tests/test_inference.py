"""Phase 5c.2 — Automated tests for evaluation.inference.

These tests use mocked inference and temporary synthetic fixtures.  They do
**not** require a running Ollama server, downloaded models, internet access,
or access to real user data.

Test coverage
-------------
* Successful inference
* Empty responses (recorded as failure)
* Exceptions (recorded as failure)
* Timeouts (recorded as failure)
* Latency recording (monotonic timer)
* Evidence preservation (identifiers in result)
* Ground truth exclusion (no ground truth in payload or result)
* Backend verification (Ollama backend + reference model enforced)
* Cross-case isolation (no shared state between calls)
* No Fortis imports at module level
* Windows multiprocessing compatibility (picklable)
"""

from __future__ import annotations

import asyncio
import importlib
import pickle
import sys
import time
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def payload() -> Dict[str, Any]:
    """A synthetic evaluation payload matching the shape produced by
    ``evaluation.runner._public_payload``."""
    return {
        "question": "What is the risk level of this finding?",
        "evidence": [
            {"id": "EV-001", "text": "Unusual outbound traffic detected."},
            {"id": "EV-002", "text": "Privilege escalation attempt logged."},
        ],
    }


@pytest.fixture
def empty_evidence_payload() -> Dict[str, Any]:
    """A payload with no evidence items."""
    return {
        "question": "What is the risk level of this finding?",
        "evidence": [],
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_engine(response: str = "The risk level is high.") -> MagicMock:
    """Create a mock ``engine`` module with a working ``chat`` coroutine."""
    mock_engine = MagicMock()

    async def _mock_chat(messages, **kwargs):
        return response

    mock_engine.chat = _mock_chat
    mock_engine.get_backend = MagicMock(return_value="ollama")
    mock_engine.set_backend = MagicMock()
    return mock_engine


def _make_mock_settings(model: str = "qwen3:4b-instruct-2507-q4_K_M") -> MagicMock:
    """Create a mock ``core.config.Settings`` with the given model."""
    mock_settings = MagicMock()
    mock_settings.ollama_model = model
    return mock_settings


def _make_mock_rag() -> MagicMock:
    """Create a mock ``core.rag`` module with SYSTEM_PERSONA."""
    mock_rag = MagicMock()
    mock_rag.SYSTEM_PERSONA = "You are Fortis, a senior cybersecurity consultant AI."
    return mock_rag


def _install_mocks(
    response: str = "The risk level is high.",
    backend: str = "ollama",
    model: str = "qwen3:4b-instruct-2507-q4_K_M",
    instance_model: Optional[str] = None,
) -> None:
    """Install mock modules for engine, core.config, and core.rag into
    ``sys.modules`` so that ``evaluation.inference`` imports them without
    touching the real Fortis application.

    Parameters
    ----------
    instance_model:
        If provided, the ``settings`` instance (the module-level object used
        by the Ollama backend) will have this model, while the ``Settings``
        class retains ``model``.  This allows testing the class-vs-instance
        divergence that the old ``_verify_backend`` failed to catch.
    """
    mock_engine = _make_mock_engine(response)
    mock_engine.get_backend = MagicMock(return_value=backend)

    mock_settings_class = _make_mock_settings(model)
    mock_settings_instance = _make_mock_settings(
        instance_model if instance_model is not None else model
    )

    mock_core_config = MagicMock()
    mock_core_config.Settings = mock_settings_class
    mock_core_config.settings = mock_settings_instance

    mock_rag = _make_mock_rag()

    # Save originals so we can restore them after the test.
    _install_mocks._saved = {
        "engine": sys.modules.get("engine"),
        "core.config": sys.modules.get("core.config"),
        "core.rag": sys.modules.get("core.rag"),
        "core": sys.modules.get("core"),
    }

    sys.modules["engine"] = mock_engine
    sys.modules["core.config"] = mock_core_config
    sys.modules["core.rag"] = mock_rag

    # Ensure the "core" package is also mocked so that "from core.config
    # import settings" works.
    if "core" not in sys.modules or sys.modules["core"] is None:
        mock_core = MagicMock()
        mock_core.config = mock_core_config
        mock_core.rag = mock_rag
        sys.modules["core"] = mock_core


def _restore_mocks() -> None:
    """Restore the original modules saved by ``_install_mocks``."""
    saved = getattr(_install_mocks, "_saved", {})
    for name, original in saved.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original
    _install_mocks._saved = {}


# ---------------------------------------------------------------------------
# Tests: successful inference
# ---------------------------------------------------------------------------


class TestSuccessfulInference:
    """Tests for the happy path: inference completes and returns a
    non-empty response."""

    def test_returns_success(self, payload):
        _install_mocks(response="The risk level is high.")
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert result["success"] is True
            assert result["error"] is None
            assert result["response"] == "The risk level is high."
        finally:
            _restore_mocks()

    def test_returns_evidence_ids(self, payload):
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert result["evidence_ids"] == ["EV-001", "EV-002"]
        finally:
            _restore_mocks()

    def test_returns_latency(self, payload):
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert isinstance(result["latency_seconds"], float)
            assert result["latency_seconds"] >= 0.0
        finally:
            _restore_mocks()

    def test_empty_evidence_still_succeeds(self, empty_evidence_payload):
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(empty_evidence_payload)
            assert result["success"] is True
            assert result["evidence_ids"] == []
        finally:
            _restore_mocks()


# ---------------------------------------------------------------------------
# Tests: empty responses
# ---------------------------------------------------------------------------


class TestEmptyResponses:
    """Tests that empty responses are recorded as failures, never as
    successes."""

    def test_empty_string_is_failure(self, payload):
        _install_mocks(response="")
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert result["success"] is False
            assert result["response"] is None
            assert result["error"] is not None
            assert "empty" in result["error"].lower()
        finally:
            _restore_mocks()

    def test_whitespace_only_is_failure(self, payload):
        _install_mocks(response="   \n\t  ")
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert result["success"] is False
            assert result["response"] is None
            assert result["error"] is not None
        finally:
            _restore_mocks()


# ---------------------------------------------------------------------------
# Tests: exceptions
# ---------------------------------------------------------------------------


class TestExceptions:
    """Tests that inference errors are recorded as failures with meaningful
    error information."""

    def test_runtime_error_is_failure(self, payload):
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            # Override the mock chat to raise an exception.
            async def _raise_chat(messages, **kwargs):
                raise RuntimeError("Ollama server unreachable")

            with patch.dict(sys.modules, {"engine": _make_mock_engine()}):
                sys.modules["engine"].chat = _raise_chat
                result = inference_fn(payload)

            assert result["success"] is False
            assert result["response"] is None
            assert result["error"] is not None
            assert "Ollama server unreachable" in result["error"]
        finally:
            _restore_mocks()

    def test_generic_exception_is_failure(self, payload):
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            async def _raise_chat(messages, **kwargs):
                raise ValueError("Unexpected error")

            with patch.dict(sys.modules, {"engine": _make_mock_engine()}):
                sys.modules["engine"].chat = _raise_chat
                result = inference_fn(payload)

            assert result["success"] is False
            assert result["response"] is None
            assert result["error"] is not None
            assert "Unexpected error" in result["error"]
        finally:
            _restore_mocks()


# ---------------------------------------------------------------------------
# Tests: timeouts
# ---------------------------------------------------------------------------


class TestTimeouts:
    """Tests that timeouts are recorded as failures."""

    def test_timeout_is_failure(self, payload):
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            async def _slow_chat(messages, **kwargs):
                await asyncio.sleep(10)
                return "Too late"

            with patch.dict(sys.modules, {"engine": _make_mock_engine()}):
                sys.modules["engine"].chat = _slow_chat
                # Use a very short timeout to trigger the timeout.
                with patch(
                    "evaluation.inference._DEFAULT_TIMEOUT_SECONDS", 0.1
                ):
                    result = inference_fn(payload)

            assert result["success"] is False
            assert result["response"] is None
            assert result["error"] is not None
            assert "timed out" in result["error"].lower()
        finally:
            _restore_mocks()


# ---------------------------------------------------------------------------
# Tests: latency recording
# ---------------------------------------------------------------------------


class TestLatencyRecording:
    """Tests that latency is recorded using a monotonic timer."""

    def test_latency_is_positive(self, payload):
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            start = time.monotonic()
            result = inference_fn(payload)
            elapsed = time.monotonic() - start

            assert result["latency_seconds"] > 0.0
            # Latency should be less than the total elapsed time (it's a
            # subset of the work done).
            assert result["latency_seconds"] <= elapsed + 0.1
        finally:
            _restore_mocks()

    def test_latency_recorded_on_failure(self, payload):
        _install_mocks(response="")
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert result["success"] is False
            assert result["latency_seconds"] >= 0.0
        finally:
            _restore_mocks()


# ---------------------------------------------------------------------------
# Tests: evidence preservation
# ---------------------------------------------------------------------------


class TestEvidencePreservation:
    """Tests that evidence identifiers are preserved in the result for
    citation evaluation."""

    def test_evidence_ids_preserved(self, payload):
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert result["evidence_ids"] == ["EV-001", "EV-002"]
        finally:
            _restore_mocks()

    def test_evidence_ids_preserved_on_failure(self, payload):
        _install_mocks(response="")
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert result["success"] is False
            assert result["evidence_ids"] == ["EV-001", "EV-002"]
        finally:
            _restore_mocks()

    def test_evidence_in_user_message_not_system(self, payload):
        """Verify that evidence is placed in the user message, not the
        system message."""
        _install_mocks()
        try:
            from evaluation.inference import _build_messages

            messages = _build_messages(
                payload["question"], payload["evidence"]
            )

            # System message should contain only the persona, not evidence.
            system_msg = messages[0]
            assert system_msg["role"] == "system"
            assert "EV-001" not in system_msg["content"]
            assert "EV-002" not in system_msg["content"]

            # User message should contain the evidence.
            user_msg = messages[1]
            assert user_msg["role"] == "user"
            assert "EV-001" in user_msg["content"]
            assert "EV-002" in user_msg["content"]
        finally:
            _restore_mocks()


# ---------------------------------------------------------------------------
# Tests: ground truth exclusion
# ---------------------------------------------------------------------------


class TestGroundTruthExclusion:
    """Tests that ground truth data is never included in the payload or
    result."""

    def test_payload_has_no_ground_truth(self, payload):
        """The payload (as produced by _public_payload) should not contain
        any ground truth fields."""
        assert "ground_truth" not in payload
        assert "expected_action" not in payload
        assert "justification" not in payload
        assert "findings" not in payload

    def test_result_has_no_ground_truth(self, payload):
        """The result should not contain any ground truth fields."""
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert "ground_truth" not in result
            assert "expected_action" not in result
            assert "justification" not in result
            assert "findings" not in result
        finally:
            _restore_mocks()


# ---------------------------------------------------------------------------
# Tests: backend verification
# ---------------------------------------------------------------------------


class TestBackendVerification:
    """Tests that the Ollama backend and reference model are verified
    before inference, with no silent fallback."""

    def test_wrong_backend_is_failure(self, payload):
        _install_mocks(backend="llama")
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert result["success"] is False
            assert result["response"] is None
            assert result["error"] is not None
            assert "ollama" in result["error"].lower()
        finally:
            _restore_mocks()

    def test_stub_backend_is_failure(self, payload):
        _install_mocks(backend="stub")
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert result["success"] is False
            assert result["error"] is not None
        finally:
            _restore_mocks()

    def test_wrong_model_is_failure(self, payload):
        _install_mocks(model="llama3:8b")
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert result["success"] is False
            assert result["response"] is None
            assert result["error"] is not None
            assert "qwen3:4b-instruct-2507-q4_K_M" in result["error"]
        finally:
            _restore_mocks()

    def test_correct_backend_and_model_succeeds(self, payload):
        _install_mocks(backend="ollama", model="qwen3:4b-instruct-2507-q4_K_M")
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert result["success"] is True
        finally:
            _restore_mocks()

    def test_instance_model_mismatch_is_failure(self, payload):
        """Regression test: the Settings class has the correct reference
        model, but the active settings instance (used by the Ollama backend)
        has a different model.  The old implementation checked the class
        attribute and would have passed verification, calling engine.chat().
        The fixed implementation checks the instance and must reject.

        This test fails with the old implementation because the old code
        reads ``Settings.ollama_model`` (class) which is correct, so it
        proceeds to call ``engine.chat()`` and returns success=True.
        """
        _install_mocks(
            backend="ollama",
            model="qwen3:4b-instruct-2507-q4_K_M",
            instance_model="synthetic-wrong-model",
        )
        try:
            from evaluation.inference import inference_fn

            # Replace the mock chat with a MagicMock-wrapped coroutine so we
            # can assert it was never called.
            original_chat = sys.modules["engine"].chat

            chat_called = []

            async def _tracking_chat(messages, **kwargs):
                chat_called.append(True)
                return "Should never be reached"

            sys.modules["engine"].chat = _tracking_chat

            result = inference_fn(payload)

            # Must be a failure — the instance model does not match.
            assert result["success"] is False
            assert result["response"] is None
            # The error must identify the model mismatch.
            assert result["error"] is not None
            assert "synthetic-wrong-model" in result["error"]
            assert "qwen3:4b-instruct-2507-q4_K_M" in result["error"]
            # engine.chat must never have been called.
            assert len(chat_called) == 0
        finally:
            _restore_mocks()


# ---------------------------------------------------------------------------
# Tests: cross-case isolation
# ---------------------------------------------------------------------------


class TestCrossCaseIsolation:
    """Tests that each case is evaluated independently with no shared state
    between calls."""

    def test_no_shared_state_between_calls(self, payload):
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            result1 = inference_fn(payload)
            result2 = inference_fn(payload)

            # Both results should be independent.
            assert result1["success"] is True
            assert result2["success"] is True
            # Results should not be the same object.
            assert result1 is not result2
            assert result1["evidence_ids"] == result2["evidence_ids"]
        finally:
            _restore_mocks()

    def test_different_evidence_per_call(self):
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            payload_a = {
                "question": "Question A",
                "evidence": [{"id": "EV-A1", "text": "Evidence A"}],
            }
            payload_b = {
                "question": "Question B",
                "evidence": [{"id": "EV-B1", "text": "Evidence B"}],
            }

            result_a = inference_fn(payload_a)
            result_b = inference_fn(payload_b)

            assert result_a["evidence_ids"] == ["EV-A1"]
            assert result_b["evidence_ids"] == ["EV-B1"]
        finally:
            _restore_mocks()

    def test_no_conversation_history(self, payload):
        """Verify that the messages passed to engine.chat contain only the
        system persona and the current question/evidence — no history."""
        _install_mocks()
        try:
            from evaluation.inference import _build_messages

            messages = _build_messages(
                payload["question"], payload["evidence"]
            )

            # Exactly two messages: system + user.
            assert len(messages) == 2
            assert messages[0]["role"] == "system"
            assert messages[1]["role"] == "user"
            # No "assistant" or "history" messages.
            roles = [m["role"] for m in messages]
            assert "assistant" not in roles
        finally:
            _restore_mocks()


# ---------------------------------------------------------------------------
# Tests: no Fortis imports at module level
# ---------------------------------------------------------------------------


class TestNoModuleLevelImports:
    """Tests that evaluation.inference does not import Fortis modules at
    module level."""

    def test_no_engine_import_at_module_level(self):
        """Importing evaluation.inference should not import engine."""
        # Remove engine from sys.modules if it's there.
        saved_engine = sys.modules.pop("engine", None)
        try:
            # Force a fresh import of evaluation.inference.
            if "evaluation.inference" in sys.modules:
                del sys.modules["evaluation.inference"]
            import evaluation.inference  # noqa: F401

            # engine should NOT be in sys.modules after importing
            # evaluation.inference.
            assert "engine" not in sys.modules
        finally:
            if saved_engine is not None:
                sys.modules["engine"] = saved_engine

    def test_no_core_import_at_module_level(self):
        """Importing evaluation.inference should not import core."""
        saved_core = sys.modules.pop("core", None)
        saved_core_config = sys.modules.pop("core.config", None)
        saved_core_rag = sys.modules.pop("core.rag", None)
        try:
            if "evaluation.inference" in sys.modules:
                del sys.modules["evaluation.inference"]
            import evaluation.inference  # noqa: F401

            assert "core" not in sys.modules
            assert "core.config" not in sys.modules
            assert "core.rag" not in sys.modules
        finally:
            if saved_core is not None:
                sys.modules["core"] = saved_core
            if saved_core_config is not None:
                sys.modules["core.config"] = saved_core_config
            if saved_core_rag is not None:
                sys.modules["core.rag"] = saved_core_rag


# ---------------------------------------------------------------------------
# Tests: Windows multiprocessing compatibility
# ---------------------------------------------------------------------------


class TestMultiprocessingCompatibility:
    """Tests that the inference function is picklable (required for the
    ``spawn`` multiprocessing context on Windows)."""

    def test_inference_fn_is_picklable(self):
        from evaluation.inference import inference_fn

        # The function should be picklable.
        pickled = pickle.dumps(inference_fn)
        unpickled = pickle.loads(pickled)
        assert unpickled is inference_fn

    def test_inference_fn_is_module_level(self):
        """The function should be defined at module level (not a closure
        or lambda)."""
        from evaluation.inference import inference_fn

        # Module-level functions have __module__ set to the module name.
        assert inference_fn.__module__ == "evaluation.inference"
        # The function should be accessible as an attribute of the module.
        import evaluation.inference as mod

        assert getattr(mod, "inference_fn") is inference_fn


# ---------------------------------------------------------------------------
# Tests: result shape
# ---------------------------------------------------------------------------


class TestResultShape:
    """Tests that the result dict has the expected shape and keys."""

    def test_result_has_expected_keys(self, payload):
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            expected_keys = {
                "response",
                "latency_seconds",
                "success",
                "error",
                "evidence_ids",
            }
            assert set(result.keys()) == expected_keys
        finally:
            _restore_mocks()

    def test_result_types_on_success(self, payload):
        _install_mocks()
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert isinstance(result["response"], str)
            assert isinstance(result["latency_seconds"], float)
            assert isinstance(result["success"], bool)
            assert result["error"] is None
            assert isinstance(result["evidence_ids"], list)
        finally:
            _restore_mocks()

    def test_result_types_on_failure(self, payload):
        _install_mocks(response="")
        try:
            from evaluation.inference import inference_fn

            result = inference_fn(payload)
            assert result["response"] is None
            assert isinstance(result["latency_seconds"], float)
            assert isinstance(result["success"], bool)
            assert isinstance(result["error"], str)
            assert isinstance(result["evidence_ids"], list)
        finally:
            _restore_mocks()
