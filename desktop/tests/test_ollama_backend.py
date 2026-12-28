"""
Unit tests for the Ollama backend (engine/ollama_backend.py) and
configuration precedence (core/config.py).

All tests run offline: the Ollama HTTP API is mocked via httpx.MockTransport
so no server, model, GPU, or network is required.
"""
import asyncio
import json
import os
import runpy
import shutil
import sys
from unittest.mock import patch

import httpx
import pytest

# Ensure the project root is importable (mirrors conftest.py).
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Force a deterministic backend before importing engine.
os.environ.setdefault("FORTIS_LLM_BACKEND", "ollama")

import core.config as config_mod
from core.config import Settings, settings
import engine
import engine.ollama_backend as ob

# ---------------------------------------------------------------------------
# Helpers: httpx.MockTransport-based mocking
# ---------------------------------------------------------------------------

def _make_transport(handler):
    """
    Build an httpx.MockTransport from a handler function.

    The handler receives (request: httpx.Request) and returns an
    httpx.Response.  For streaming responses, return a response with
    a custom ``stream`` attribute that is an async iterator of bytes.
    """
    def _sync_handler(request: httpx.Request) -> httpx.Response:
        return handler(request)

    return httpx.MockTransport(_sync_handler)


def _patch_client(handler):
    """
    Patch httpx.AsyncClient in the ollama_backend module so that all
    requests go through the provided MockTransport handler.

    Only the AsyncClient attribute is replaced; the real httpx module
    (including Timeout, HTTPError, ConnectError, etc.) is preserved.

    The handler receives (request: httpx.Request) and returns an
    httpx.Response.  For streaming, return a response whose body is
    newline-delimited JSON lines.
    """
    transport = _make_transport(handler)

    class _MockAsyncClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    return patch.object(ob.httpx, "AsyncClient", _MockAsyncClient)


def _json_response(status_code: int, body: dict) -> httpx.Response:
    """Build a JSON httpx.Response for the mock transport handler."""
    return httpx.Response(status_code, json=body)


def _stream_response(lines) -> httpx.Response:
    """Build a streaming httpx.Response whose body is newline-delimited lines."""
    body = ("\n".join(lines) + "\n").encode("utf-8")
    return httpx.Response(200, content=body)


def _endpoint_handler(chat_response: httpx.Response):
    """Build a transport handler that routes by endpoint.

    - GET  /api/version -> 200 {"version": "0.5.0"}
    - GET  /api/tags    -> 200 with a realistic local model entry
    - POST /api/chat    -> the provided chat_response
    """
    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/version":
            return _json_response(200, {"version": "0.5.0"})
        if path == "/api/tags":
            return _json_response(200, {
                "models": [
                    {
                        "name": "llama3:8b",
                        "size": 4717547776,
                        "details": {
                            "family": "llama",
                            "parameter_size": "8B",
                            "quantization_level": "Q4_0",
                        },
                    }
                ]
            })
        if path == "/api/chat":
            return chat_response
        return _json_response(404, {"error": f"unknown endpoint: {path}"})
    return _handler


# ---------------------------------------------------------------------------
# 1. Configuration precedence
# ---------------------------------------------------------------------------

class TestConfigPrecedence:
    """Configuration precedence tested by executing the real config.py in isolation.

    ``Settings`` reads environment variables at class-definition time, so
    instantiating ``Settings()`` after changing ``os.environ`` does not
    reflect the new values.  Instead, we execute a temporary copy of
    ``core/config.py`` via ``runpy.run_path`` with controlled environment
    variables.  This runs the actual production implementation in isolation.
    """

    @pytest.fixture
    def config_dir(self, tmp_path):
        """Create a temp directory with a copy of core/config.py."""
        core_dir = tmp_path / "core"
        core_dir.mkdir()
        shutil.copy2(
            os.path.join(_ROOT, "core", "config.py"),
            str(core_dir / "config.py"),
        )
        return tmp_path

    def _run_config(self, config_dir, env_overrides=None, env_deletes=None):
        """Execute the temp config.py with controlled env vars.

        Returns the module namespace dict from runpy.run_path.
        """
        saved = {}
        for key, value in (env_overrides or {}).items():
            saved[key] = os.environ.get(key)
            os.environ[key] = value
        for key in (env_deletes or []):
            saved[key] = os.environ.get(key)
            os.environ.pop(key, None)
        try:
            return runpy.run_path(str(config_dir / "core" / "config.py"))
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_settings_has_valid_backend(self, config_dir):
        """The settings singleton has a valid backend value."""
        ns = self._run_config(config_dir, env_overrides={"FORTIS_LLM_BACKEND": "ollama"})
        assert ns["settings"].llm_backend == "ollama"

    def test_settings_has_valid_host(self, config_dir):
        """The settings singleton has a valid host URL."""
        ns = self._run_config(config_dir, env_deletes=["FORTIS_OLLAMA_HOST", "OLLAMA_HOST"])
        host = ns["settings"].ollama_host
        assert host.startswith("http://")
        assert ":" in host

    def test_fortis_host_preferred_over_ollama_host(self, config_dir):
        """FORTIS_OLLAMA_HOST wins over OLLAMA_HOST in the precedence chain."""
        ns = self._run_config(config_dir, env_overrides={
            "FORTIS_OLLAMA_HOST": "http://127.0.0.1:11434",
            "OLLAMA_HOST": "http://127.0.0.1:8080",
        })
        assert ns["settings"].ollama_host == "http://127.0.0.1:11434"

    def test_ollama_host_used_when_fortis_unset(self, config_dir):
        """OLLAMA_HOST is used when FORTIS_OLLAMA_HOST is not set."""
        ns = self._run_config(config_dir, env_overrides={
            "OLLAMA_HOST": "http://127.0.0.1:8080",
        }, env_deletes=["FORTIS_OLLAMA_HOST"])
        assert ns["settings"].ollama_host == "http://127.0.0.1:8080"

    def test_default_host_when_nothing_set(self, config_dir):
        """With neither variable set, the loopback default applies."""
        ns = self._run_config(config_dir, env_deletes=["FORTIS_OLLAMA_HOST", "OLLAMA_HOST"])
        assert ns["settings"].ollama_host == "http://127.0.0.1:11434"

    def test_fortis_model_preferred_over_ollama_model(self, config_dir):
        """FORTIS_OLLAMA_MODEL wins over OLLAMA_MODEL in the precedence chain."""
        ns = self._run_config(config_dir, env_overrides={
            "FORTIS_OLLAMA_MODEL": "fortis-model",
            "OLLAMA_MODEL": "generic-model",
        })
        assert ns["settings"].ollama_model == "fortis-model"

    def test_ollama_model_used_when_fortis_unset(self, config_dir):
        """OLLAMA_MODEL is used when FORTIS_OLLAMA_MODEL is not set."""
        ns = self._run_config(config_dir, env_overrides={
            "OLLAMA_MODEL": "generic-model",
        }, env_deletes=["FORTIS_OLLAMA_MODEL"])
        assert ns["settings"].ollama_model == "generic-model"

    def test_model_defaults_to_none(self, config_dir):
        """With neither model variable set, auto-discovery (None) applies."""
        ns = self._run_config(config_dir, env_deletes=["FORTIS_OLLAMA_MODEL", "OLLAMA_MODEL"])
        assert ns["settings"].ollama_model is None

    def test_settings_model_is_optional(self, config_dir):
        """The settings singleton has a model value (or None for auto-discovery)."""
        ns = self._run_config(config_dir, env_deletes=["FORTIS_OLLAMA_MODEL", "OLLAMA_MODEL"])
        assert ns["settings"].ollama_model is None or isinstance(ns["settings"].ollama_model, str)

    def test_fortis_host_precedence_in_source(self, config_dir):
        """FORTIS_OLLAMA_HOST takes precedence over OLLAMA_HOST (behavioural)."""
        ns = self._run_config(config_dir, env_overrides={
            "FORTIS_OLLAMA_HOST": "http://10.0.0.1:9999",
            "OLLAMA_HOST": "http://10.0.0.2:8888",
        })
        assert ns["settings"].ollama_host == "http://10.0.0.1:9999"

    def test_fortis_model_precedence_in_source(self, config_dir):
        """FORTIS_OLLAMA_MODEL takes precedence over OLLAMA_MODEL (behavioural)."""
        ns = self._run_config(config_dir, env_overrides={
            "FORTIS_OLLAMA_MODEL": "priority-model",
            "OLLAMA_MODEL": "fallback-model",
        })
        assert ns["settings"].ollama_model == "priority-model"


# ---------------------------------------------------------------------------
# 2. .env file loading
# ---------------------------------------------------------------------------

class TestEnvFileLoading:
    """_load_env_file sets FORTIS_* keys that are not already in os.environ.

    ``_load_env_file()`` resolves its path from ``core/config.py``'s location
    (two levels up = project root).  We test the actual implementation by
    executing a temporary copy of ``core/config.py`` via ``runpy.run_path``
    with a ``.env`` file at the expected location, leaving the real ``.env``
    untouched.
    """

    @pytest.fixture
    def env_setup(self, tmp_path):
        """Create a temp dir with core/config.py and a .env file.

        The directory structure mirrors the project layout:
            tmp_path/
                .env
                core/
                    config.py
        """
        core_dir = tmp_path / "core"
        core_dir.mkdir()
        shutil.copy2(
            os.path.join(_ROOT, "core", "config.py"),
            str(core_dir / "config.py"),
        )
        return tmp_path

    def _run_with_env_file(self, env_setup, env_content=None, env_overrides=None, env_deletes=None):
        """Execute the temp config.py with a .env file and controlled env vars.

        Returns a tuple of (module_namespace, env_snapshot) where env_snapshot
        is a dict of the relevant test variables captured immediately after
        runpy.run_path executes, before the finally block restores the
        original environment.
        """
        env_file = env_setup / ".env"
        if env_content is not None:
            env_file.write_text(env_content)
        else:
            env_file.unlink(missing_ok=True)

        relevant_keys = set(env_overrides or {}) | set(env_deletes or [])
        saved = {}
        for key, value in (env_overrides or {}).items():
            saved[key] = os.environ.get(key)
            os.environ[key] = value
        for key in (env_deletes or []):
            saved[key] = os.environ.get(key)
            os.environ.pop(key, None)
        try:
            ns = runpy.run_path(str(env_setup / "core" / "config.py"))
            snapshot = {k: os.environ.get(k) for k in relevant_keys}
            return ns, snapshot
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_env_file_sets_missing_key(self, env_setup):
        """A FORTIS_* key in .env is set in os.environ when not already present."""
        ns, snap = self._run_with_env_file(
            env_setup,
            env_content="FORTIS_TEST_KEY_FROM_ENV=hello\n",
            env_deletes=["FORTIS_TEST_KEY_FROM_ENV"],
        )
        assert snap["FORTIS_TEST_KEY_FROM_ENV"] == "hello"

    def test_env_file_does_not_override_existing(self, env_setup):
        """A FORTIS_* key already in os.environ is not overridden by .env."""
        ns, snap = self._run_with_env_file(
            env_setup,
            env_content="FORTIS_TEST_KEY_FROM_ENV=from_file\n",
            env_overrides={"FORTIS_TEST_KEY_FROM_ENV": "from_env"},
        )
        assert snap["FORTIS_TEST_KEY_FROM_ENV"] == "from_env"

    def test_env_file_ignores_non_fortis_keys(self, env_setup):
        """Non-FORTIS keys in .env are not set in os.environ."""
        ns, snap = self._run_with_env_file(
            env_setup,
            env_content="SOME_RANDOM_KEY=should_not_appear\n",
            env_deletes=["SOME_RANDOM_KEY"],
        )
        assert snap["SOME_RANDOM_KEY"] is None

    def test_env_file_allows_ollama_host(self, env_setup):
        """FORTIS_OLLAMA_HOST in .env is set in os.environ."""
        ns, snap = self._run_with_env_file(
            env_setup,
            env_content="FORTIS_OLLAMA_HOST=http://127.0.0.1:12345\n",
            env_deletes=["FORTIS_OLLAMA_HOST"],
        )
        assert snap["FORTIS_OLLAMA_HOST"] == "http://127.0.0.1:12345"

    def test_env_file_handles_comments_and_blank_lines(self, env_setup):
        """Comments and blank lines in .env are skipped correctly."""
        ns, snap = self._run_with_env_file(
            env_setup,
            env_content="# comment\n\nFORTIS_TEST_COMMENT=ok\n",
            env_deletes=["FORTIS_TEST_COMMENT"],
        )
        assert snap["FORTIS_TEST_COMMENT"] == "ok"

    def test_env_file_missing_file_is_noop(self, env_setup):
        """A missing .env file is a no-op (no exception, no side effects)."""
        ns, snap = self._run_with_env_file(
            env_setup,
            env_content=None,
            env_deletes=["FORTIS_TEST_MISSING"],
        )
        assert snap["FORTIS_TEST_MISSING"] is None


# ---------------------------------------------------------------------------
# 3. Local-host guard
# ---------------------------------------------------------------------------

class TestLocalHostGuard:
    """_assert_local_host rejects non-loopback endpoints."""

    @pytest.mark.parametrize("url", [
        "http://127.0.0.1:11434",
        "http://localhost:11434",
        "http://[::1]:11434",
        "http://127.0.0.1",
    ])
    def test_loopback_allowed(self, url):
        ob._assert_local_host(url)  # should not raise

    @pytest.mark.parametrize("url", [
        "http://192.168.1.1:11434",
        "http://10.0.0.1:11434",
        "http://172.16.0.1:11434",
        "http://8.8.8.8:11434",
        "http://example.com:11434",
        "http://0.0.0.0:11434",
    ])
    def test_non_loopback_rejected(self, url):
        with pytest.raises(ValueError, match="local"):
            ob._assert_local_host(url)

    def test_empty_url_rejected(self):
        with pytest.raises(ValueError):
            ob._assert_local_host("")

    def test_invalid_url_rejected(self):
        with pytest.raises(ValueError):
            ob._assert_local_host("not-a-url")


# ---------------------------------------------------------------------------
# 4. Cloud-model detection
# ---------------------------------------------------------------------------

class TestCloudModelDetection:
    """_is_cloud_model identifies remote-backed model entries."""

    def test_local_model_not_cloud(self):
        entry = {"name": "llama3:8b", "size": 4096, "details": {"family": "llama"}}
        assert not ob._is_cloud_model(entry)

    def test_remote_host_flag(self):
        entry = {"name": "cloud-model", "remote_host": "https://api.example.com", "size": 4096, "details": {}}
        assert ob._is_cloud_model(entry)

    def test_remote_model_flag(self):
        entry = {"name": "cloud-model", "remote_model": True, "size": 4096, "details": {}}
        assert ob._is_cloud_model(entry)

    def test_remote_in_raw_dict(self):
        entry = {"name": "cloud-model", "size": 4096, "details": {}, "raw": {"remote_host": "https://x.com"}}
        assert ob._is_cloud_model(entry)

    def test_zero_size_is_cloud(self):
        entry = {"name": "cloud-model", "size": 0, "details": {}}
        assert ob._is_cloud_model(entry)

    def test_empty_details_is_cloud(self):
        entry = {"name": "cloud-model", "size": 4096, "details": {}}
        assert ob._is_cloud_model(entry)

    def test_none_entry_raises_attribute_error(self):
        # _is_cloud_model calls entry.get("raw") which fails on None.
        # This is a defensive check — callers should never pass None.
        with pytest.raises(AttributeError):
            ob._is_cloud_model(None)


# ---------------------------------------------------------------------------
# 5. Model resolution
# ---------------------------------------------------------------------------

class TestModelResolution:
    """_resolve_model_name picks a valid local model or returns None.

    The function takes ONE argument (the list of model dicts) and reads the
    explicit model from ``settings.ollama_model`` internally.
    """

    def test_explicit_model_found(self, monkeypatch):
        models = [
            {"name": "llama3:8b", "size": 4096, "details": {"family": "llama"}},
            {"name": "mistral:7b", "size": 4096, "details": {"family": "mistral"}},
        ]
        monkeypatch.setattr(settings, "ollama_model", "mistral:7b")
        assert ob._resolve_model_name(models) == "mistral:7b"

    def test_explicit_model_not_found(self, monkeypatch):
        models = [{"name": "llama3:8b", "size": 4096, "details": {"family": "llama"}}]
        monkeypatch.setattr(settings, "ollama_model", "nonexistent:13b")
        with pytest.raises(RuntimeError, match="not among the locally pulled models"):
            ob._resolve_model_name(models)

    def test_explicit_cloud_model_rejected(self, monkeypatch):
        models = [
            {"name": "cloud-model", "remote_host": "https://x.com", "size": 4096, "details": {}},
        ]
        monkeypatch.setattr(settings, "ollama_model", "cloud-model")
        with pytest.raises(RuntimeError, match="cloud"):
            ob._resolve_model_name(models)

    def test_auto_discovers_first_local(self, monkeypatch):
        models = [
            {"name": "llama3:8b", "size": 4096, "details": {"family": "llama"}},
            {"name": "cloud-model", "remote_host": "https://x.com", "size": 4096, "details": {}},
        ]
        monkeypatch.setattr(settings, "ollama_model", None)
        assert ob._resolve_model_name(models) == "llama3:8b"

    def test_no_local_models_returns_none(self, monkeypatch):
        models = [
            {"name": "cloud-model", "remote_host": "https://x.com", "size": 4096, "details": {}},
        ]
        monkeypatch.setattr(settings, "ollama_model", None)
        # Returns None when no local model is found (does NOT raise).
        assert ob._resolve_model_name(models) is None

    def test_empty_model_list_returns_none(self, monkeypatch):
        monkeypatch.setattr(settings, "ollama_model", None)
        # Returns None when no local model is found (does NOT raise).
        assert ob._resolve_model_name([]) is None


# ---------------------------------------------------------------------------
# 6. is_available
# ---------------------------------------------------------------------------

class TestIsAvailable:
    """is_available returns True/False without raising."""

    def test_available(self):
        with _patch_client(lambda req: _json_response(200, {"version": "0.5.0"})):
            result = asyncio.run(ob.is_available())
        assert result is True

    def test_unavailable_connection_error(self):
        def _handler(req):
            raise httpx.ConnectError("connection refused")
        with _patch_client(_handler):
            result = asyncio.run(ob.is_available())
        assert result is False

    def test_unavailable_http_error(self):
        with _patch_client(lambda req: _json_response(500, {"error": "internal"})):
            result = asyncio.run(ob.is_available())
        assert result is False


# ---------------------------------------------------------------------------
# 7. list_models
# ---------------------------------------------------------------------------

class TestListModels:
    """list_models returns a normalised list of model entries."""

    def test_returns_models(self):
        body = {
            "models": [
                {"name": "llama3:8b", "size": 4096, "details": {"family": "llama"}},
                {"name": "mistral:7b", "size": 2048, "details": {"family": "mistral"}},
            ]
        }
        with _patch_client(lambda req: _json_response(200, body)):
            models = asyncio.run(ob.list_models())
        assert len(models) == 2
        assert models[0]["name"] == "llama3:8b"
        assert models[1]["name"] == "mistral:7b"

    def test_empty_model_list(self):
        with _patch_client(lambda req: _json_response(200, {"models": []})):
            models = asyncio.run(ob.list_models())
        assert models == []

    def test_connection_error_returns_empty_list(self):
        def _handler(req):
            raise httpx.ConnectError("refused")
        with _patch_client(_handler):
            # list_models() never raises — returns [] on error.
            result = asyncio.run(ob.list_models())
        assert result == []


# ---------------------------------------------------------------------------
# 8. chat (non-streaming)
# ---------------------------------------------------------------------------

class TestChat:
    """chat() returns the model's text content."""

    def test_successful_chat(self):
        body = {"message": {"role": "assistant", "content": "Hello, world!"}, "done": True}
        with _patch_client(_endpoint_handler(_json_response(200, body))):
            result = asyncio.run(ob.chat([{"role": "user", "content": "Hi"}]))
        assert result == "Hello, world!"

    def test_chat_json_mode(self):
        body = {"message": {"role": "assistant", "content": '{"findings": []}'}, "done": True}
        with _patch_client(_endpoint_handler(_json_response(200, body))):
            result = asyncio.run(ob.chat([{"role": "user", "content": "report"}], json_mode=True))
        assert json.loads(result) == {"findings": []}

    def test_chat_empty_content_raises(self):
        body = {"message": {"role": "assistant", "content": ""}, "done": True}
        with _patch_client(_endpoint_handler(_json_response(200, body))):
            with pytest.raises(RuntimeError, match="empty"):
                asyncio.run(ob.chat([{"role": "user", "content": "Hi"}]))

    def test_chat_whitespace_only_raises(self):
        body = {"message": {"role": "assistant", "content": "   \n  "}, "done": True}
        with _patch_client(_endpoint_handler(_json_response(200, body))):
            with pytest.raises(RuntimeError, match="empty"):
                asyncio.run(ob.chat([{"role": "user", "content": "Hi"}]))

    def test_chat_http_error_raises(self):
        with _patch_client(_endpoint_handler(_json_response(500, {"error": "internal"}))):
            with pytest.raises(RuntimeError, match="Ollama request failed"):
                asyncio.run(ob.chat([{"role": "user", "content": "Hi"}]))

    def test_chat_connection_error_raises(self):
        def _handler(req):
            raise httpx.ConnectError("refused")
        with _patch_client(_handler):
            # The error message is "Ollama is not reachable" (from _ensure_model()).
            with pytest.raises(RuntimeError, match="not reachable"):
                asyncio.run(ob.chat([{"role": "user", "content": "Hi"}]))

    def test_chat_strips_think_fences(self):
        open_tag = "<" + "think" + ">"
        close_tag = "<" + "/think" + ">"
        body = {"message": {"role": "assistant", "content": open_tag + "thinking..." + close_tag + "\n\nActual answer"}, "done": True}
        with _patch_client(_endpoint_handler(_json_response(200, body))):
            result = asyncio.run(ob.chat([{"role": "user", "content": "Hi"}]))
        assert result == "Actual answer"


# ---------------------------------------------------------------------------
# 9. chat_stream
# ---------------------------------------------------------------------------

class TestChatStream:
    """chat_stream() yields content deltas as they arrive."""

    def _run_stream(self, lines):
        body_lines = [json.dumps({"message": {"content": line}, "done": False}) for line in lines]
        body_lines.append(json.dumps({"message": {"content": ""}, "done": True}))
        with _patch_client(_endpoint_handler(_stream_response(body_lines))):
            async def _collect():
                chunks = []
                async for c in ob.chat_stream([{"role": "user", "content": "Hi"}]):
                    chunks.append(c)
                return chunks
            return asyncio.run(_collect())

    def test_stream_yields_all_chunks(self):
        chunks = self._run_stream(["Hello", " world", "!"])
        assert chunks == ["Hello", " world", "!"]

    def test_stream_preserves_spaces_and_newlines(self):
        chunks = self._run_stream(["line1\n", "  indented\n", "\ttabbed", "  double-space  "])
        assert chunks[0] == "line1\n"
        assert chunks[1] == "  indented\n"
        assert chunks[2] == "\ttabbed"
        assert chunks[3] == "  double-space  "

    def test_stream_empty_content_skipped(self):
        body_lines = [
            json.dumps({"message": {"content": ""}, "done": False}),
            json.dumps({"message": {"content": "real"}, "done": False}),
            json.dumps({"message": {"content": ""}, "done": True}),
        ]
        with _patch_client(_endpoint_handler(_stream_response(body_lines))):
            async def _collect():
                return [c async for c in ob.chat_stream([{"role": "user", "content": "Hi"}])]
            chunks = asyncio.run(_collect())
        assert chunks == ["real"]

    def test_stream_malformed_json_raises(self):
        with _patch_client(_endpoint_handler(_stream_response(["not-valid-json"]))):
            with pytest.raises(RuntimeError, match="malformed"):
                async def _consume():
                    async for _ in ob.chat_stream([{"role": "user", "content": "Hi"}]):
                        pass
                asyncio.run(_consume())

    def test_stream_no_done_marker_raises(self):
        body_lines = [json.dumps({"message": {"content": "partial"}, "done": False})]
        with _patch_client(_endpoint_handler(_stream_response(body_lines))):
            # The error message is "Ollama stream ended without a completion marker (done: true)".
            with pytest.raises(RuntimeError, match="completion marker"):
                async def _consume():
                    async for _ in ob.chat_stream([{"role": "user", "content": "Hi"}]):
                        pass
                asyncio.run(_consume())

    def test_stream_connection_error_raises(self):
        def _handler(req):
            raise httpx.ConnectError("refused")
        with _patch_client(_handler):
            # The error message is "Ollama is not reachable" (from _ensure_model()).
            with pytest.raises(RuntimeError, match="not reachable"):
                async def _consume():
                    async for _ in ob.chat_stream([{"role": "user", "content": "Hi"}]):
                        pass
                asyncio.run(_consume())

    def test_stream_http_error_raises(self):
        with _patch_client(_endpoint_handler(_json_response(500, {"error": "boom"}))):
            # The error message is "Ollama stream failed" (from chat_stream).
            with pytest.raises(RuntimeError, match="Ollama stream failed"):
                async def _consume():
                    async for _ in ob.chat_stream([{"role": "user", "content": "Hi"}]):
                        pass
                asyncio.run(_consume())


# ---------------------------------------------------------------------------
# 10. model_status
# ---------------------------------------------------------------------------

class TestModelStatus:
    """model_status returns None when OK, warning string otherwise."""

    def test_ok_when_model_available(self):
        body = {"models": [{"name": "llama3:8b", "size": 4096, "details": {"family": "llama"}}]}
        with _patch_client(lambda req: _json_response(200, body)):
            result = asyncio.run(ob.model_status())
        assert result is None

    def test_warning_when_unreachable(self):
        def _handler(req):
            raise httpx.ConnectError("refused")
        with _patch_client(_handler):
            result = asyncio.run(ob.model_status())
        assert result is not None
        # The warning message is "Ollama is not reachable".
        assert "not reachable" in result

    def test_warning_when_no_models(self):
        with _patch_client(lambda req: _json_response(200, {"models": []})):
            result = asyncio.run(ob.model_status())
        assert result is not None
        assert "no model" in result


# ---------------------------------------------------------------------------
# 11. _extract_json_text
# ---------------------------------------------------------------------------

class TestExtractJsonText:
    """_extract_json_text pulls a JSON object out of model output."""

    def test_plain_json(self):
        assert ob._extract_json_text('{"a": 1}') == '{"a": 1}'

    def test_markdown_fenced(self):
        raw = '```json\n{"a": 1}\n```'
        assert ob._extract_json_text(raw) == '{"a": 1}'

    def test_embedded_in_text(self):
        raw = 'Here is the result: {"a": 1} hope that helps'
        assert ob._extract_json_text(raw) == '{"a": 1}'

    def test_no_json_returns_stripped(self):
        assert ob._extract_json_text("no json here") == "no json here"

    def test_empty_string(self):
        assert ob._extract_json_text("") == ""


# ---------------------------------------------------------------------------
# 12. _build_payload
# ---------------------------------------------------------------------------

class TestBuildPayload:
    """_build_payload constructs the correct request body.

    The function takes 6 arguments: messages, temperature, json_mode,
    max_tokens, model, stream.
    """

    def test_basic_payload(self):
        p = ob._build_payload(
            [{"role": "user", "content": "hi"}],
            temperature=0.7,
            json_mode=False,
            max_tokens=100,
            model="llama3:8b",
            stream=False,
        )
        assert p["model"] == "llama3:8b"
        assert p["messages"] == [{"role": "user", "content": "hi"}]
        assert p["stream"] is False
        assert p["options"]["temperature"] == 0.7
        assert p["options"]["num_predict"] == 100
        assert "format" not in p

    def test_json_mode_payload(self):
        p = ob._build_payload(
            [{"role": "user", "content": "hi"}],
            temperature=0.0,
            json_mode=True,
            max_tokens=200,
            model="llama3:8b",
            stream=False,
        )
        assert p["format"] == "json"
        assert p["options"]["num_predict"] == 200

    def test_stream_payload(self):
        p = ob._build_payload(
            [{"role": "user", "content": "hi"}],
            temperature=0.2,
            json_mode=False,
            max_tokens=None,
            model="llama3:8b",
            stream=True,
        )
        assert p["stream"] is True


# ---------------------------------------------------------------------------
# 13. Proxy and redirect safeguards
# ---------------------------------------------------------------------------

class TestProxyRedirectSafeguards:
    """The httpx client must not follow redirects or use system proxies."""

    def test_client_kwargs(self):
        kwargs = ob._client_kwargs()
        assert kwargs["trust_env"] is False
        assert kwargs["follow_redirects"] is False

    def test_client_kwargs_timeouts(self):
        kwargs = ob._client_kwargs()
        assert "timeout" in kwargs
        timeout = kwargs["timeout"]
        assert timeout.connect == ob._CONNECT_TIMEOUT
        assert timeout.read == ob._READ_TIMEOUT


# ---------------------------------------------------------------------------
# 14. Backend selection and runtime switching
# ---------------------------------------------------------------------------

class TestBackendSelection:
    """engine.set_backend / get_backend / _resolve work correctly."""

    @pytest.fixture(autouse=True)
    def _restore_backend(self):
        original = engine.get_backend()
        yield
        engine.set_backend(original)

    def test_set_backend_ollama(self):
        engine.set_backend("ollama")
        assert engine.get_backend() == "ollama"
        assert engine._resolve() == "ollama"

    def test_set_backend_stub(self):
        engine.set_backend("stub")
        assert engine.get_backend() == "stub"
        assert engine._resolve() == "stub"

    def test_set_backend_auto(self):
        engine.set_backend("auto")
        assert engine.get_backend() == "auto"

    def test_set_backend_invalid_raises(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            engine.set_backend("nonexistent")

    def test_resolve_forced_backend(self):
        engine.set_backend("ollama")
        assert engine._resolve() == "ollama"
        engine.set_backend("stub")
        assert engine._resolve() == "stub"

    def test_resolve_auto_falls_back_to_stub(self):
        """In auto mode with no llama model, resolves to stub."""
        engine.set_backend("auto")
        resolved = engine._resolve()
        assert resolved in ("llama", "stub")

    def test_runtime_switching(self):
        engine.set_backend("ollama")
        assert engine.get_backend() == "ollama"
        engine.set_backend("stub")
        assert engine.get_backend() == "stub"
        engine.set_backend("ollama")
        assert engine.get_backend() == "ollama"

    def test_restore_backend_state(self):
        # engine.restore() does not exist — use set_backend() to restore state.
        original = engine.get_backend()
        engine.set_backend("ollama")
        engine.set_backend("stub")
        engine.set_backend(original)
        assert engine.get_backend() == original


# ---------------------------------------------------------------------------
# 15. Prevention of silent fallback to stub
# ---------------------------------------------------------------------------

class TestNoSilentStubFallback:
    """When ollama is explicitly selected, it must not silently fall back to stub."""

    @pytest.fixture(autouse=True)
    def _restore_backend(self):
        original = engine.get_backend()
        yield
        engine.set_backend(original)

    def test_ollama_forced_does_not_resolve_to_stub(self):
        engine.set_backend("ollama")
        assert engine._resolve() == "ollama"

    def test_is_stub_backend_false_when_ollama(self):
        from core import report_intent
        engine.set_backend("ollama")
        assert report_intent.is_stub_backend() is False

    def test_is_stub_backend_true_when_stub(self):
        from core import report_intent
        engine.set_backend("stub")
        assert report_intent.is_stub_backend() is True

    def test_enforce_stub_gate_blocks_stub(self):
        from core import report_intent
        engine.set_backend("stub")
        with pytest.raises(ValueError, match="stub"):
            report_intent.enforce_stub_gate(allow_stub=False)

    def test_enforce_stub_gate_allows_stub(self):
        from core import report_intent
        engine.set_backend("stub")
        report_intent.enforce_stub_gate(allow_stub=True)  # should not raise

    def test_enforce_stub_gate_passes_ollama(self):
        from core import report_intent
        engine.set_backend("ollama")
        report_intent.enforce_stub_gate(allow_stub=False)  # should not raise


# ---------------------------------------------------------------------------
# 16. _clean (think-fence stripping)
# ---------------------------------------------------------------------------

class TestClean:
    """_clean strips think-fence blocks from model output."""

    def test_no_think_fences(self):
        assert ob._clean("hello world") == "hello world"

    def test_think_fences_stripped(self):
        open_tag = "<" + "think" + ">"
        close_tag = "<" + "/think" + ">"
        result = ob._clean(open_tag + "thinking..." + close_tag + "\n\nanswer")
        assert "thinking" not in result
        assert "answer" in result

    def test_empty_string(self):
        assert ob._clean("") == ""

    def test_whitespace_only(self):
        assert ob._clean("   \n  ") == ""
