"""
Integration tests for Ollama backend routing, report generation,
chat history integrity, and error-message sanitisation.

All tests run offline: the Ollama HTTP API is mocked via httpx.MockTransport
so no server, model, GPU, or network is required.
"""
import asyncio
import json
import os
import sys
from unittest.mock import patch

import httpx
import pytest

# Ensure the project root is importable (mirrors conftest.py).
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("FORTIS_LLM_BACKEND", "ollama")

import core.config as config_mod
from core.config import settings
import engine
import engine.ollama_backend as ob
from core import report_intent
from core import store
from core.routers import chat as chat_router
from core.routers import report as report_router


# ---------------------------------------------------------------------------
# Helpers: httpx.MockTransport-based mocking
# ---------------------------------------------------------------------------

def _make_transport(handler):
    """Build an httpx.MockTransport from a handler function.

    The handler receives (request: httpx.Request) and returns an
    httpx.Response.
    """
    def _sync_handler(request: httpx.Request) -> httpx.Response:
        return handler(request)

    return httpx.MockTransport(_sync_handler)


def _patch_client(handler):
    """Patch httpx.AsyncClient in the ollama_backend module so that all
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


def _make_async_client(
    handler=None, stream_handler=None, connect_error=None, models=None
):
    """Build a transport handler that routes by endpoint path.

    - ``/api/version`` → always ``{"version": "0.5.0"}`` (unless ``connect_error``)
    - ``/api/tags`` → returns the ``models`` list (default: one local model)
    - ``/api/chat`` → uses the provided ``handler`` or ``stream_handler``

    Returns a callable suitable for ``_patch_client()``.
    """
    if models is None:
        models = [{"name": "test-model", "size": 4096, "details": {"family": "llama"}}]

    def _handler(request: httpx.Request) -> httpx.Response:
        if connect_error is not None:
            if isinstance(connect_error, httpx.HTTPError):
                raise connect_error
            raise httpx.ConnectError(str(connect_error))
        path = request.url.path
        if path == "/api/version":
            return _json_response(200, {"version": "0.5.0"})
        if path == "/api/tags":
            return _json_response(200, {"models": models})
        if path == "/api/chat":
            if stream_handler:
                return stream_handler("POST", str(request.url))
            if handler:
                return handler("POST", str(request.url))
            return _json_response(200, {"message": {"content": ""}, "done": True})
        return _json_response(404, {"error": f"unknown endpoint: {path}"})
    return _handler


def _make_response(status_code: int, json_body=None):
    """Build a JSON httpx.Response (replaces the old MagicMock version)."""
    if json_body is not None:
        return httpx.Response(status_code, json=json_body)
    return httpx.Response(status_code)


def _make_stream_response(lines: list):
    """Build a streaming httpx.Response (replaces the old MagicMock version)."""
    return _stream_response(lines)


# ---------------------------------------------------------------------------
# 1. Successful chat via engine dispatch
# ---------------------------------------------------------------------------

class TestEngineChatDispatch:
    """engine.chat() dispatches to the ollama backend when selected."""

    def test_chat_dispatches_to_ollama(self):
        engine.set_backend("ollama")
        body = {"message": {"role": "assistant", "content": "dispatched!"}, "done": True}
        client = _make_async_client(handler=lambda m, u: _make_response(200, body))
        with _patch_client(client):
            result = asyncio.run(engine.chat([{"role": "user", "content": "Hi"}]))
        assert result == "dispatched!"

    def test_chat_stream_dispatches_to_ollama(self):
        engine.set_backend("ollama")
        body_lines = [
            json.dumps({"message": {"content": "stream"}, "done": False}),
            json.dumps({"message": {"content": ""}, "done": True}),
        ]
        stream_resp = _make_stream_response(body_lines)
        client = _make_async_client(stream_handler=lambda m, u: stream_resp)
        with _patch_client(client):
            async def _collect():
                return [c async for c in engine.chat_stream([{"role": "user", "content": "Hi"}])]
            chunks = asyncio.run(_collect())
        assert chunks == ["stream"]


# ---------------------------------------------------------------------------
# 2. Unavailable Ollama server
# ---------------------------------------------------------------------------

class TestUnavailableServer:
    """When Ollama is unreachable, errors are raised with clear messages."""

    def test_chat_unreachable(self):
        engine.set_backend("ollama")
        client = _make_async_client(connect_error=Exception("connection refused"))
        with _patch_client(client):
            with pytest.raises(RuntimeError, match="not reachable"):
                asyncio.run(engine.chat([{"role": "user", "content": "Hi"}]))

    def test_chat_stream_unreachable(self):
        engine.set_backend("ollama")
        client = _make_async_client(connect_error=Exception("connection refused"))
        with _patch_client(client):
            with pytest.raises(RuntimeError, match="not reachable"):
                async def _consume():
                    async for _ in engine.chat_stream([{"role": "user", "content": "Hi"}]):
                        pass
                asyncio.run(_consume())

    def test_model_status_unreachable(self):
        engine.set_backend("ollama")
        client = _make_async_client(connect_error=Exception("refused"))
        with _patch_client(client):
            warning = asyncio.run(engine.check_model_available())
        assert warning is not None
        assert "not reachable" in warning


# ---------------------------------------------------------------------------
# 3. Missing model
# ---------------------------------------------------------------------------

class TestMissingModel:
    """When no local model is available, errors are raised."""

    def test_chat_no_model(self):
        engine.set_backend("ollama")
        # list_models returns empty, so _ensure_model raises
        client = _make_async_client(models=[])
        with _patch_client(client):
            with pytest.raises(RuntimeError, match="No locally pulled Ollama model"):
                asyncio.run(engine.chat([{"role": "user", "content": "Hi"}]))

    def test_model_status_no_model(self):
        engine.set_backend("ollama")
        client = _make_async_client(models=[])
        with _patch_client(client):
            warning = asyncio.run(engine.check_model_available())
        assert warning is not None
        assert "no model" in warning


# ---------------------------------------------------------------------------
# 4. Inference failure (HTTP error)
# ---------------------------------------------------------------------------

class TestInferenceFailure:
    """HTTP errors from the Ollama API produce clear RuntimeError."""

    def test_chat_http_500(self):
        engine.set_backend("ollama")
        client = _make_async_client(handler=lambda m, u: _make_response(500, {"error": "internal"}))
        with _patch_client(client):
            with pytest.raises(RuntimeError, match="failed"):
                asyncio.run(engine.chat([{"role": "user", "content": "Hi"}]))

    def test_chat_http_404(self):
        engine.set_backend("ollama")
        client = _make_async_client(handler=lambda m, u: _make_response(404, {"error": "not found"}))
        with _patch_client(client):
            with pytest.raises(RuntimeError, match="failed"):
                asyncio.run(engine.chat([{"role": "user", "content": "Hi"}]))


# ---------------------------------------------------------------------------
# 5. Empty and malformed responses
# ---------------------------------------------------------------------------

class TestEmptyMalformedResponses:
    """Empty, whitespace-only, and malformed responses are rejected."""

    def test_chat_empty_content(self):
        engine.set_backend("ollama")
        body = {"message": {"role": "assistant", "content": ""}, "done": True}
        client = _make_async_client(handler=lambda m, u: _make_response(200, body))
        with _patch_client(client):
            with pytest.raises(RuntimeError, match="empty"):
                asyncio.run(engine.chat([{"role": "user", "content": "Hi"}]))

    def test_chat_whitespace_only(self):
        engine.set_backend("ollama")
        body = {"message": {"role": "assistant", "content": "  \n\t  "}, "done": True}
        client = _make_async_client(handler=lambda m, u: _make_response(200, body))
        with _patch_client(client):
            with pytest.raises(RuntimeError, match="empty"):
                asyncio.run(engine.chat([{"role": "user", "content": "Hi"}]))

    def test_stream_malformed_json(self):
        engine.set_backend("ollama")
        stream_resp = _make_stream_response(["{invalid json"])
        client = _make_async_client(stream_handler=lambda m, u: stream_resp)
        with _patch_client(client):
            with pytest.raises(RuntimeError, match="malformed"):
                async def _consume():
                    async for _ in engine.chat_stream([{"role": "user", "content": "Hi"}]):
                        pass
                asyncio.run(_consume())

    def test_stream_interrupted_no_done(self):
        engine.set_backend("ollama")
        body_lines = [json.dumps({"message": {"content": "partial"}, "done": False})]
        stream_resp = _make_stream_response(body_lines)
        client = _make_async_client(stream_handler=lambda m, u: stream_resp)
        with _patch_client(client):
            with pytest.raises(RuntimeError, match="interrupted"):
                async def _consume():
                    async for _ in engine.chat_stream([{"role": "user", "content": "Hi"}]):
                        pass
                asyncio.run(_consume())


# ---------------------------------------------------------------------------
# 6. Cloud-backed model rejection
# ---------------------------------------------------------------------------

class TestCloudModelRejection:
    """Cloud-backed models are rejected at resolution time."""

    def test_explicit_cloud_model_rejected(self):
        engine.set_backend("ollama")
        models = [{"name": "cloud", "remote_host": "https://x.com", "size": 4096, "details": {}}]
        original_model = settings.ollama_model
        settings.ollama_model = "cloud"
        try:
            client = _make_async_client(models=models)
            with _patch_client(client):
                with pytest.raises(RuntimeError, match="cloud"):
                    asyncio.run(engine.chat([{"role": "user", "content": "Hi"}]))
        finally:
            settings.ollama_model = original_model

    def test_auto_discovery_skips_cloud(self):
        engine.set_backend("ollama")
        models = [
            {"name": "cloud", "remote_host": "https://x.com", "size": 4096, "details": {}},
            {"name": "local", "size": 4096, "details": {"family": "llama"}},
        ]
        original_model = settings.ollama_model
        settings.ollama_model = None
        try:
            chat_body = {"message": {"role": "assistant", "content": "local reply"}, "done": True}
            captured = {}

            def _handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/api/version":
                    return _json_response(200, {"version": "0.5.0"})
                if request.url.path == "/api/tags":
                    return _json_response(200, {"models": models})
                if request.url.path == "/api/chat":
                    captured["model"] = json.loads(request.content).get("model")
                    return _json_response(200, chat_body)
                return _json_response(404, {"error": "unknown endpoint"})

            with _patch_client(_handler):
                result = asyncio.run(engine.chat([{"role": "user", "content": "Hi"}]))
            assert result == "local reply"
            assert captured.get("model") == "local", (
                f"Expected local model to be selected, got: {captured.get('model')!r}"
            )
        finally:
            settings.ollama_model = original_model


# ---------------------------------------------------------------------------
# 7. Non-local endpoint rejection
# ---------------------------------------------------------------------------

class TestNonLocalEndpointRejection:
    """Non-loopback Ollama endpoints are rejected."""

    @pytest.mark.parametrize("host", [
        "http://192.168.1.1:11434",
        "http://10.0.0.1:11434",
        "http://example.com:11434",
    ])
    def test_non_local_host_rejected(self, host):
        engine.set_backend("ollama")
        original_host = settings.ollama_host
        original_model = settings.ollama_model
        settings.ollama_host = host
        try:
            client = _make_async_client(models=[])
            with _patch_client(client):
                with pytest.raises((ValueError, RuntimeError)):
                    asyncio.run(engine.chat([{"role": "user", "content": "Hi"}]))
        finally:
            settings.ollama_host = original_host
            settings.ollama_model = original_model


# ---------------------------------------------------------------------------
# 8. Proxy and redirect safeguards
# ---------------------------------------------------------------------------

class TestProxyRedirectSafeguards:
    """httpx client must not follow redirects or use system proxies."""

    def test_trust_env_false(self):
        kwargs = ob._client_kwargs()
        assert kwargs["trust_env"] is False

    def test_follow_redirects_false(self):
        kwargs = ob._client_kwargs()
        assert kwargs["follow_redirects"] is False


# ---------------------------------------------------------------------------
# 9. Prevention of silent stub fallback
# ---------------------------------------------------------------------------

class TestNoSilentStubFallback:
    """Explicit ollama selection must not silently fall back to stub."""

    def test_ollama_resolve_not_stub(self):
        engine.set_backend("ollama")
        assert engine._resolve() == "ollama"

    def test_is_stub_backend_false(self):
        engine.set_backend("ollama")
        assert report_intent.is_stub_backend() is False

    def test_stub_gate_blocks_stub(self):
        engine.set_backend("stub")
        with pytest.raises(ValueError, match="stub"):
            report_intent.enforce_stub_gate(allow_stub=False)

    def test_stub_gate_passes_ollama(self):
        engine.set_backend("ollama")
        report_intent.enforce_stub_gate(allow_stub=False)


# ---------------------------------------------------------------------------
# 10. Report generation: invalid/placeholder prevention
# ---------------------------------------------------------------------------

class TestReportGenerationSafeguards:
    """Report generation must not produce placeholder output when the backend fails."""

    def test_report_stub_gate_blocks(self):
        """Stub backend without allow_stub raises ValueError (400)."""
        engine.set_backend("stub")
        with pytest.raises(ValueError, match="stub"):
            report_intent.enforce_stub_gate(allow_stub=False)

    def test_report_stub_gate_allows_with_flag(self):
        """Stub backend with allow_stub=True passes the gate."""
        engine.set_backend("stub")
        report_intent.enforce_stub_gate(allow_stub=True)

    def test_report_ollama_passes_gate(self):
        """Ollama backend passes the stub gate."""
        engine.set_backend("ollama")
        report_intent.enforce_stub_gate(allow_stub=False)

    def test_report_reply_format_stub(self):
        """Stub report reply includes the placeholder warning."""
        result = {
            "engagement": {"client_name": "Acme", "engagement_name": "Pentest"},
            "format": "docx",
            "findings_count": 5,
            "overall_risk_rating": "High",
            "download_url": "/reports/acme_pentest.docx",
        }
        reply = report_intent.format_report_reply(result, is_stub=True)
        assert "placeholder" in reply.lower() or "stub" in reply.lower()

    def test_report_reply_format_real(self):
        """Real report reply does not include placeholder warning."""
        result = {
            "engagement": {"client_name": "Acme", "engagement_name": "Pentest"},
            "format": "docx",
            "findings_count": 5,
            "overall_risk_rating": "High",
            "download_url": "/reports/acme_pentest.docx",
        }
        reply = report_intent.format_report_reply(result, is_stub=False)
        assert "placeholder" not in reply.lower()


# ---------------------------------------------------------------------------
# 11. Chat history: failed responses not persisted
# ---------------------------------------------------------------------------

class TestChatHistoryIntegrity:
    """Failed or incomplete streaming responses must not be saved to chat history."""

    def test_failed_stream_not_persisted(self, monkeypatch):
        """When chat_stream raises RuntimeError, no assistant turn is persisted."""
        engine.set_backend("ollama")

        # Make chat_stream raise
        async def failing_stream(messages, **kw):
            raise RuntimeError("Ollama backend is unreachable")
            yield  # make it an async generator

        monkeypatch.setattr(chat_router, "chat_stream", failing_stream)

        from fastapi.testclient import TestClient
        from core.main import app
        import core.main as main_mod

        # Prevent startup from contacting a real Ollama server
        async def _no_check():
            return None
        monkeypatch.setattr(main_mod, "check_model_available", _no_check)

        with TestClient(app) as client:
            # Create engagement
            resp = client.post("/engagements", json={"client_name": "Test", "engagement_name": "integrity"})
            assert resp.status_code == 200, resp.text
            eid = resp.json()["id"]

            # Send a streaming chat message (will fail)
            resp = client.post("/chat/stream", json={"engagement_id": eid, "message": "hello"})
            assert resp.status_code == 200
            body = resp.text
            assert "unavailable" in body.lower() or "error" in body.lower()

            # Verify no assistant message was persisted
            history = store.get_chat_history(eid)
            assistant_msgs = [m for m in history if m["role"] == "assistant"]
            assert len(assistant_msgs) == 0, "Failed response must not be persisted"

            # Cleanup
            store.clear_chat_history(eid)

    def test_successful_stream_persisted(self, monkeypatch):
        """Successful streaming responses ARE persisted to chat history."""
        engine.set_backend("ollama")

        async def working_stream(messages, **kw):
            yield "Hello"
            yield " world"

        monkeypatch.setattr(chat_router, "chat_stream", working_stream)

        from fastapi.testclient import TestClient
        from core.main import app
        import core.main as main_mod

        # Prevent startup from contacting a real Ollama server
        async def _no_check():
            return None
        monkeypatch.setattr(main_mod, "check_model_available", _no_check)

        with TestClient(app) as client:
            resp = client.post("/engagements", json={"client_name": "Test", "engagement_name": "persist"})
            assert resp.status_code == 200, resp.text
            eid = resp.json()["id"]

            resp = client.post("/chat/stream", json={"engagement_id": eid, "message": "hi"})
            assert resp.status_code == 200
            assert "Hello world" in resp.text

            history = store.get_chat_history(eid)
            assistant_msgs = [m for m in history if m["role"] == "assistant"]
            assert len(assistant_msgs) == 1
            assert assistant_msgs[0]["content"] == "Hello world"

            store.clear_chat_history(eid)


# ---------------------------------------------------------------------------
# 12. Error message sanitisation
# ---------------------------------------------------------------------------

class TestErrorSanitisation:
    """HTTP error responses must not leak internal details."""

    def test_chat_503_sanitised(self, monkeypatch):
        """Chat endpoint returns a sanitised 503 message on backend failure."""
        engine.set_backend("ollama")

        async def failing_chat(messages, **kw):
            raise RuntimeError("Ollama backend is unreachable at http://192.168.1.1:11434 (secret-key=abc123)")

        monkeypatch.setattr(chat_router, "chat", failing_chat)

        from fastapi.testclient import TestClient
        from core.main import app
        import core.main as main_mod

        # Prevent startup from contacting a real Ollama server
        async def _no_check():
            return None
        monkeypatch.setattr(main_mod, "check_model_available", _no_check)

        with TestClient(app) as client:
            resp = client.post("/engagements", json={"client_name": "Test", "engagement_name": "sanitize"})
            assert resp.status_code == 200, resp.text
            eid = resp.json()["id"]

            resp = client.post("/chat", json={"engagement_id": eid, "message": "hello"})
            assert resp.status_code == 503
            body = resp.json()
            detail = body.get("detail", "")
            # Must NOT leak internal details
            assert "192.168.1.1" not in detail
            assert "secret-key" not in detail
            assert "abc123" not in detail
            # Must contain the sanitised message
            assert "unavailable" in detail.lower() or "error" in detail.lower()

            store.clear_chat_history(eid)

    def test_chat_stream_503_sanitised(self, monkeypatch):
        """Streaming chat endpoint returns sanitised error on failure."""
        engine.set_backend("ollama")

        async def failing_stream(messages, **kw):
            raise RuntimeError("Connection to http://10.0.0.5:9999 failed (token=xyz789)")
            yield

        monkeypatch.setattr(chat_router, "chat_stream", failing_stream)

        from fastapi.testclient import TestClient
        from core.main import app
        import core.main as main_mod

        # Prevent startup from contacting a real Ollama server
        async def _no_check():
            return None
        monkeypatch.setattr(main_mod, "check_model_available", _no_check)

        with TestClient(app) as client:
            resp = client.post("/engagements", json={"client_name": "Test", "engagement_name": "stream-sanitize"})
            assert resp.status_code == 200, resp.text
            eid = resp.json()["id"]

            resp = client.post("/chat/stream", json={"engagement_id": eid, "message": "hello"})
            # Stream endpoint returns 200 with error text in body
            assert resp.status_code == 200
            body = resp.text
            assert "10.0.0.5" not in body
            assert "token=xyz789" not in body
            assert "unavailable" in body.lower() or "error" in body.lower()

            store.clear_chat_history(eid)

    def test_report_503_sanitised(self, monkeypatch):
        """Report endpoint returns sanitised 503 on backend failure."""
        engine.set_backend("ollama")

        # Patch the reference in the report router's namespace (it imports
        # generate_security_report directly, so patching core.analysis has no effect)
        async def failing_report(engagement_id, focus_instructions=""):
            raise RuntimeError("Ollama failed at http://172.16.0.1:11434 (api_key=leaked)")

        monkeypatch.setattr(report_router, "generate_security_report", failing_report)

        from fastapi.testclient import TestClient
        from core.main import app
        import core.main as main_mod

        # Prevent startup from contacting a real Ollama server
        async def _no_check():
            return None
        monkeypatch.setattr(main_mod, "check_model_available", _no_check)

        with TestClient(app) as client:
            resp = client.post("/engagements", json={"client_name": "Test", "engagement_name": "report-sanitize"})
            assert resp.status_code == 200, resp.text
            eid = resp.json()["id"]

            resp = client.post("/report/generate", json={"engagement_id": eid, "format": "docx"})
            assert resp.status_code == 503
            body = resp.json()
            detail = body.get("detail", "")
            assert "172.16.0.1" not in detail
            assert "api_key" not in detail
            assert "leaked" not in detail

            store.clear_chat_history(eid)

    def test_error_message_no_stack_trace(self, monkeypatch):
        """Error responses must not contain Python stack traces."""
        engine.set_backend("ollama")

        async def failing_chat(messages, **kw):
            raise RuntimeError("Traceback (most recent call last):\n  File 'x.py', line 1")

        monkeypatch.setattr(chat_router, "chat", failing_chat)

        from fastapi.testclient import TestClient
        from core.main import app
        import core.main as main_mod

        # Prevent startup from contacting a real Ollama server
        async def _no_check():
            return None
        monkeypatch.setattr(main_mod, "check_model_available", _no_check)

        with TestClient(app) as client:
            resp = client.post("/engagements", json={"client_name": "Test", "engagement_name": "no-traceback"})
            assert resp.status_code == 200, resp.text
            eid = resp.json()["id"]

            resp = client.post("/chat", json={"engagement_id": eid, "message": "hello"})
            assert resp.status_code == 503
            body = resp.json()
            detail = body.get("detail", "")
            assert "Traceback" not in detail
            assert "File '" not in detail

            store.clear_chat_history(eid)


# ---------------------------------------------------------------------------
# 13. Streaming formatting preservation
# ---------------------------------------------------------------------------

class TestStreamingFormatting:
    """Streaming must preserve spaces, newlines, and formatting exactly."""

    def test_preserves_leading_trailing_spaces(self):
        engine.set_backend("ollama")
        chunks = ["  leading", "trailing  ", "  both  "]
        body_lines = [json.dumps({"message": {"content": c}, "done": False}) for c in chunks]
        body_lines.append(json.dumps({"message": {"content": ""}, "done": True}))
        stream_resp = _make_stream_response(body_lines)
        client = _make_async_client(stream_handler=lambda m, u: stream_resp)
        with _patch_client(client):
            async def _collect():
                return [c async for c in engine.chat_stream([{"role": "user", "content": "Hi"}])]
            result = asyncio.run(_collect())
        assert result[0] == "  leading"
        assert result[1] == "trailing  "
        assert result[2] == "  both  "

    def test_preserves_newlines(self):
        engine.set_backend("ollama")
        chunks = ["line1\n", "\n", "line3\n\n", "line5"]
        body_lines = [json.dumps({"message": {"content": c}, "done": False}) for c in chunks]
        body_lines.append(json.dumps({"message": {"content": ""}, "done": True}))
        stream_resp = _make_stream_response(body_lines)
        client = _make_async_client(stream_handler=lambda m, u: stream_resp)
        with _patch_client(client):
            async def _collect():
                return [c async for c in engine.chat_stream([{"role": "user", "content": "Hi"}])]
            result = asyncio.run(_collect())
        assert result[0] == "line1\n"
        assert result[1] == "\n"
        assert result[2] == "line3\n\n"
        assert result[3] == "line5"

    def test_preserves_tabs(self):
        engine.set_backend("ollama")
        chunks = ["\tindented", "  spaces", "\t\tdeep"]
        body_lines = [json.dumps({"message": {"content": c}, "done": False}) for c in chunks]
        body_lines.append(json.dumps({"message": {"content": ""}, "done": True}))
        stream_resp = _make_stream_response(body_lines)
        client = _make_async_client(stream_handler=lambda m, u: stream_resp)
        with _patch_client(client):
            async def _collect():
                return [c async for c in engine.chat_stream([{"role": "user", "content": "Hi"}])]
            result = asyncio.run(_collect())
        assert result[0] == "\tindented"
        assert result[1] == "  spaces"
        assert result[2] == "\t\tdeep"

    def test_preserves_unicode(self):
        engine.set_backend("ollama")
        chunks = ["héllo", "wörld", "日本語", "emoji 🎉"]
        body_lines = [json.dumps({"message": {"content": c}, "done": False}) for c in chunks]
        body_lines.append(json.dumps({"message": {"content": ""}, "done": True}))
        stream_resp = _make_stream_response(body_lines)
        client = _make_async_client(stream_handler=lambda m, u: stream_resp)
        with _patch_client(client):
            async def _collect():
                return [c async for c in engine.chat_stream([{"role": "user", "content": "Hi"}])]
            result = asyncio.run(_collect())
        assert result == chunks


# ---------------------------------------------------------------------------
# 14. JSON mode responses
# ---------------------------------------------------------------------------

class TestJsonMode:
    """JSON mode responses are correctly parsed and returned."""

    def test_json_mode_returns_valid_json(self):
        engine.set_backend("ollama")
        body = {"message": {"role": "assistant", "content": '{"findings": [{"id": 1, "severity": "high"}]}'}, "done": True}
        client = _make_async_client(handler=lambda m, u: _make_response(200, body))
        with _patch_client(client):
            result = asyncio.run(engine.chat([{"role": "user", "content": "report"}], json_mode=True))
        parsed = json.loads(result)
        assert "findings" in parsed
        assert parsed["findings"][0]["severity"] == "high"

    def test_json_mode_with_markdown_fences(self):
        engine.set_backend("ollama")
        body = {"message": {"role": "assistant", "content": '```json\n{"a": 1}\n```'}, "done": True}
        client = _make_async_client(handler=lambda m, u: _make_response(200, body))
        with _patch_client(client):
            result = asyncio.run(engine.chat([{"role": "user", "content": "report"}], json_mode=True))
        parsed = json.loads(result)
        assert parsed == {"a": 1}

    def test_json_mode_empty_raises(self):
        engine.set_backend("ollama")
        body = {"message": {"role": "assistant", "content": ""}, "done": True}
        client = _make_async_client(handler=lambda m, u: _make_response(200, body))
        with _patch_client(client):
            with pytest.raises(RuntimeError, match="empty"):
                asyncio.run(engine.chat([{"role": "user", "content": "report"}], json_mode=True))


# ---------------------------------------------------------------------------
# 15. Backend switching during a session
# ---------------------------------------------------------------------------

class TestRuntimeSwitching:
    """Backend can be switched at runtime and dispatch follows."""

    def test_switch_ollama_to_stub(self):
        engine.set_backend("ollama")
        assert engine.get_backend() == "ollama"

        engine.set_backend("stub")
        assert engine.get_backend() == "stub"
        assert engine._resolve() == "stub"

        # Stub chat should work without network
        result = asyncio.run(engine.chat([{"role": "user", "content": "Hi"}]))
        assert isinstance(result, str)
        assert len(result) > 0

    def test_switch_stub_to_ollama(self):
        engine.set_backend("stub")
        assert engine.get_backend() == "stub"

        engine.set_backend("ollama")
        assert engine.get_backend() == "ollama"
        assert engine._resolve() == "ollama"

    def test_switch_preserves_settings(self):
        """Switching backends does not alter settings."""
        original_host = settings.ollama_host
        original_model = settings.ollama_model

        engine.set_backend("stub")
        engine.set_backend("ollama")

        assert settings.ollama_host == original_host
        assert settings.ollama_model == original_model


# ---------------------------------------------------------------------------
# 16. .env loading regardless of import order
# ---------------------------------------------------------------------------

class TestEnvLoadingOrder:
    """FORTIS_LLM_BACKEND from .env is loaded regardless of import order."""

    def test_env_file_loaded_at_import(self):
        """The .env loader runs at import time and sets FORTIS_* keys."""
        # Verify the loader function exists and is callable
        assert callable(config_mod._load_env_file)

    def test_env_file_respects_existing_env(self, monkeypatch, tmp_path):
        """Existing env vars are NOT overridden by .env file values."""
        env_file = tmp_path / ".env"
        env_file.write_text("FORTIS_LLM_BACKEND=stub\n")
        monkeypatch.setenv("FORTIS_LLM_BACKEND", "ollama")
        # Point config_mod.__file__ at a path two levels below the tmp dir
        # so _load_env_file resolves to our isolated .env
        monkeypatch.setattr(config_mod, "__file__", str(tmp_path / "core" / "config.py"))
        config_mod._load_env_file()
        assert os.environ["FORTIS_LLM_BACKEND"] == "ollama"

    def test_env_file_sets_missing_backend(self, monkeypatch, tmp_path):
        """If FORTIS_LLM_BACKEND is not set, .env provides it."""
        env_file = tmp_path / ".env"
        env_file.write_text("FORTIS_LLM_BACKEND=ollama\n")
        monkeypatch.delenv("FORTIS_LLM_BACKEND", raising=False)
        monkeypatch.setattr(config_mod, "__file__", str(tmp_path / "core" / "config.py"))
        try:
            config_mod._load_env_file()
            assert os.environ.get("FORTIS_LLM_BACKEND") == "ollama"
        finally:
            os.environ.pop("FORTIS_LLM_BACKEND", None)

    def test_env_file_quoted_values(self, monkeypatch, tmp_path):
        """Quoted values in .env are unquoted correctly."""
        env_file = tmp_path / ".env"
        env_file.write_text('FORTIS_TEST_QUOTED="hello world"\n')
        monkeypatch.delenv("FORTIS_TEST_QUOTED", raising=False)
        monkeypatch.setattr(config_mod, "__file__", str(tmp_path / "core" / "config.py"))
        try:
            config_mod._load_env_file()
            assert os.environ.get("FORTIS_TEST_QUOTED") == "hello world"
        finally:
            os.environ.pop("FORTIS_TEST_QUOTED", None)

    def test_env_file_single_quotes(self, monkeypatch, tmp_path):
        """Single-quoted values in .env are unquoted correctly."""
        env_file = tmp_path / ".env"
        env_file.write_text("FORTIS_TEST_SINGLE='hello world'\n")
        monkeypatch.delenv("FORTIS_TEST_SINGLE", raising=False)
        monkeypatch.setattr(config_mod, "__file__", str(tmp_path / "core" / "config.py"))
        try:
            config_mod._load_env_file()
            assert os.environ.get("FORTIS_TEST_SINGLE") == "hello world"
        finally:
            os.environ.pop("FORTIS_TEST_SINGLE", None)


# ---------------------------------------------------------------------------
# FastAPI endpoint tests (Phase 4b)
# ---------------------------------------------------------------------------

def _endpoint_handler_for(tags_response, version_response=None):
    """Build a transport handler for the FastAPI endpoint tests.

    tags_response: httpx.Response or Exception for /api/tags
    version_response: httpx.Response or Exception for /api/version
    """
    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/version":
            if isinstance(version_response, Exception):
                raise version_response
            if version_response is not None:
                return version_response
            return httpx.Response(200, json={"version": "0.9.0"})
        if path == "/api/tags":
            if isinstance(tags_response, Exception):
                raise tags_response
            return tags_response
        return httpx.Response(404)
    return _handler


def _make_test_client(monkeypatch, tags_response, version_response=None):
    """Build a TestClient with the ollama backend's HTTP client mocked."""
    from fastapi.testclient import TestClient
    import server.app as app_module

    handler = _endpoint_handler_for(tags_response, version_response)
    transport = httpx.MockTransport(handler)

    class _MockAsyncClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(ob.httpx, "AsyncClient", _MockAsyncClient)
    return TestClient(app_module.app)


class TestOllamaStatusEndpoint:
    """GET /api/ollama/status — FastAPI endpoint tests."""

    def test_status_ok(self, monkeypatch):
        """Reachable Ollama with a local model → status ok."""
        tags = httpx.Response(200, json={"models": [
            {"name": "llama3:8b", "size": 4_700_000_000,
             "details": {"family": "llama"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["status"] == "ok"
        assert data["model"] == "llama3:8b"
        assert data["model_count"] == 1
        assert data["warning"] is None

    def test_status_unavailable(self, monkeypatch):
        """Ollama unreachable → status unavailable."""
        err = httpx.ConnectError("connection refused")
        client = _make_test_client(monkeypatch, err, err)
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is False
        assert data["status"] == "unavailable"
        assert data["model"] is None
        assert data["model_count"] == 0
        assert data["warning"] is not None

    def test_status_no_models(self, monkeypatch):
        """Reachable but no models → status no_models."""
        tags = httpx.Response(200, json={"models": []})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["status"] == "no_models"
        assert data["model"] is None
        assert data["model_count"] == 0

    def test_status_discovery_failed(self, monkeypatch):
        """Ollama reachable but /api/tags returns 503 → discovery_failed."""
        tags = httpx.Response(503, json={"error": "service unavailable"})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["status"] == "discovery_failed"
        assert data["model"] is None
        assert data["model_count"] == 0
        assert data["warning"] is not None

    def test_status_no_credentials_in_warning(self, monkeypatch):
        """Credentials in the configured host URL must not appear in warnings."""
        tags = httpx.Response(503, json={"error": "service unavailable"})
        client = _make_test_client(monkeypatch, tags)
        # Simulate a misconfigured host with embedded credentials
        monkeypatch.setattr(ob, "_host", lambda: "http://user:pass@127.0.0.1:11434")
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        body = resp.text
        assert "user:pass" not in body

    def test_status_no_raw_metadata(self, monkeypatch):
        """Response must not contain raw model metadata."""
        tags = httpx.Response(200, json={"models": [
            {"name": "llama3:8b", "size": 4_700_000_000,
             "details": {"family": "llama", "parameter_size": "8B"},
             "digest": "abc123", "modified_at": "2025-01-01T00:00:00Z"},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        body = resp.text
        assert "digest" not in body
        assert "modified_at" not in body
        assert "parameter_size" not in body


class TestOllamaModelsEndpoint:
    """GET /api/ollama/models — FastAPI endpoint tests."""

    def test_models_ok(self, monkeypatch):
        """Reachable Ollama with local models → 200 with models list."""
        tags = httpx.Response(200, json={"models": [
            {"name": "llama3:8b", "size": 4_700_000_000,
             "details": {"family": "llama"}},
            {"name": "mistral:7b", "size": 4_100_000_000,
             "details": {"family": "mistral"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert len(data["models"]) == 2
        assert data["models"][0]["name"] == "llama3:8b"
        assert data["models"][0]["size"] == 4_700_000_000
        assert data["models"][1]["name"] == "mistral:7b"
        assert data["error"] is None

    def test_models_unavailable(self, monkeypatch):
        """Ollama unreachable → 200 with available=False."""
        err = httpx.ConnectError("connection refused")
        client = _make_test_client(monkeypatch, err, err)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is False
        assert data["models"] == []
        assert data["error"] is not None

    def test_models_discovery_failed(self, monkeypatch):
        """Ollama reachable but /api/tags returns 503 → discovery_failed."""
        tags = httpx.Response(503, json={"error": "service unavailable"})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["models"] == []
        assert data["error"] is not None

    def test_models_excludes_cloud(self, monkeypatch):
        """Cloud models are excluded from the response."""
        tags = httpx.Response(200, json={"models": [
            {"name": "llama3:8b", "size": 4_700_000_000,
             "details": {"family": "llama"}},
            {"name": "cloud-model", "size": 0,
             "details": {}, "remote_host": "https://cloud.example.com"},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        names = [m["name"] for m in data["models"]]
        assert "llama3:8b" in names
        assert "cloud-model" not in names

    def test_models_excludes_nested_remote(self, monkeypatch):
        """Models with nested remote metadata are excluded."""
        tags = httpx.Response(200, json={"models": [
            {"name": "local-model", "size": 4_700_000_000,
             "details": {"family": "llama"}},
            {"name": "remote-model", "size": 4_700_000_000,
             "details": {"family": "llama"},
             "raw": {"remote_host": "https://cloud.example.com",
                      "remote_model": "remote"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        names = [m["name"] for m in data["models"]]
        assert "local-model" in names
        assert "remote-model" not in names

    def test_models_null_models_field(self, monkeypatch):
        """Ollama returns {"models": null} → discovery_failed."""
        tags = httpx.Response(200, json={"models": None})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["models"] == []
        assert data["error"] is not None

    def test_models_missing_models_field(self, monkeypatch):
        """Ollama returns {} (no models key) → discovery_failed."""
        tags = httpx.Response(200, json={})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["models"] == []
        assert data["error"] is not None

    def test_status_null_models_field(self, monkeypatch):
        """Ollama returns {"models": null} → discovery_failed status."""
        tags = httpx.Response(200, json={"models": None})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["status"] == "discovery_failed"
        assert data["model"] is None
        assert data["model_count"] == 0
        assert data["warning"] is not None

    def test_status_missing_models_field(self, monkeypatch):
        """Ollama returns {} (no models key) → discovery_failed status."""
        tags = httpx.Response(200, json={})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["available"] is True
        assert data["status"] == "discovery_failed"
        assert data["model"] is None
        assert data["model_count"] == 0
        assert data["warning"] is not None

    def test_models_missing_name_excluded(self, monkeypatch):
        """Models with missing names are excluded."""
        tags = httpx.Response(200, json={"models": [
            {"name": "valid-model", "size": 4_700_000_000,
             "details": {"family": "llama"}},
            {"size": 4_700_000_000,
             "details": {"family": "llama"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        names = [m["name"] for m in data["models"]]
        assert "valid-model" in names
        assert len(data["models"]) == 1

    def test_models_no_raw_metadata(self, monkeypatch):
        """Response must not contain raw model metadata."""
        tags = httpx.Response(200, json={"models": [
            {"name": "llama3:8b", "size": 4_700_000_000,
             "details": {"family": "llama", "parameter_size": "8B"},
             "digest": "abc123", "modified_at": "2025-01-01T00:00:00Z"},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        body = resp.text
        assert "digest" not in body
        assert "modified_at" not in body
        assert "parameter_size" not in body
        assert "raw" not in body

    def test_models_no_credentials_in_error(self, monkeypatch):
        """Credentials in the configured host URL must not appear in errors."""
        tags = httpx.Response(503, json={"error": "service unavailable"})
        client = _make_test_client(monkeypatch, tags)
        monkeypatch.setattr(ob, "_host", lambda: "http://user:pass@127.0.0.1:11434")
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        body = resp.text
        assert "user:pass" not in body

    # ---- Deeply nested cloud model detection (endpoint level) ---------------

    def test_models_excludes_deeply_nested_remote_host(self, monkeypatch):
        """remote_host nested 3+ levels deep must be excluded."""
        tags = httpx.Response(200, json={"models": [
            {"name": "deep-cloud", "size": 4_700_000_000,
             "details": {"family": "llama",
                         "raw": {"raw": {"remote_host": "cloud.example.com"}}}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_excludes_nested_in_details(self, monkeypatch):
        """remote_host inside details dict must be excluded."""
        tags = httpx.Response(200, json={"models": [
            {"name": "nested-cloud", "size": 4_700_000_000,
             "details": {"family": "llama", "remote_host": "cloud.example.com"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_status_excludes_deeply_nested_remote_model(self, monkeypatch):
        """remote_model nested 3+ levels deep must be excluded from status."""
        tags = httpx.Response(200, json={"models": [
            {"name": "deep-cloud", "size": 4_700_000_000,
             "details": {"family": "llama",
                         "raw": {"raw": {"remote_model": "cloud-model"}}}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "no_models"

    def test_models_excludes_excessive_nesting_remote_host(self, monkeypatch):
        """remote_host at depth 10 must be rejected (fail closed)."""
        nested = {"remote_host": "cloud.example.com"}
        for _ in range(10):
            nested = {"raw": nested}
        tags = httpx.Response(200, json={"models": [
            {"name": "excessive-cloud", "size": 4_700_000_000,
             "details": {"family": "llama", "raw": nested}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_excludes_excessive_nesting_remote_model(self, monkeypatch):
        """remote_model at depth 12 must be rejected (fail closed)."""
        nested = {"remote_model": "cloud-model"}
        for _ in range(12):
            nested = {"raw": nested}
        tags = httpx.Response(200, json={"models": [
            {"name": "excessive-cloud", "size": 4_700_000_000,
             "details": {"family": "llama", "raw": nested}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_excludes_excessive_nesting_depth_25(self, monkeypatch):
        """remote_host at depth 25 must be rejected (fail closed)."""
        nested = {"remote_host": "cloud.example.com"}
        for _ in range(25):
            nested = {"raw": nested}
        tags = httpx.Response(200, json={"models": [
            {"name": "excessive-cloud", "size": 4_700_000_000,
             "details": {"family": "llama", "raw": nested}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_status_excludes_excessive_nesting_remote_host(self, monkeypatch):
        """remote_host at depth 10 must be rejected from status (fail closed)."""
        nested = {"remote_host": "cloud.example.com"}
        for _ in range(10):
            nested = {"raw": nested}
        tags = httpx.Response(200, json={"models": [
            {"name": "excessive-cloud", "size": 4_700_000_000,
             "details": {"family": "llama", "raw": nested}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "no_models"
        assert data["model"] is None
        assert data["model_count"] == 0

    def test_status_excludes_excessive_nesting_remote_model(self, monkeypatch):
        """remote_model at depth 12 must be rejected from status (fail closed)."""
        nested = {"remote_model": "cloud-model"}
        for _ in range(12):
            nested = {"raw": nested}
        tags = httpx.Response(200, json={"models": [
            {"name": "excessive-cloud", "size": 4_700_000_000,
             "details": {"family": "llama", "raw": nested}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "no_models"
        assert data["model"] is None
        assert data["model_count"] == 0

    # ---- Malformed raw metadata (endpoint level) -----------------------------

    def test_models_rejects_string_raw(self, monkeypatch):
        """A model with raw as a string must be rejected (fail closed)."""
        tags = httpx.Response(200, json={"models": [
            {"name": "bad-raw", "size": 4_700_000_000,
             "details": {"family": "llama"}, "raw": "oops"},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_status_rejects_string_raw(self, monkeypatch):
        """A model with raw as a string must not be selected as local."""
        tags = httpx.Response(200, json={"models": [
            {"name": "bad-raw", "size": 4_700_000_000,
             "details": {"family": "llama"}, "raw": "oops"},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "no_models"
        assert data["model"] is None
        assert data["model_count"] == 0

    def test_models_rejects_integer_raw(self, monkeypatch):
        """A model with raw as an integer must be rejected."""
        tags = httpx.Response(200, json={"models": [
            {"name": "bad-raw", "size": 4_700_000_000,
             "details": {"family": "llama"}, "raw": 42},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_rejects_boolean_raw(self, monkeypatch):
        """A model with raw as a boolean must be rejected."""
        tags = httpx.Response(200, json={"models": [
            {"name": "bad-raw", "size": 4_700_000_000,
             "details": {"family": "llama"}, "raw": True},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_rejects_float_raw(self, monkeypatch):
        """A model with raw as a float must be rejected."""
        tags = httpx.Response(200, json={"models": [
            {"name": "bad-raw", "size": 4_700_000_000,
             "details": {"family": "llama"}, "raw": 3.14},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_rejects_list_raw(self, monkeypatch):
        """A model with raw as a list must be rejected."""
        tags = httpx.Response(200, json={"models": [
            {"name": "bad-raw", "size": 4_700_000_000,
             "details": {"family": "llama"}, "raw": [1, 2, 3]},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_rejects_null_raw(self, monkeypatch):
        """A model with raw as null must be rejected."""
        tags = httpx.Response(200, json={"models": [
            {"name": "bad-raw", "size": 4_700_000_000,
             "details": {"family": "llama"}, "raw": None},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_rejects_nested_string_raw(self, monkeypatch):
        """A model with nested raw as a string must be rejected."""
        tags = httpx.Response(200, json={"models": [
            {"name": "bad-raw", "size": 4_700_000_000,
             "details": {"family": "llama"},
             "raw": {"raw": "oops"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_accepts_valid_dict_raw(self, monkeypatch):
        """A model with raw as a valid dict must be accepted."""
        tags = httpx.Response(200, json={"models": [
            {"name": "good-model", "size": 4_700_000_000,
             "details": {"family": "llama"},
             "raw": {"parameter_size": "8B", "quantization_level": "Q4_0"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["models"]) == 1
        assert data["models"][0]["name"] == "good-model"

    def test_models_accepts_no_raw_field(self, monkeypatch):
        """A model without a raw field must be accepted."""
        tags = httpx.Response(200, json={"models": [
            {"name": "no-raw", "size": 4_700_000_000,
             "details": {"family": "llama"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["models"]) == 1
        assert data["models"][0]["name"] == "no-raw"

    def test_models_malformed_raw_does_not_block_valid_models(self, monkeypatch):
        """Malformed raw entries must not prevent valid models from being listed."""
        tags = httpx.Response(200, json={"models": [
            {"name": "bad-raw", "size": 4_700_000_000,
             "details": {"family": "llama"}, "raw": "oops"},
            {"name": "good-model", "size": 4_700_000_000,
             "details": {"family": "llama"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        names = [m["name"] for m in data["models"]]
        assert "bad-raw" not in names
        assert "good-model" in names

    def test_status_malformed_raw_does_not_block_valid_models(self, monkeypatch):
        """Malformed raw entries must not prevent valid models from being selected."""
        tags = httpx.Response(200, json={"models": [
            {"name": "bad-raw", "size": 4_700_000_000,
             "details": {"family": "llama"}, "raw": "oops"},
            {"name": "good-model", "size": 4_700_000_000,
             "details": {"family": "llama"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model"] == "good-model"
        assert data["model_count"] == 1

    # ---- Invalid model sizes (endpoint level) --------------------------------

    def test_models_excludes_boolean_size(self, monkeypatch):
        """Boolean size must be rejected."""
        tags = httpx.Response(200, json={"models": [
            {"name": "bool-size", "size": True, "details": {"family": "llama"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_excludes_float_size(self, monkeypatch):
        """Float size must be rejected (must be integer)."""
        tags = httpx.Response(200, json={"models": [
            {"name": "float-size", "size": 4.7, "details": {"family": "llama"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_excludes_string_size(self, monkeypatch):
        """String size must be rejected."""
        tags = httpx.Response(200, json={"models": [
            {"name": "string-size", "size": "4700000000", "details": {"family": "llama"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_excludes_negative_size(self, monkeypatch):
        """Negative size must be rejected."""
        tags = httpx.Response(200, json={"models": [
            {"name": "neg-size", "size": -1, "details": {"family": "llama"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_excludes_missing_size(self, monkeypatch):
        """Missing size must be rejected."""
        tags = httpx.Response(200, json={"models": [
            {"name": "no-size", "details": {"family": "llama"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == []

    def test_models_accepts_valid_integer_size(self, monkeypatch):
        """Valid positive integer size must be accepted."""
        tags = httpx.Response(200, json={"models": [
            {"name": "valid-model", "size": 4_700_000_000, "details": {"family": "llama"}},
        ]})
        client = _make_test_client(monkeypatch, tags)
        resp = client.get("/api/ollama/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models"] == [{"name": "valid-model", "size": 4_700_000_000}]
