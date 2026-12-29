"""
Ollama inference backend for Fortis.

Talks to a locally-running Ollama server over its HTTP API (default
http://127.0.0.1:11434). Mirrors the contract of engine/llama_engine.py and
engine/stub_backend.py so it can slot into the engine dispatch unchanged:

    async chat(messages, temperature, json_mode, max_tokens) -> str
    async chat_stream(messages, temperature) -> AsyncIterator[str]
    model_status() -> Optional[str]

Ollama handles GPU offload internally from the driver, so no CUDA DLL
registration or n_gpu_layers sizing is needed here. Inference is local-only:
the host is restricted to loopback addresses to prevent cloud/external
endpoints, and no model name is hardcoded — the model is taken from
FORTIS_OLLAMA_MODEL (preferred) or OLLAMA_MODEL, or auto-discovered from
the locally pulled set.

Uses httpx (async) for both the non-streaming and streaming paths. Ollama's
streaming endpoint emits newline-delimited JSON (one JSON object per line),
not SSE, so the stream is parsed line-by-line.
"""
import asyncio
import ipaddress
import json
import logging
import os
import re
from typing import AsyncIterator, Dict, List, Optional

import httpx

from core.config import settings

logger = logging.getLogger(__name__)

# ---- Configuration (centralised in core.config; no hardcoded host/model) --

# Connect timeout is short (the server is local); read timeout is generous
# because the first generation after a model load can be slow.
_CONNECT_TIMEOUT = float(os.getenv("OLLAMA_CONNECT_TIMEOUT", "5"))
_READ_TIMEOUT = float(os.getenv("OLLAMA_READ_TIMEOUT", "300"))
# is_available() uses a tight timeout so a missing server fails fast.
_AVAIL_TIMEOUT = float(os.getenv("OLLAMA_AVAIL_TIMEOUT", "3"))

# Default output budget when the caller does not specify max_tokens.
_DEFAULT_MAX_TOKENS = 2048
_JSON_MAX_TOKENS = 3072


def _host() -> str:
    """Ollama base URL from centralised settings. Defaults to loopback.

    Normalises bare host:port values (e.g. "127.0.0.1:11434") by adding the
    http:// scheme so users who set the value without a scheme still work.
    """
    raw = settings.ollama_host.strip().rstrip("/")
    if not raw:
        raw = "http://127.0.0.1:11434"
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", raw):
        raw = "http://" + raw
    return raw


def _safe_host() -> str:
    """Host for user-facing messages: strips credentials and query strings.

    A misconfigured OLLAMA_HOST may embed credentials (e.g.
    http://user:pass@127.0.0.1:11434).  This helper returns only the
    scheme, host and port so no secret material leaks into API responses.
    """
    try:
        from urllib.parse import urlparse
        p = urlparse(_host())
        netloc = p.hostname or "127.0.0.1"
        if p.port:
            netloc += f":{p.port}"
        return f"{p.scheme or 'http'}://{netloc}"
    except Exception:
        return "http://127.0.0.1:11434"


def _model() -> Optional[str]:
    """Requested model name from centralised settings, or None to
    auto-discover a locally pulled one."""
    return settings.ollama_model or None


def _timeout() -> httpx.Timeout:
    return httpx.Timeout(_READ_TIMEOUT, connect=_CONNECT_TIMEOUT)


def _client_kwargs() -> Dict[str, object]:
    """Shared AsyncClient settings: local-only, no proxy, no redirects.

    ``trust_env=False`` prevents httpx from honouring HTTP_PROXY / HTTPS_PROXY
    / NO_PROXY environment variables, so a local request can never be routed
    through an external proxy. ``follow_redirects=False`` stops a local server
    from bouncing the request to a remote host.
    """
    return {
        "timeout": _timeout(),
        "trust_env": False,
        "follow_redirects": False,
    }


# ---- Local-only guard ----------------------------------------------------

def _assert_local_host(url: str) -> None:
    """Rejects non-loopback endpoints so inference can never leave the machine.

    Raises ValueError for anything that is not a loopback (127.0.0.0/8,
    ::1) or localhost address. This is a hard guard, not a hint: a misconfigured
    OLLAMA_HOST pointing at a cloud endpoint will fail loudly rather than
    silently send data off-machine.
    """
    try:
        from urllib.parse import urlparse
        host = urlparse(url).hostname or ""
    except Exception:
        raise ValueError(f"Ollama host is not a valid URL: {url!r}")
    if host in ("localhost",):
        return
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        raise ValueError(
            f"Ollama host {host!r} is not a loopback address; only local "
            "inference is supported (use 127.0.0.1 or localhost)."
        )
    if not ip.is_loopback:
        raise ValueError(
            f"Ollama host {host!r} is not a loopback address; only local "
            "inference is supported (use 127.0.0.1 or localhost)."
        )


# ---- Text cleanup (parity with llama_engine._clean / _extract_json_text) --

def _clean(text: str) -> str:
    """Strips reasoning fences if a model emits them despite chat templating."""
    # Build the closing fence marker without writing it literally, so the
    # source file itself never contains a raw fence that could be misread.
    close_fence = "<" + "/think>"
    if close_fence in text:
        text = text.split(close_fence)[-1]
    if text.strip().startswith("<" + "think>") and close_fence in text:
        text = text.split(close_fence, 1)[1]
    return text.strip()


def _extract_json_text(raw: str) -> str:
    """Returns the JSON object substring from a model response, tolerating
    markdown fences and surrounding prose. Falls back to the raw text."""
    text = raw.strip()
    if text.startswith("```"):
        lines = [l for l in text.splitlines() if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start:end + 1]
    return text


# ---- Availability / discovery -------------------------------------------

async def is_available() -> bool:
    """True when a local Ollama server answers /api/version within the
    availability timeout. Never raises."""
    try:
        _assert_local_host(_host())
    except ValueError:
        return False
    try:
        async with httpx.AsyncClient(
            timeout=_AVAIL_TIMEOUT, trust_env=False, follow_redirects=False
        ) as client:
            r = await client.get(f"{_host()}/api/version")
            return r.status_code == 200
    except Exception:
        return False


async def list_models() -> List[Dict[str, object]]:
    """Locally pulled models via GET /api/tags.

    Returns a list of dicts with at least {"name": str, "size": int,
    "details": dict}. Returns [] when the server is unreachable or has no
    models. Never raises.

    For callers that need to distinguish "no models" from "discovery
    failed", use :func:`list_models_detailed` instead.
    """
    models, _ = await list_models_detailed()
    return models


async def list_models_detailed() -> tuple:
    """Like :func:`list_models` but returns ``(models, error)``.

    ``error`` is ``None`` on success (including a legitimately empty model
    list) and a human-readable string when the /api/tags request failed
    (HTTP error, malformed JSON, or connection failure).  This lets callers
    distinguish "Ollama is running but has no models" from "model discovery
    failed" without breaking the existing ``list_models()`` contract.
    """
    try:
        _assert_local_host(_host())
    except ValueError:
        return [], "Ollama host is not a valid loopback address."
    try:
        async with httpx.AsyncClient(**_client_kwargs()) as client:
            r = await client.get(f"{_host()}/api/tags")
            r.raise_for_status()
            data = r.json()
    except Exception:
        return [], "Model discovery failed: Ollama /api/tags request failed."
    # Validate the response structure: "models" must be a list.
    if not isinstance(data, dict):
        return [], "Model discovery failed: unexpected response format."
    if "models" not in data:
        return [], "Model discovery failed: 'models' field is missing."
    models_raw = data["models"]
    if models_raw is None:
        return [], "Model discovery failed: 'models' field is null."
    if not isinstance(models_raw, list):
        return [], "Model discovery failed: 'models' field is not a list."
    out: List[Dict[str, object]] = []
    for m in models_raw:
        if not isinstance(m, dict):
            continue  # skip malformed entries
        name = m.get("name")
        if not isinstance(name, str) or not name.strip():
            continue  # skip entries without a valid name
        # Validate size: must be a positive integer (not bool, float, string).
        size = m.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            size = 0  # invalid size → will be filtered by _is_cloud_model
        details = m.get("details")
        if not isinstance(details, dict):
            details = {}
        out.append({
            "name": name,
            "size": size,
            "details": details,
            # Preserve the full raw entry so callers can inspect metadata
            # (e.g. to detect cloud-backed models) without re-fetching.
            "raw": m,
        })
    return out, None


def _find_remote_indicators(obj: object, depth: int = 0) -> bool:
    """Recursively searches a nested structure for ``remote_host`` or
    ``remote_model`` keys with non-empty values.

    Limits recursion depth to 10 to prevent excessive nesting from causing
    stack overflow or denial-of-service. Returns True when a remote
    indicator is found at any depth, or when the depth limit is exceeded
    (fail closed: metadata that cannot be safely validated is treated as
    potentially remote).
    """
    if depth > 10:
        # Fail closed: if we cannot fully validate the structure, treat it
        # as potentially remote rather than allowing it through.
        return True
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in ("remote_host", "remote_model"):
                if value:  # non-empty string, number, etc.
                    return True
            if isinstance(value, (dict, list)):
                if _find_remote_indicators(value, depth + 1):
                    return True
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                if _find_remote_indicators(item, depth + 1):
                    return True
    return False


def _has_invalid_raw(obj: object, depth: int = 0) -> bool:
    """Recursively checks whether any ``raw`` field in the structure is not
    a dict. Returns True when a malformed ``raw`` field is found (fail closed).

    A legitimate local model either has no ``raw`` field or has ``raw`` as a
    dict. Strings, integers, booleans, floats, lists, and null values for
    ``raw`` are all rejected.
    """
    if depth > 10:
        return True  # fail closed
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "raw" and not isinstance(value, dict):
                return True
            if isinstance(value, (dict, list)):
                if _has_invalid_raw(value, depth + 1):
                    return True
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                if _has_invalid_raw(item, depth + 1):
                    return True
    return False


def _is_cloud_model(entry: Dict[str, object]) -> bool:
    """True when a /api/tags entry is cloud-backed / remote rather than a
    locally pulled model.

    Ollama exposes explicit remote indicators on the model entry:
      * ``remote_host`` — the upstream host serving the model,
      * ``remote_model`` — the upstream model identifier.
    When either is present and non-empty the model is remote and must be
    rejected.

    ``list_models()`` stores the full server entry under the ``"raw"`` key,
    so the remote indicators may live there rather than at the top level.
    Some Ollama versions nest the indicators even deeper (e.g.
    ``raw.raw.remote_host``). This implementation recursively searches the
    entire entry structure (up to depth 10) for remote indicators, so any
    nesting level is covered.

    Malformed ``raw`` fields (strings, integers, booleans, floats, lists,
    null) are also rejected: metadata that cannot be safely validated is
    treated as potentially remote (fail closed).

    As a secondary signal, locally pulled models carry a positive integer
    ``size`` and a non-empty ``details`` dict. If locality cannot be
    established from either signal, fail safe and treat the model as remote.
    """
    # Recursively search for remote indicators at any nesting depth.
    if _find_remote_indicators(entry):
        return True
    # Reject entries with malformed raw fields (fail closed).
    if _has_invalid_raw(entry):
        return True
    # Secondary: local models have a positive integer size and details.
    size = entry.get("size")
    # Reject booleans (bool is a subclass of int in Python).
    if isinstance(size, bool):
        return True
    if not isinstance(size, int) or size <= 0:
        return True
    details = entry.get("details")
    if not isinstance(details, dict) or not details:
        return True
    return False


def _resolve_model_name(models: List[Dict[str, object]]) -> Optional[str]:
    """Picks the model to use: OLLAMA_MODEL if set, else the first locally
    pulled (non-cloud) model. No hardcoded names.

    An explicitly selected model is validated against the available local set
    and must not be cloud-backed. Auto-discovery only considers local models.
    Returns None when no usable local model exists.
    """
    explicit = _model()
    if explicit:
        # Validate the explicit choice: it must exist locally and not be cloud.
        for m in models:
            if m.get("name") == explicit:
                if _is_cloud_model(m):
                    raise RuntimeError(
                        f"Model {explicit!r} appears to be a cloud-backed "
                        "model. Only locally pulled models are supported."
                    )
                return explicit
        raise RuntimeError(
            f"Model {explicit!r} is not among the locally pulled models. "
            "Pull it locally (e.g. `ollama pull " + explicit + "`) or unset "
            "FORTIS_OLLAMA_MODEL / OLLAMA_MODEL to auto-discover."
        )
    # Auto-discovery: first local (non-cloud) model.
    for m in models:
        if not _is_cloud_model(m):
            return m.get("name")
    return None


async def _ensure_model() -> str:
    """Returns a usable model name, raising a meaningful error when none is
    available. Used by chat/chat_stream so a missing model is a loud failure,
    not a silent placeholder."""
    if not await is_available():
        raise RuntimeError(
            "Ollama is not reachable. Start the local Ollama server "
            f"(expected at {_host()}) and retry."
        )
    models = await list_models()
    name = _resolve_model_name(models)
    if name is None:
        raise RuntimeError(
            "No locally pulled Ollama model is available. Pull a model locally "
            "(e.g. `ollama pull <model>`) or set FORTIS_OLLAMA_MODEL / OLLAMA_MODEL "
            "to a pulled name."
        )
    return name


# ---- Core inference ------------------------------------------------------

def _build_payload(
    messages: List[Dict[str, str]],
    temperature: float,
    json_mode: bool,
    max_tokens: Optional[int],
    model: str,
    stream: bool,
) -> Dict[str, object]:
    limit = max_tokens if max_tokens is not None else (_JSON_MAX_TOKENS if json_mode else _DEFAULT_MAX_TOKENS)
    payload: Dict[str, object] = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "options": {
            "temperature": temperature,
            "num_predict": limit,
        },
    }
    if json_mode:
        payload["format"] = "json"
    return payload


async def chat(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    json_mode: bool = False,
    max_tokens: Optional[int] = None,
) -> str:
    """Non-streaming completion. Returns the model's content string.

    Raises RuntimeError with a meaningful message when Ollama is unreachable,
    no model is pulled, or the request fails — never a placeholder.
    """
    model = await _ensure_model()
    payload = _build_payload(messages, temperature, json_mode, max_tokens, model, stream=False)
    try:
        async with httpx.AsyncClient(**_client_kwargs()) as client:
            r = await client.post(f"{_host()}/api/chat", json=payload)
            r.raise_for_status()
            data = r.json()
    except httpx.HTTPStatusError as e:
        body = await _error_body(e)
        raise RuntimeError(f"Ollama request failed ({e.response.status_code}): {body}") from e
    except httpx.HTTPError as e:
        raise RuntimeError(f"Ollama request failed: {e}") from e

    content = data.get("message", {}).get("content", "") or ""
    content = _clean(content)
    if json_mode:
        content = _extract_json_text(content)
    if not content.strip():
        raise RuntimeError(
            "Ollama returned an empty response. The model may have "
            "failed to generate output."
        )
    return content


async def _error_body(e: httpx.HTTPStatusError) -> str:
    """Safely extracts a short error body from an HTTPStatusError.

    For streamed responses the body may not have been read yet; accessing
    ``.text`` on an unread stream raises ``httpx.ResponseNotRead``. Read it
    explicitly when possible, and fall back to an empty string otherwise.

    Compatible with httpx >= 0.24 (uses ``is_stream_consumed`` which exists
    across versions; avoids ``is_streaming`` which is not present in 0.29).
    """
    resp = e.response
    if resp is None:
        return ""
    try:
        if resp.is_stream_consumed:
            return resp.text[:300]
        # Streamed but unread: read it now while the stream is still open.
        await resp.aread()
        return resp.text[:300]
    except Exception:
        return ""


async def chat_stream(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
) -> AsyncIterator[str]:
    """Streaming completion. Yields content deltas as they arrive.

    Ollama's /api/chat with stream=true emits newline-delimited JSON objects,
    each with a "message" field whose "content" is the delta. The final object
    has "done": true.

    Raises RuntimeError when:
      * the connection or server fails,
      * a line is not valid JSON (malformed stream),
      * the stream ends without a "done": true terminator (interrupted).
    """
    model = await _ensure_model()
    payload = _build_payload(messages, temperature, json_mode=False, max_tokens=None, model=model, stream=True)
    saw_done = False
    yielded_any = False
    try:
        async with httpx.AsyncClient(**_client_kwargs()) as client:
            async with client.stream("POST", f"{_host()}/api/chat", json=payload) as resp:
                # Handle HTTP errors inside the streaming context so the
                # response body can be read before the stream is closed.
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                    raise RuntimeError(
                        f"Ollama stream failed ({resp.status_code}): {body}"
                    )
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        raise RuntimeError(
                            f"Ollama stream contained a malformed JSON line: {line[:200]!r}"
                        )
                    if obj.get("error"):
                        raise RuntimeError(f"Ollama stream error: {obj['error']}")
                    # Validate the done marker type before yielding content so
                    # a malformed chunk cannot leak partial output.
                    if "done" in obj and not isinstance(obj["done"], bool):
                        raise RuntimeError(
                            f"Ollama stream returned an invalid 'done' value: "
                            f"{obj['done']!r} (expected boolean true/false)."
                        )
                    content = obj.get("message", {}).get("content", "") or ""
                    if content:
                        if content.strip():
                            yielded_any = True
                        yield content
                    if obj.get("done") is True:
                        saw_done = True
                        break
    except httpx.HTTPError as e:
        raise RuntimeError(f"Ollama stream failed: {e}") from e
    if not saw_done:
        raise RuntimeError(
            "Ollama stream ended without a completion marker (done: true). "
            "The response was interrupted or the server closed the stream early."
        )
    if not yielded_any:
        raise RuntimeError(
            "Ollama returned an empty response. The model may have "
            "failed to generate output."
        )


# ---- Status (parity with llama_engine.model_status) ----------------------

async def model_status() -> Optional[str]:
    """None when Ollama is reachable and a usable local model is available;
    otherwise a human-readable warning. Async because it performs a local
    HTTP probe.

    An explicitly selected OLLAMA_MODEL that is missing or cloud-backed is
    reported as a warning rather than silently treated as available.
    """
    if not await is_available():
        return (
            "Ollama is not reachable. Start the local Ollama server "
            f"(expected at {_safe_host()}) to use the Ollama backend."
        )
    models, discovery_error = await list_models_detailed()
    if discovery_error is not None:
        return discovery_error
    if not models:
        return (
            "Ollama is running but no model is pulled. Run `ollama pull <model>` "
            "or set FORTIS_OLLAMA_MODEL / OLLAMA_MODEL to a locally available model."
        )
    try:
        _resolve_model_name(models)
    except RuntimeError as e:
        return str(e)
    return None


# ---- API surface (server endpoints) --------------------------------------

async def get_status() -> Dict[str, object]:
    """Structured Ollama status for the /api/ollama/status endpoint.

    Reuses is_available() and list_models_detailed() so the loopback guard,
    proxy safeguards and cloud-model detection are applied exactly as in the
    inference path. Returns a dict with:
      * ``available`` — bool, whether Ollama answered the availability probe,
      * ``status`` — one of "ok", "unavailable", "no_models", "discovery_failed",
      * ``model`` — the resolved model name (or None),
      * ``model_count`` — number of locally usable models,
      * ``warning`` — human-readable warning or None.

    Never raises; all failure modes are reported in the dict.
    """
    if not await is_available():
        return {
            "available": False,
            "status": "unavailable",
            "model": None,
            "model_count": 0,
            "warning": (
                "Ollama is not reachable. Start the local Ollama server "
                f"(expected at {_safe_host()}) to use the Ollama backend."
            ),
        }
    models, discovery_error = await list_models_detailed()
    if discovery_error is not None:
        return {
            "available": True,
            "status": "discovery_failed",
            "model": None,
            "model_count": 0,
            "warning": discovery_error,
        }
    if not models:
        return {
            "available": True,
            "status": "no_models",
            "model": None,
            "model_count": 0,
            "warning": (
                "Ollama is running but no model is pulled. Run `ollama pull <model>` "
                "or set FORTIS_OLLAMA_MODEL / OLLAMA_MODEL to a locally available model."
            ),
        }
    local_models = [m for m in models if not _is_cloud_model(m)]
    if not local_models:
        return {
            "available": True,
            "status": "no_models",
            "model": None,
            "model_count": 0,
            "warning": (
                "Ollama is running but no locally usable model is available. "
                "Pull a model locally (e.g. `ollama pull <model>`)."
            ),
        }
    try:
        resolved = _resolve_model_name(models)
    except RuntimeError as e:
        return {
            "available": True,
            "status": "discovery_failed",
            "model": None,
            "model_count": len(local_models),
            "warning": str(e),
        }
    return {
        "available": True,
        "status": "ok",
        "model": resolved,
        "model_count": len(local_models),
        "warning": None,
    }


async def get_local_models() -> Dict[str, object]:
    """Locally usable Ollama models for the /api/ollama/models endpoint.

    Reuses is_available() and list_models_detailed() so the loopback guard,
    proxy safeguards and cloud-model detection are applied exactly as in the
    inference path. Only ``name`` and ``size`` are exposed — raw metadata
    and sensitive configuration are never returned.

    Returns a dict with:
      * ``available`` — bool, whether Ollama answered the availability probe,
      * ``models`` — list of ``{"name": str, "size": int}`` (empty on failure),
      * ``error`` — human-readable error or None.

    Never raises; all failure modes are reported in the dict.
    """
    if not await is_available():
        return {
            "available": False,
            "models": [],
            "error": (
                "Ollama is not reachable. Start the local Ollama server "
                f"(expected at {_safe_host()}) to use the Ollama backend."
            ),
        }
    models, discovery_error = await list_models_detailed()
    if discovery_error is not None:
        return {
            "available": True,
            "models": [],
            "error": discovery_error,
        }
    local_models = [
        {"name": m["name"], "size": m["size"]}
        for m in models
        if not _is_cloud_model(m)
    ]
    return {
        "available": True,
        "models": local_models,
        "error": None,
    }
