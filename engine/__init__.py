"""
LLM engine abstraction for Fortis Desktop.

Three implementations behind one interface:

- llama backend: real inference via llama-cpp-python on a local Qwen3.5 GGUF
  (engine/llama_engine.py). Uses create_chat_completion so the model's own
  chat template (and any reasoning tags) are handled by llama.cpp.
- stub backend: deterministic offline replies for tests/no-model demos
  (engine/stub_backend.py).
- ollama backend: real inference via a local Ollama server over its HTTP API
  (engine/ollama_backend.py).

Selection: FORTIS_LLM_BACKEND env var (llama|stub|ollama|auto). In auto mode,
llama is used when a model file is available, otherwise stub. Importing this
module never loads llama-cpp-python or any weights.
"""
from typing import AsyncIterator, List, Dict

from core.config import settings

_VALID_BACKENDS = ("auto", "llama", "stub", "ollama")

_ACTIVE_BACKEND: str = settings.llm_backend  # auto | llama | stub | ollama


def set_backend(name: str) -> None:
    """Forces a backend. Used by tests ('stub') and the desktop launcher."""
    global _ACTIVE_BACKEND
    if name not in _VALID_BACKENDS:
        raise ValueError(
            f"Unknown backend {name!r}; expected one of {', '.join(_VALID_BACKENDS)}"
        )
    _ACTIVE_BACKEND = name


def get_backend() -> str:
    return _ACTIVE_BACKEND


def _resolve() -> str:
    if _ACTIVE_BACKEND != "auto":
        if _ACTIVE_BACKEND not in ("llama", "stub", "ollama"):
            raise ValueError(
                f"Unknown backend {_ACTIVE_BACKEND!r}; expected one of "
                f"{', '.join(_VALID_BACKENDS)}"
            )
        return _ACTIVE_BACKEND
    try:
        from engine.llama_engine import current_model_path
        if current_model_path():
            return "llama"
    except Exception:
        pass
    return "stub"


async def chat(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    json_mode: bool = False,
    max_tokens: int | None = None,
) -> str:
    backend = _resolve()
    if backend == "llama":
        from engine.llama_engine import chat as llama_chat
        return await llama_chat(messages, temperature=temperature, json_mode=json_mode, max_tokens=max_tokens)
    if backend == "ollama":
        from engine.ollama_backend import chat as ollama_chat
        return await ollama_chat(messages, temperature=temperature, json_mode=json_mode, max_tokens=max_tokens)
    from engine.stub_backend import chat as stub_chat
    return await stub_chat(messages, temperature=temperature, json_mode=json_mode, max_tokens=max_tokens)


async def chat_stream(
    messages: List[Dict[str, str]], temperature: float = 0.2
) -> AsyncIterator[str]:
    backend = _resolve()
    if backend == "llama":
        from engine.llama_engine import chat_stream as llama_stream
        async for token in llama_stream(messages, temperature):
            yield token
        return
    if backend == "ollama":
        from engine.ollama_backend import chat_stream as ollama_stream
        async for token in ollama_stream(messages, temperature):
            yield token
        return
    from engine.stub_backend import chat_stream as stub_stream
    async for token in stub_stream(messages, temperature):
        yield token


async def check_model_available():
    """Returns None if OK, otherwise a human-readable warning string."""
    backend = _resolve()
    if backend == "stub":
        return "Using built-in stub responses (no model loaded). Reports will be placeholder data."
    if backend == "ollama":
        from engine.ollama_backend import model_status
        return await model_status()
    from engine.llama_engine import model_status
    return model_status()
