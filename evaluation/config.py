"""Frozen, strict evaluation settings for Phase 5b."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

BaselineId = Literal["A", "B", "C"]
Split = Literal["development", "held_out"]

# Baseline A references the pinned baseline commit.
BASELINE_COMMIT = {"A": "d1ecd38"}

DEFAULT_REPETITIONS: dict[Split, int] = {"development": 1, "held_out": 3}

METRIC_NAMES = (
    "precision",
    "recall",
    "f1",
    "citation_correctness",
    "response_latency",
    "response_success_rate",
)
SUPPLEMENTARY_METRIC_NAMES = ("citation_coverage",)


class _StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


LOOPBACK_HOSTS = ("127.0.0.1", "localhost")
REFERENCE_MODEL = "qwen3:4b-instruct-2507-q4_K_M"


class OllamaSettings(_StrictModel):
    """Fixed local Ollama loopback endpoint for the pinned model."""

    base_url: str = "http://127.0.0.1:11434"
    model: str = REFERENCE_MODEL
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, gt=0)
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    seed: int = Field(default=1337, ge=0)

    @field_validator("base_url")
    @classmethod
    def _loopback_only(cls, value: str) -> str:
        try:
            from urllib.parse import urlsplit

            host = urlsplit(value).hostname or ""
        except ValueError as exc:
            raise ValueError(f"invalid base_url: {value!r}") from exc
        if host not in LOOPBACK_HOSTS:
            raise ValueError(
                f"base_url must be a loopback endpoint (host in {LOOPBACK_HOSTS}), got {host!r}"
            )
        return value

    @field_validator("model")
    @classmethod
    def _reference_model(cls, value: str) -> str:
        if value != REFERENCE_MODEL:
            raise ValueError(f"model must be the reference model {REFERENCE_MODEL!r}, got {value!r}")
        return value


class RepetitionSettings(_StrictModel):
    development: int = Field(default=1, gt=0, strict=True)
    held_out: int = Field(default=3, gt=0, strict=True)


class EvaluationSettings(_StrictModel):
    """Top-level frozen settings; unknown keys are rejected."""

    version: str = "5b"
    baseline: BaselineId = "A"
    baselines: tuple[BaselineId, ...] = ("A", "B", "C")
    ollama: OllamaSettings = OllamaSettings()
    repetitions: RepetitionSettings = RepetitionSettings()
    metrics: tuple[str, ...] = METRIC_NAMES
    supplementary_metrics: tuple[str, ...] = SUPPLEMENTARY_METRIC_NAMES

    @field_validator("baseline")
    @classmethod
    def _baseline_known(cls, value: BaselineId) -> BaselineId:
        if value not in cls.model_fields["baselines"].default:  # type: ignore[union-attr]
            raise ValueError(f"unknown baseline: {value}")
        return value

    @field_validator("metrics")
    @classmethod
    def _metrics_known(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        allowed = set(METRIC_NAMES)
        unknown = [name for name in value if name not in allowed]
        if unknown:
            raise ValueError(f"unknown metrics: {unknown}")
        return value


def build_settings(
    *,
    baseline: BaselineId | None = None,
    repetitions: dict[str, int] | None = None,
) -> EvaluationSettings:
    """Build settings with strict positive-integer repetition overrides."""
    kwargs: dict = {}
    if baseline is not None:
        kwargs["baseline"] = baseline
    if repetitions is not None:
        unknown = set(repetitions) - set(DEFAULT_REPETITIONS)
        if unknown:
            raise ValueError(f"unknown repetition keys: {sorted(unknown)}")
        rep = {}
        for split, default in DEFAULT_REPETITIONS.items():
            value = repetitions.get(split, default)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"repetitions[{split!r}] must be a positive int, got {value!r}")
            rep[split] = value
        kwargs["repetitions"] = rep
    return EvaluationSettings(**kwargs)
