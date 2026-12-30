"""Strict, versioned dataset loading for Phase 5b (offline, stdlib + dataclasses)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATASET_VERSION = "5b"

CATEGORIES = (
    "authentication_anomalies",
    "endpoint_security",
    "network_security",
    "cloud_iam",
    "benign_activity",
    "incomplete_or_ambiguous_evidence",
)

# Exact per-category quotas: (development, held_out)
DEFAULT_QUOTAS: dict[str, tuple[int, int]] = {
    "authentication_anomalies": (2, 3),
    "endpoint_security": (2, 3),
    "network_security": (2, 3),
    "cloud_iam": (2, 3),
    "benign_activity": (1, 4),
    "incomplete_or_ambiguous_evidence": (1, 4),
}

EXPECTED_ACTION = ("abstain", "benign", "investigate", "escalate")


class DatasetError(ValueError):
    """Raised for any dataset validation failure."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise DatasetError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _read_json(path: Path) -> Any:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"cannot read {path}: {exc}") from exc
    try:
        return json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise DatasetError(f"invalid JSON in {path}: {exc}") from exc


def _non_blank(value: Any, field: str, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{context}: {field} must be a non-blank string")
    return value.strip()


def _exact_keys(record: dict[str, Any], allowed: set[str], required: set[str], context: str) -> None:
    unknown = set(record) - allowed
    if unknown:
        raise DatasetError(f"{context}: unknown keys: {sorted(unknown)}")
    missing = required - set(record)
    if missing:
        raise DatasetError(f"{context}: missing keys: {sorted(missing)}")


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


@dataclass(frozen=True)
class Evidence:
    id: str
    text: str


@dataclass(frozen=True)
class Finding:
    id: str
    canonical_text: str
    accepted_aliases: tuple[str, ...]
    supporting_evidence_ids: tuple[str, ...]
    citation_required: bool
    manual_review: bool


@dataclass(frozen=True)
class PublicCase:
    """Only question and evidence are exposed to future inference."""

    id: str
    category: str
    split: str
    question: str
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class GroundTruth:
    case_id: str
    expected_action: str
    justification: str
    findings: tuple[Finding, ...]


@dataclass(frozen=True)
class Dataset:
    version: str
    cases: tuple[PublicCase, ...]
    truths: tuple[GroundTruth, ...]
    fingerprint: str

    def public_case(self, case_id: str) -> PublicCase:
        for case in self.cases:
            if case.id == case_id:
                return case
        raise DatasetError(f"no case with id {case_id!r}")

    def truth(self, case_id: str) -> GroundTruth:
        for truth in self.truths:
            if truth.case_id == case_id:
                return truth
        raise DatasetError(f"no truth with case id {case_id!r}")


def _parse_evidence(record: dict[str, Any], context: str) -> tuple[Evidence, ...]:
    items = record.get("evidence")
    if not isinstance(items, list):
        raise DatasetError(f"{context}: evidence must be a list")
    seen_ids: set[str] = set()
    out: list[Evidence] = []
    for i, item in enumerate(items):
        c = f"{context}: evidence[{i}]"
        if not isinstance(item, dict):
            raise DatasetError(f"{c}: must be an object")
        _exact_keys(item, {"id", "text"}, {"id", "text"}, c)
        eid = _non_blank(item["id"], "id", c)
        text = _non_blank(item["text"], "text", c)
        if eid in seen_ids:
            raise DatasetError(f"{c}: duplicate evidence id {eid!r}")
        seen_ids.add(eid)
        out.append(Evidence(id=eid, text=text))
    return tuple(out)


def _parse_findings(record: dict[str, Any], context: str, evidence_ids: set[str]) -> tuple[Finding, ...]:
    items = record.get("findings")
    if not isinstance(items, list):
        raise DatasetError(f"{context}: findings must be a list")
    seen_ids: set[str] = set()
    seen_aliases: dict[str, str] = {}
    out: list[Finding] = []
    for i, item in enumerate(items):
        c = f"{context}: findings[{i}]"
        if not isinstance(item, dict):
            raise DatasetError(f"{c}: must be an object")
        _exact_keys(
            item,
            {"id", "canonical_text", "accepted_aliases", "supporting_evidence_ids",
             "citation_required", "manual_review"},
            {"id", "canonical_text", "accepted_aliases", "supporting_evidence_ids",
             "citation_required", "manual_review"},
            c,
        )
        fid = _non_blank(item["id"], "id", c)
        if fid in seen_ids:
            raise DatasetError(f"{c}: duplicate finding id {fid!r}")
        seen_ids.add(fid)
        canonical = _non_blank(item["canonical_text"], "canonical_text", c)
        aliases = item["accepted_aliases"]
        if not isinstance(aliases, list) or any(
            not isinstance(a, str) or not a.strip() for a in aliases
        ):
            raise DatasetError(f"{c}: accepted_aliases must be a list of non-blank strings")
        refs = item["supporting_evidence_ids"]
        if not isinstance(refs, list) or any(not isinstance(r, str) or not r.strip() for r in refs):
            raise DatasetError(f"{c}: supporting_evidence_ids must be a list of non-blank strings")
        for ref in refs:
            if ref not in evidence_ids:
                raise DatasetError(f"{c}: invalid evidence ref {ref!r}")
        if not isinstance(item["citation_required"], bool):
            raise DatasetError(f"{c}: citation_required must be a bool")
        if not isinstance(item["manual_review"], bool):
            raise DatasetError(f"{c}: manual_review must be a bool")
        for alias in aliases:
            norm = _normalize(alias)
            if norm in seen_aliases:
                raise DatasetError(
                    f"{c}: normalized alias {alias!r} collides with finding {seen_aliases[norm]!r}"
                )
            seen_aliases[norm] = fid
        out.append(
            Finding(
                id=fid,
                canonical_text=canonical,
                accepted_aliases=tuple(a.strip() for a in aliases),
                supporting_evidence_ids=tuple(r.strip() for r in refs),
                citation_required=item["citation_required"],
                manual_review=item["manual_review"],
            )
        )
    return tuple(out)


def _parse_input_record(
    record: dict[str, Any], index: int, seen_ids: set[str]
) -> PublicCase:
    context = f"inputs[{index}]"
    if not isinstance(record, dict):
        raise DatasetError(f"{context}: must be an object")
    _exact_keys(
        record,
        {"id", "category", "split", "question", "evidence"},
        {"id", "category", "split", "question", "evidence"},
        context,
    )
    cid = _non_blank(record["id"], "id", context)
    if cid in seen_ids:
        raise DatasetError(f"{context}: duplicate case id {cid!r}")
    seen_ids.add(cid)
    category = _non_blank(record["category"], "category", context)
    if category not in CATEGORIES:
        raise DatasetError(f"{context}: unknown category {category!r}")
    split = _non_blank(record["split"], "split", context)
    if split not in ("development", "held_out"):
        raise DatasetError(f"{context}: unknown split {split!r}")
    question = _non_blank(record["question"], "question", context)
    evidence = _parse_evidence(record, context)
    return PublicCase(id=cid, category=category, split=split, question=question, evidence=evidence)


def _parse_truth_record(
    record: dict[str, Any],
    index: int,
    evidence_by_case: dict[str, set[str]],
    seen_case_ids: set[str],
) -> GroundTruth:
    context = f"truths[{index}]"
    if not isinstance(record, dict):
        raise DatasetError(f"{context}: must be an object")
    _exact_keys(
        record,
        {"case_id", "expected_action", "justification", "findings"},
        {"case_id", "expected_action", "justification", "findings"},
        context,
    )
    case_id = _non_blank(record["case_id"], "case_id", context)
    if case_id in seen_case_ids:
        raise DatasetError(f"{context}: duplicate ground truth id {case_id!r}")
    seen_case_ids.add(case_id)
    action = _non_blank(record["expected_action"], "expected_action", context)
    if action not in EXPECTED_ACTION:
        raise DatasetError(f"{context}: expected_action must be one of {EXPECTED_ACTION}")
    justification = _non_blank(record["justification"], "justification", context)
    if case_id not in evidence_by_case:
        raise DatasetError(f"{context}: case_id {case_id!r} has no matching input record")
    findings = _parse_findings(record, context, evidence_by_case[case_id])
    return GroundTruth(case_id=case_id, expected_action=action, justification=justification, findings=findings)


def _fingerprint(version: str, cases: tuple[PublicCase, ...], truths: tuple[GroundTruth, ...]) -> str:
    payload = {
        "version": version,
        "cases": [
            {
                "id": c.id,
                "category": c.category,
                "split": c.split,
                "question": c.question,
                "evidence": [{"id": e.id, "text": e.text} for e in c.evidence],
            }
            for c in cases
        ],
        "truths": [
            {
                "case_id": t.case_id,
                "expected_action": t.expected_action,
                "justification": t.justification,
                "findings": [
                    {
                        "id": f.id,
                        "canonical_text": f.canonical_text,
                        "accepted_aliases": list(f.accepted_aliases),
                        "supporting_evidence_ids": list(f.supporting_evidence_ids),
                        "citation_required": f.citation_required,
                        "manual_review": f.manual_review,
                    }
                    for f in t.findings
                ],
            }
            for t in truths
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_dataset(
    inputs_path: str | Path,
    truths_path: str | Path,
    *,
    strict: bool = True,
    include_held_out: bool = True,
    quotas: dict[str, tuple[int, int]] | None = None,
    development_inputs_path: str | Path | None = None,
    development_truths_path: str | Path | None = None,
) -> Dataset:
    """Load and validate versioned inputs + ground truth files.

    strict (default True) enforces exact quotas, id matching and cross-split
    duplicate-evidence checks. include_held_out=False validates the development
    split alone. When development_inputs_path / development_truths_path are
    supplied, only those files are read and held-out files are never accessed.
    Otherwise held-out records are filtered out before any validation.
    """
    if not include_held_out and (development_inputs_path is not None or development_truths_path is not None):
        if development_inputs_path is None or development_truths_path is None:
            raise DatasetError(
                "both development_inputs_path and development_truths_path are required "
                "for physical file isolation"
            )
        inputs = _read_json(Path(development_inputs_path))
        truths = _read_json(Path(development_truths_path))
        if not isinstance(inputs, list):
            raise DatasetError("development inputs file must contain a JSON list of records")
        if not isinstance(truths, list):
            raise DatasetError("development truths file must contain a JSON list of records")
        # Verify every record is development split.
        for i, r in enumerate(inputs):
            if not isinstance(r, dict) or r.get("split") != "development":
                raise DatasetError(
                    f"development inputs[{i}]: split must be 'development', got {r.get('split') if isinstance(r, dict) else type(r).__name__!r}"
                )
    else:
        inputs = _read_json(Path(inputs_path))
        truths = _read_json(Path(truths_path))
        if not isinstance(inputs, list):
            raise DatasetError("inputs file must contain a JSON list of records")
        if not isinstance(truths, list):
            raise DatasetError("truths file must contain a JSON list of records")

        if not include_held_out:
            # Development-only validation: drop held-out records before any
            # validation so held-out evidence/ground truth is never accessed.
            inputs = [r for r in inputs if isinstance(r, dict) and r.get("split") == "development"]
            dev_ids = {r["id"] for r in inputs if isinstance(r, dict)}
            truths = [r for r in truths if isinstance(r, dict) and r.get("case_id") in dev_ids]

    seen_case_ids: set[str] = set()
    cases = tuple(
        _parse_input_record(r, i, seen_case_ids) for i, r in enumerate(inputs)
    )
    evidence_by_case = {c.id: {e.id for e in c.evidence} for c in cases}
    seen_truth_ids: set[str] = set()
    parsed_truths = tuple(
        _parse_truth_record(r, i, evidence_by_case, seen_truth_ids)
        for i, r in enumerate(truths)
    )

    if strict:
        input_ids = {c.id for c in cases}
        truth_ids = {t.case_id for t in parsed_truths}
        if truth_ids != input_ids:
            raise DatasetError(
                f"truth/input id mismatch: missing={sorted(input_ids - truth_ids)}, "
                f"extra={sorted(truth_ids - input_ids)}"
            )
        seen_text: dict[str, str] = {}
        for case in cases:
            for ev in case.evidence:
                norm = _normalize(ev.text)
                if norm in seen_text:
                    raise DatasetError(
                        f"duplicate evidence text in case {case.id!r} (also in {seen_text[norm]!r})"
                    )
                seen_text[norm] = case.id
        active_splits = ("development", "held_out") if include_held_out else ("development",)
        active_quotas = quotas if quotas is not None else DEFAULT_QUOTAS
        for category in CATEGORIES:
            for split in active_splits:
                expected = active_quotas[category][0 if split == "development" else 1]
                actual = sum(1 for c in cases if c.category == category and c.split == split)
                if actual != expected:
                    raise DatasetError(
                        f"quota mismatch: {category}/{split} expected {expected}, got {actual}"
                    )

    order = {"development": 0, "held_out": 1}
    cases = tuple(sorted(cases, key=lambda c: (order[c.split], c.category, c.id)))
    truth_by_id = {t.case_id: t for t in parsed_truths}
    truths = tuple(truth_by_id[c.id] for c in cases)
    return Dataset(
        version=DATASET_VERSION,
        cases=cases,
        truths=truths,
        fingerprint=_fingerprint(DATASET_VERSION, cases, truths),
    )
