"""Compact offline tests for Phase 5b config and dataset loader (synthetic data only)."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import pytest
from pydantic import ValidationError

from evaluation.config import (
    METRIC_NAMES,
    OllamaSettings,
    REFERENCE_MODEL,
    RepetitionSettings,
    SUPPLEMENTARY_METRIC_NAMES,
    build_settings,
)
from evaluation.dataset_loader import (
    DATASET_VERSION,
    DatasetError,
    load_dataset,
)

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


def _finding(fid: str, alias: str, ref: str, manual_review: bool = False) -> dict:
    return {
        "id": fid,
        "canonical_text": f"canonical {fid}",
        "accepted_aliases": [alias],
        "supporting_evidence_ids": [ref],
        "citation_required": True,
        "manual_review": manual_review,
    }


def _full_dataset(tmp_path: Path) -> tuple[Path, Path]:
    inputs: list[dict] = []
    truths: list[dict] = []
    n = 0
    for category, (dev, held) in QUOTAS.items():
        for split, count in (("development", dev), ("held_out", held)):
            for i in range(count):
                n += 1
                cid = f"c{n:02d}"
                eid = f"e{n:02d}"
                negative = category in ("benign_activity", "incomplete_or_ambiguous_evidence")
                inputs.append(
                    _input_record(cid, category, split, [_evidence(eid, f"evidence text {n}")])
                )
                if negative:
                    action = "benign" if category == "benign_activity" else "abstain"
                    truths.append(_truth_record(cid, action))
                else:
                    truths.append(
                        _truth_record(cid, "abstain", [_finding(f"f{n:02d}", f"alias {n}", eid)])
                    )
    inputs_path = tmp_path / "inputs.json"
    truths_path = tmp_path / "truths.json"
    inputs_path.write_text(json.dumps(inputs), encoding="utf-8")
    truths_path.write_text(json.dumps(truths), encoding="utf-8")
    return inputs_path, truths_path


def _write(tmp_path: Path, name: str, payload) -> Path:
    path = tmp_path / name
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    return path


def test_full_validation_positive(tmp_path: Path) -> None:
    inputs_path, truths_path = _full_dataset(tmp_path)
    ds = load_dataset(inputs_path, truths_path)
    assert ds.version == DATASET_VERSION
    assert len(ds.cases) == 30
    assert len(ds.truths) == 30
    assert len(ds.fingerprint) == 64
    first = ds.cases[0]
    assert first.split == "development"
    assert {f.name for f in fields(first)} == {"id", "category", "split", "question", "evidence"}
    assert ds.truth(first.id).case_id == first.id


def test_fingerprint_deterministic(tmp_path: Path) -> None:
    inputs_path, truths_path = _full_dataset(tmp_path)
    a = load_dataset(inputs_path, truths_path)
    b = load_dataset(inputs_path, truths_path)
    assert a.fingerprint == b.fingerprint


def test_development_only_excludes_held_out(tmp_path: Path) -> None:
    inputs_path, truths_path = _full_dataset(tmp_path)
    ds = load_dataset(inputs_path, truths_path, include_held_out=False)
    assert len(ds.cases) == 10
    assert len(ds.truths) == 10
    assert all(c.split == "development" for c in ds.cases)
    assert all(t.case_id in {c.id for c in ds.cases} for t in ds.truths)


def test_development_only_without_held_out_records(tmp_path: Path) -> None:
    inputs: list[dict] = []
    truths: list[dict] = []
    n = 0
    for category, (dev, _held) in QUOTAS.items():
        for i in range(dev):
            n += 1
            cid = f"d{n:02d}"
            eid = f"de{n:02d}"
            inputs.append(_input_record(cid, category, "development", [_evidence(eid, f"dev text {n}")]))
            truths.append(_truth_record(cid, "abstain"))
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    ds = load_dataset(inputs_path, truths_path, include_held_out=False)
    assert len(ds.cases) == 10
    assert all(c.split == "development" for c in ds.cases)


def test_quota_mismatch_rejected(tmp_path: Path) -> None:
    inputs_path, truths_path = _full_dataset(tmp_path)
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    truths = json.loads(truths_path.read_text(encoding="utf-8"))
    # Drop one case and its matching ground truth so only the quota check fails.
    dropped = inputs.pop()
    truths = [t for t in truths if t["case_id"] != dropped["id"]]
    inputs_path.write_text(json.dumps(inputs), encoding="utf-8")
    truths_path.write_text(json.dumps(truths), encoding="utf-8")
    with pytest.raises(DatasetError, match="quota mismatch"):
        load_dataset(inputs_path, truths_path)


def test_duplicate_case_ids_rejected(tmp_path: Path) -> None:
    inputs = [
        _input_record("dup", "benign_activity", "development", [_evidence("e1", "one")]),
        _input_record("dup", "benign_activity", "development", [_evidence("e2", "two")]),
    ]
    truths = [_truth_record("dup", "benign")]
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    with pytest.raises(DatasetError, match="duplicate case id"):
        load_dataset(inputs_path, truths_path)


def test_duplicate_json_keys_rejected(tmp_path: Path) -> None:
    inputs_path = _write(
        tmp_path,
        "inputs.json",
        '[{"id": "a", "category": "benign_activity", "split": "development", '
        '"question": "q", "evidence": [], "id": "a"}]',
    )
    truths_path = _write(tmp_path, "truths.json", [])
    with pytest.raises(DatasetError, match="duplicate JSON key"):
        load_dataset(inputs_path, truths_path, strict=False)


def test_blank_field_rejected(tmp_path: Path) -> None:
    inputs = [_input_record("c1", "benign_activity", "development", [_evidence("e1", "   ")])]
    truths = [_truth_record("c1", "benign")]
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    with pytest.raises(DatasetError, match="non-blank string"):
        load_dataset(inputs_path, truths_path, strict=False)


def test_unknown_key_rejected(tmp_path: Path) -> None:
    record = _input_record("c1", "benign_activity", "development", [_evidence("e1", "text")])
    record["extra"] = 1
    inputs_path = _write(tmp_path, "inputs.json", [record])
    truths_path = _write(tmp_path, "truths.json", [_truth_record("c1", "benign")])
    with pytest.raises(DatasetError, match="unknown keys"):
        load_dataset(inputs_path, truths_path, strict=False)


def test_invalid_evidence_ref_rejected(tmp_path: Path) -> None:
    inputs = [_input_record("c1", "cloud_iam", "development", [_evidence("e1", "text")])]
    truths = [_truth_record("c1", "abstain", [_finding("f1", "alias", "missing-ref")])]
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    with pytest.raises(DatasetError, match="invalid evidence ref"):
        load_dataset(inputs_path, truths_path, strict=False)


def test_alias_collision_across_findings_rejected(tmp_path: Path) -> None:
    inputs = [_input_record("c1", "cloud_iam", "development", [_evidence("e1", "text")])]
    truths = [
        _truth_record(
            "c1",
            "abstain",
            [
                _finding("f1", "Shared Alias", "e1"),
                _finding("f2", "shared   alias", "e1"),
            ],
        )
    ]
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    with pytest.raises(DatasetError, match="collides"):
        load_dataset(inputs_path, truths_path, strict=False)


def test_duplicate_evidence_text_across_cases_rejected(tmp_path: Path) -> None:
    inputs = [
        _input_record("c1", "benign_activity", "development", [_evidence("e1", "same text")]),
        _input_record("c2", "benign_activity", "development", [_evidence("e2", "  SAME   text ")]),
    ]
    truths = [_truth_record("c1", "benign"), _truth_record("c2", "benign")]
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    with pytest.raises(DatasetError, match="duplicate evidence text"):
        load_dataset(inputs_path, truths_path)


def test_truth_without_matching_input_rejected(tmp_path: Path) -> None:
    inputs = [_input_record("c1", "benign_activity", "development", [_evidence("e1", "text")])]
    truths = [_truth_record("c1", "benign"), _truth_record("ghost", "benign")]
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    with pytest.raises(DatasetError, match="no matching input record|truth/input id mismatch"):
        load_dataset(inputs_path, truths_path)


def test_empty_findings_allowed_for_negatives(tmp_path: Path) -> None:
    inputs = [_input_record("c1", "benign_activity", "development", [_evidence("e1", "text")])]
    truths = [_truth_record("c1", "benign")]
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    ds = load_dataset(inputs_path, truths_path, strict=False)
    assert ds.truth("c1").findings == ()


def test_manual_review_roundtrip(tmp_path: Path) -> None:
    inputs = [_input_record("c1", "cloud_iam", "development", [_evidence("e1", "text")])]
    truths = [_truth_record("c1", "abstain", [_finding("f1", "alias", "e1", manual_review=True)])]
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    ds = load_dataset(inputs_path, truths_path, strict=False)
    assert ds.truth("c1").findings[0].manual_review is True


def test_expected_action_investigate_and_escalate(tmp_path: Path) -> None:
    inputs = [
        _input_record("c1", "cloud_iam", "development", [_evidence("e1", "text one")]),
        _input_record("c2", "cloud_iam", "development", [_evidence("e2", "text two")]),
    ]
    truths = [
        _truth_record("c1", "investigate", [_finding("f1", "alias one", "e1")]),
        _truth_record("c2", "escalate", [_finding("f2", "alias two", "e2")]),
    ]
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    ds = load_dataset(inputs_path, truths_path, strict=False)
    assert ds.truth("c1").expected_action == "investigate"
    assert ds.truth("c2").expected_action == "escalate"


def test_invalid_expected_action_rejected(tmp_path: Path) -> None:
    inputs = [_input_record("c1", "cloud_iam", "development", [_evidence("e1", "text")])]
    truths = [_truth_record("c1", "panic")]
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    with pytest.raises(DatasetError, match="expected_action must be one of"):
        load_dataset(inputs_path, truths_path, strict=False)


def test_config_defaults_and_frozen() -> None:
    s = build_settings()
    assert s.version == "5b"
    assert s.baseline == "A"
    assert s.baselines == ("A", "B", "C")
    assert s.ollama.model == "qwen3:4b-instruct-2507-q4_K_M"
    assert s.ollama.base_url == "http://127.0.0.1:11434"
    assert s.ollama.temperature == 0.2
    assert s.ollama.max_tokens == 2048
    assert s.repetitions.development == 1
    assert s.repetitions.held_out == 3
    assert s.metrics == METRIC_NAMES
    assert s.supplementary_metrics == SUPPLEMENTARY_METRIC_NAMES
    with pytest.raises(ValidationError):
        s.baseline = "B"  # type: ignore[misc]


def test_config_unknown_keys_rejected() -> None:
    with pytest.raises(ValueError, match="unknown repetition keys"):
        build_settings(repetitions={"development": 1, "held_out": 3, "extra": 9})


def test_config_strict_repetition_override() -> None:
    s = build_settings(repetitions={"development": 2, "held_out": 5})
    assert s.repetitions.development == 2
    assert s.repetitions.held_out == 5
    for bad in (0, -1, True, "2"):
        with pytest.raises(ValueError):
            build_settings(repetitions={"development": bad, "held_out": 3})


def test_config_unknown_baseline_rejected() -> None:
    with pytest.raises(ValidationError):
        build_settings(baseline="X")  # type: ignore[arg-type]


def test_config_baseline_a_references_commit() -> None:
    from evaluation.config import BASELINE_COMMIT

    assert BASELINE_COMMIT["A"] == "d1ecd38"
    assert build_settings(baseline="A").baseline == "A"
    assert build_settings(baseline="B").baseline == "B"
    assert build_settings(baseline="C").baseline == "C"


def test_config_ollama_loopback_only() -> None:
    assert OllamaSettings(base_url="http://localhost:11434").base_url == "http://localhost:11434"
    for bad in ("http://192.168.1.10:11434", "http://ollama.internal:11434", "http://10.0.0.5:11434"):
        with pytest.raises(ValidationError, match="loopback"):
            OllamaSettings(base_url=bad)


def test_config_ollama_reference_model_enforced() -> None:
    assert OllamaSettings().model == REFERENCE_MODEL
    with pytest.raises(ValidationError, match="reference model"):
        OllamaSettings(model="llama3:8b")


def test_config_repetition_settings_reject_bool() -> None:
    with pytest.raises(ValidationError):
        RepetitionSettings(development=True, held_out=3)
    with pytest.raises(ValidationError):
        RepetitionSettings(development=1, held_out=False)
    assert RepetitionSettings(development=2, held_out=4).development == 2


def test_duplicate_ground_truth_ids_rejected(tmp_path: Path) -> None:
    inputs = [_input_record("c1", "benign_activity", "development", [_evidence("e1", "text")])]
    truths = [_truth_record("c1", "benign"), _truth_record("c1", "benign")]
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    with pytest.raises(DatasetError, match="duplicate ground truth id"):
        load_dataset(inputs_path, truths_path, strict=False)


def test_development_only_ignores_held_out_records(tmp_path: Path) -> None:
    # Held-out records are present in the files but must be ignored entirely
    # when validating the development split alone.
    inputs: list[dict] = []
    truths: list[dict] = []
    n = 0
    for category, (dev, held) in QUOTAS.items():
        for split, count in (("development", dev), ("held_out", held)):
            for i in range(count):
                n += 1
                cid = f"c{n:02d}"
                eid = f"e{n:02d}"
                negative = category in ("benign_activity", "incomplete_or_ambiguous_evidence")
                inputs.append(
                    _input_record(cid, category, split, [_evidence(eid, f"evidence text {n}")])
                )
                if negative:
                    action = "benign" if category == "benign_activity" else "abstain"
                    truths.append(_truth_record(cid, action))
                else:
                    truths.append(
                        _truth_record(cid, "abstain", [_finding(f"f{n:02d}", f"alias {n}", eid)])
                    )
    inputs_path = _write(tmp_path, "inputs.json", inputs)
    truths_path = _write(tmp_path, "truths.json", truths)
    ds = load_dataset(inputs_path, truths_path, include_held_out=False)
    assert len(ds.cases) == 10
    assert all(c.split == "development" for c in ds.cases)
    assert all(t.case_id in {c.id for c in ds.cases} for t in ds.truths)


def test_development_only_physical_file_isolation(tmp_path: Path) -> None:
    # Physically separate split files: held-out files must never be read.
    dev_inputs: list[dict] = []
    dev_truths: list[dict] = []
    held_inputs: list[dict] = []
    held_truths: list[dict] = []
    n = 0
    for category, (dev, held) in QUOTAS.items():
        for i in range(dev):
            n += 1
            cid = f"d{n:02d}"
            eid = f"de{n:02d}"
            negative = category in ("benign_activity", "incomplete_or_ambiguous_evidence")
            dev_inputs.append(
                _input_record(cid, category, "development", [_evidence(eid, f"dev evidence {n}")])
            )
            if negative:
                action = "benign" if category == "benign_activity" else "abstain"
                dev_truths.append(_truth_record(cid, action))
            else:
                dev_truths.append(
                    _truth_record(cid, "abstain", [_finding(f"fd{n:02d}", f"dev alias {n}", eid)])
                )
        for i in range(held):
            n += 1
            cid = f"h{n:02d}"
            eid = f"he{n:02d}"
            negative = category in ("benign_activity", "incomplete_or_ambiguous_evidence")
            held_inputs.append(
                _input_record(cid, category, "held_out", [_evidence(eid, f"held evidence {n}")])
            )
            if negative:
                action = "benign" if category == "benign_activity" else "abstain"
                held_truths.append(_truth_record(cid, action))
            else:
                held_truths.append(
                    _truth_record(cid, "abstain", [_finding(f"fh{n:02d}", f"held alias {n}", eid)])
                )
    dev_inputs_path = _write(tmp_path, "dev_inputs.json", dev_inputs)
    dev_truths_path = _write(tmp_path, "dev_truths.json", dev_truths)
    held_inputs_path = _write(tmp_path, "held_inputs.json", held_inputs)
    held_truths_path = _write(tmp_path, "held_truths.json", held_truths)

    # Held-out files contain invalid JSON to prove they are never read.
    held_inputs_path.write_text("{invalid json", encoding="utf-8")
    held_truths_path.write_text("{invalid json", encoding="utf-8")

    ds = load_dataset(
        held_inputs_path,
        held_truths_path,
        include_held_out=False,
        development_inputs_path=dev_inputs_path,
        development_truths_path=dev_truths_path,
    )
    assert len(ds.cases) == 10
    assert all(c.split == "development" for c in ds.cases)
    assert len(ds.truths) == 10


def test_development_only_physical_isolation_rejects_non_dev_split(tmp_path: Path) -> None:
    # A held-out record in the development file must be rejected.
    dev_inputs = [
        _input_record("d1", "benign_activity", "development", [_evidence("e1", "dev text")]),
        _input_record("h1", "benign_activity", "held_out", [_evidence("e2", "held text")]),
    ]
    dev_truths = [_truth_record("d1", "benign")]
    dev_inputs_path = _write(tmp_path, "dev_inputs.json", dev_inputs)
    dev_truths_path = _write(tmp_path, "dev_truths.json", dev_truths)
    with pytest.raises(DatasetError, match="split must be 'development'"):
        load_dataset(
            tmp_path / "unused_inputs.json",
            tmp_path / "unused_truths.json",
            include_held_out=False,
            development_inputs_path=dev_inputs_path,
            development_truths_path=dev_truths_path,
        )


def test_development_only_physical_isolation_requires_both_paths(tmp_path: Path) -> None:
    dev_inputs_path = _write(tmp_path, "dev_inputs.json", [])
    with pytest.raises(DatasetError, match="both development_inputs_path and development_truths_path"):
        load_dataset(
            tmp_path / "inputs.json",
            tmp_path / "truths.json",
            include_held_out=False,
            development_inputs_path=dev_inputs_path,
        )
