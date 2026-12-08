"""Public-input and submission boundary for Pairwise Text-to-Assembly."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mate_cad.full_assembly_evaluation import (
    FULL_ASSEMBLY_EVALUATION_PROFILES,
    FULL_ASSEMBLY_STRUCTURED_PROFILE,
    validate_full_assembly_case_submission,
)
from mate_cad.task_taxonomy import CORE_GENERATION_ROLE

PAIRWISE_TEXT_INPUT_SCHEMA = "mate-cad-pairwise-text-input-pack-1.0"
PAIRWISE_TEXT_TASK_ID = "pairwise-text-to-assembly"
PAIRWISE_DATASET_ID = "pairwise-assemblies"
PAIRWISE_REFERENCE_PUBLIC_SCHEMA = "mate-cad-pairwise-joint-public-pack-1.0"

# The reference manifest above is the already-validated unchanged-body pack.
# Core participants never receive its body files or entity tables.

_FORBIDDEN_INSTRUCTION_PATTERNS = (
    re.compile(r"\bpairwise-joint-(?:test|uniform-test)-\d+\b", re.IGNORECASE),
    re.compile(r"\b(?:BRepFace|BRepEdge|Face|Edge)\s*:?\s*\d+\b", re.IGNORECASE),
    re.compile(r"\b(?:joint_set|relative_transform|assembly\.json)\b", re.IGNORECASE),
    re.compile(r"\b[^\s]+\.(?:step|stp|smt)\b", re.IGNORECASE),
    re.compile(r"\b[0-9a-f]{64}\b", re.IGNORECASE),
)


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _read(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} could not be loaded") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return value


def _verify_hash(value: Mapping[str, Any], *, label: str) -> None:
    expected = value.get("sha256")
    body = dict(value)
    body.pop("sha256", None)
    if not isinstance(expected, str) or expected != _sha(body):
        raise ValueError(f"{label} SHA-256 binding is invalid")


def validate_pairwise_text_input_pack(
    path: str | Path,
    *,
    selection_manifest: str | Path,
) -> dict[str, Any]:
    """Validate that core pairwise inputs contain text and no supplied CAD geometry."""

    pack = _read(Path(path).resolve(strict=True), label="pairwise text input pack")
    _verify_hash(pack, label="pairwise text input pack")
    if pack.get("schema") != PAIRWISE_TEXT_INPUT_SCHEMA:
        raise ValueError("unsupported Pairwise Text-to-Assembly input schema")
    if pack.get("task_id") != PAIRWISE_TEXT_TASK_ID:
        raise ValueError("pairwise text pack has the wrong task id")
    if pack.get("dataset_id") != PAIRWISE_DATASET_ID:
        raise ValueError("pairwise text pack has the wrong dataset id")
    if pack.get("benchmark_role") != CORE_GENERATION_ROLE:
        raise ValueError("pairwise text pack is not marked as core generation")
    if pack.get("supplies_reference_geometry") is not False:
        raise ValueError("Pairwise Text-to-Assembly must not supply reference geometry")
    provenance = pack.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("pairwise text pack provenance must be an object")
    if (
        provenance.get("released_reference_geometry") is not False
        or provenance.get("annotator_access") != "rendered-geometry-only"
        or not isinstance(provenance.get("annotation_protocol"), str)
        or not provenance["annotation_protocol"]
        or isinstance(provenance.get("model_calls"), bool)
        or not isinstance(provenance.get("model_calls"), int)
        or provenance["model_calls"] < 0
    ):
        raise ValueError("pairwise text pack provenance violates the core input boundary")

    reference = _read(
        Path(selection_manifest).resolve(strict=True),
        label="pairwise generation selection",
    )
    _verify_hash(reference, label="pairwise generation selection")
    if reference.get("schema") != "mate-cad-pairwise-generation-selection-1.0":
        raise ValueError("unsupported pairwise generation selection")
    if pack.get("reference_manifest_sha256") != reference["sha256"]:
        raise ValueError("pairwise text pack is bound to another reference set")
    reference_cases = reference.get("entries")
    cases = pack.get("cases")
    if not isinstance(reference_cases, list) or not isinstance(cases, list):
        raise ValueError("pairwise input/reference cases must be arrays")
    if pack.get("case_count") != len(cases) or len(cases) != len(reference_cases):
        raise ValueError("pairwise text input case count is not exhaustive")
    seen: set[str] = set()
    for row, expected in zip(cases, reference_cases, strict=True):
        if not isinstance(row, Mapping) or set(row) != {
            "case_id",
            "difficulty",
            "instruction",
            "annotation_sha256",
            "quality_sha256",
        }:
            raise ValueError("pairwise text input case fields are invalid")
        case_id = row.get("case_id")
        if (
            not isinstance(case_id, str)
            or case_id in seen
            or case_id != expected.get("case_id")
            or row.get("difficulty") != expected.get("difficulty")
        ):
            raise ValueError("pairwise text input identity/order differs from reference")
        seen.add(case_id)
        instruction = row.get("instruction")
        if not isinstance(instruction, str) or not 35 <= len(instruction.split()) <= 350:
            raise ValueError("pairwise text instruction must contain 35-350 words")
        if any(pattern.search(instruction) for pattern in _FORBIDDEN_INSTRUCTION_PATTERNS):
            raise ValueError("pairwise text instruction leaks organizer-only information")
        for field in ("annotation_sha256", "quality_sha256"):
            value = row.get(field)
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError(f"pairwise text input {field} is invalid")
    return {
        "valid": True,
        "task_id": PAIRWISE_TEXT_TASK_ID,
        "dataset_id": PAIRWISE_DATASET_ID,
        "benchmark_role": CORE_GENERATION_ROLE,
        "case_count": len(cases),
        "supplies_reference_geometry": False,
        "sha256": pack["sha256"],
    }


def validate_pairwise_generated_submission(
    case_dir: str | Path,
    *,
    expected_case_id: str,
    evaluation_profile: str = FULL_ASSEMBLY_STRUCTURED_PROFILE,
    require_joint: bool = True,
) -> dict[str, Any]:
    """Validate a code-adapter result before generated-geometry scoring."""

    if evaluation_profile not in FULL_ASSEMBLY_EVALUATION_PROFILES:
        raise ValueError("unknown Pairwise evaluation profile")
    validation = validate_full_assembly_case_submission(
        case_dir,
        expected_case_id=expected_case_id,
        track="full-assembly",
        evaluation_profile=evaluation_profile,
    )
    if validation["occurrence_count"] != 2:
        raise ValueError("Pairwise Text-to-Assembly must generate exactly two occurrences")
    if not 1 <= validation["part_count"] <= 2:
        raise ValueError("pairwise generation must contain one or two reusable part definitions")
    if (
        require_joint
        and evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE
        and validation["joint_count"] < 1
    ):
        raise ValueError("pairwise generation must expose at least one joint")
    return {
        **validation,
        "pairwise_joint_requirement_pass": validation["joint_count"] >= 1,
        "task_id": PAIRWISE_TEXT_TASK_ID,
        "benchmark_role": CORE_GENERATION_ROLE,
        "supplied_geometry_hashes": [],
    }


__all__ = [
    "PAIRWISE_TEXT_INPUT_SCHEMA",
    "PAIRWISE_DATASET_ID",
    "PAIRWISE_TEXT_TASK_ID",
    "validate_pairwise_generated_submission",
    "validate_pairwise_text_input_pack",
]
