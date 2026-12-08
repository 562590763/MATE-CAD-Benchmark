"""Leakage-controlled Full-Assembly task packs and hash-bound batch submissions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from .full_assembly_evaluation import (
    FULL_ASSEMBLY_GEOMETRY_PROFILE,
    FULL_ASSEMBLY_STRUCTURED_PROFILE,
)
from .task_taxonomy import TASK_BY_ID

FULL_ASSEMBLY_PUBLIC_PACK_SCHEMA = "mate-cad-full-assembly-public-pack-1.0"
FULL_ASSEMBLY_PRIVATE_PACK_SCHEMA = "mate-cad-full-assembly-private-pack-1.0"
FULL_ASSEMBLY_TASK_SCHEMA = "mate-cad-full-assembly-task-1.0"

_E2E_MODALITIES = {"text", "image"}
_TRACKS = {"full-assembly", "given-parts"}
_FORBIDDEN_PUBLIC_KEYS = {
    "assembly_relative_path",
    "field_provenance",
    "ground_truth",
    "ground_truth_relative_path",
    "ground_truth_sha256",
    "source_binding",
    "source_body_id",
    "source_id",
    "source_joint_id",
    "source_occurrence_id",
    "source_relative_path",
}


def full_assembly_task_identity(track: str, modality: str) -> dict[str, Any]:
    """Map low-level stored input values to the public benchmark taxonomy."""

    if track == "full-assembly" and modality == "text":
        task_id = "text-to-assembly"
    elif track == "full-assembly" and modality == "image":
        task_id = "image-to-assembly"
    elif track == "given-parts" and modality == "given-parts":
        task_id = "given-step-to-assembly"
    else:
        raise ValueError("Full-Assembly input condition does not map to a public task")
    definition = TASK_BY_ID[task_id]
    return {
        "task_id": definition.task_id,
        "benchmark_role": definition.benchmark_role,
        "supplies_reference_geometry": definition.supplies_reference_geometry,
        "generates_part_geometry": definition.generates_part_geometry,
    }


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_hash(payload: Mapping[str, Any], *, name: str) -> None:
    expected = payload.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"{name} has no valid SHA-256")
    unhashed = dict(payload)
    del unhashed["sha256"]
    if _sha(unhashed) != expected:
        raise ValueError(f"{name} SHA-256 mismatch")


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _read_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON object {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _safe_relative(value: Any, *, name: str) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty relative path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or (path.parts and ":" in path.parts[0])
        or path.as_posix() != value
        or "\\" in value
    ):
        raise ValueError(f"{name} must be a canonical safe POSIX path")
    return path


def _contained(root: Path, relative: PurePosixPath, *, strict: bool = True) -> Path:
    candidate = root.joinpath(*relative.parts).resolve(strict=strict)
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError("path escapes its declared root") from error
    return candidate


def _forbidden_keys(value: Any, path: tuple[str, ...] = ()) -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_string = str(key)
            child_path = (*path, key_string)
            if key_string.casefold() in _FORBIDDEN_PUBLIC_KEYS:
                found.append("/" + "/".join(child_path))
            found.extend(_forbidden_keys(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_forbidden_keys(child, (*path, str(index))))
    return found


def _case_identifier(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("case_id must be a non-empty string")
    if any(
        not (character.isascii() and (character.isalnum() or character in "-_"))
        for character in value
    ):
        raise ValueError("case_id must be a portable identifier")
    return value


def _validate_output_contract(task: Mapping[str, Any]) -> None:
    contract = task.get("output_contract")
    if not isinstance(contract, Mapping):
        raise ValueError("Full-Assembly task output_contract must be an object")
    expected = {
        "participant_submission": "CAD source code or one assembly STEP artifact",
        "canonical_bundle_producer": "official backend adapter",
        "canonical_primary_geometry": "STEP/B-Rep",
        "canonical_assembly_program": "assembly.json",
        "canonical_executable_replay": "replay.py",
        "evaluation_profiles": [FULL_ASSEMBLY_GEOMETRY_PROFILE, FULL_ASSEMBLY_STRUCTURED_PROFILE],
        "units": {"angle": "radian", "length": "centimeter"},
    }
    if dict(contract) != expected:
        raise ValueError("Full-Assembly task output_contract does not match its schema")


def validate_full_assembly_task_pack(
    path: str | Path,
) -> dict[str, Any]:
    """Validate the one-case task bundle used by the public runner."""

    root = Path(path).expanduser().resolve(strict=True)
    public_root = root / "public"
    private_root = root / "private"
    public = _read_object(public_root / "manifest.json")
    private = _read_object(private_root / "manifest.json")
    if public.get("schema") != FULL_ASSEMBLY_PUBLIC_PACK_SCHEMA:
        raise ValueError("unsupported Full-Assembly public-pack schema")
    if private.get("schema") != FULL_ASSEMBLY_PRIVATE_PACK_SCHEMA:
        raise ValueError("unsupported Full-Assembly private-pack schema")
    _verify_hash(public, name="Full-Assembly public pack")
    _verify_hash(private, name="Full-Assembly private pack")
    if private.get("public_sha256") != public["sha256"]:
        raise ValueError("Full-Assembly public/private pack binding mismatch")
    if public.get("track") not in _TRACKS:
        raise ValueError("Full-Assembly public pack has unknown track")
    modality = public.get("modality")
    if (public["track"] == "full-assembly" and modality not in _E2E_MODALITIES) or (
        public["track"] == "given-parts" and modality != "given-parts"
    ):
        raise ValueError("Full-Assembly public pack track/modality mismatch")
    public_cases = public.get("cases")
    private_cases = private.get("cases")
    if not isinstance(public_cases, list) or not isinstance(private_cases, list):
        raise ValueError("Full-Assembly pack cases must be arrays")
    if (
        public.get("case_count") != len(public_cases)
        or private.get("case_count") != len(private_cases)
        or len(public_cases) != len(private_cases)
        or not public_cases
    ):
        raise ValueError("Full-Assembly pack case counts are inconsistent")
    expected_public_files = {"manifest.json"}
    case_ids: list[str] = []
    for entry in public_cases:
        if not isinstance(entry, Mapping):
            raise ValueError("Full-Assembly public case entry must be an object")
        case_id = _case_identifier(entry.get("case_id"))
        case_ids.append(case_id)
        task_relative = _safe_relative(entry.get("task"), name="Full-Assembly task path")
        task = _read_object(_contained(public_root, task_relative))
        _verify_hash(task, name=f"Full-Assembly task {case_id}")
        if (
            task.get("schema") != FULL_ASSEMBLY_TASK_SCHEMA
            or task.get("case_id") != case_id
            or task.get("track") != public["track"]
            or task.get("modality") != modality
            or task.get("sha256") != entry.get("task_sha256")
        ):
            raise ValueError("Full-Assembly task binding mismatch")
        _validate_output_contract(task)
        leaked_keys = _forbidden_keys(task)
        if leaked_keys:
            raise ValueError(f"Full-Assembly public task exposes private keys: {leaked_keys}")
        expected_public_files.add(task_relative.as_posix())
        assets = task.get("assets")
        if not isinstance(assets, list):
            raise ValueError("Full-Assembly task assets must be an array")
        for asset in assets:
            if not isinstance(asset, Mapping):
                raise ValueError("Full-Assembly task asset must be an object")
            delivery = asset.get("delivery", "embedded")
            if delivery == "embedded":
                relative = _safe_relative(asset.get("file"), name="Full-Assembly public asset path")
                asset_path = _contained(public_root, relative)
                if _file_sha(asset_path) != asset.get("sha256"):
                    raise ValueError("Full-Assembly public asset SHA-256 mismatch")
                expected_public_files.add(relative.as_posix())
            elif delivery == "content-addressed":
                if (
                    asset.get("asset_id") != f"sha256:{asset.get('sha256')}"
                    or not isinstance(asset.get("bytes"), int)
                    or asset["bytes"] <= 0
                ):
                    raise ValueError(
                        "Full-Assembly content-addressed public asset binding is invalid"
                    )
            else:
                raise ValueError("Full-Assembly public asset delivery is invalid")
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Full-Assembly public pack contains duplicate case ids")
    private_ids = [
        str(entry.get("case_id")) for entry in private_cases if isinstance(entry, Mapping)
    ]
    if private_ids != case_ids:
        raise ValueError("Full-Assembly public/private case order mismatch")
    actual_public_files = {
        file.relative_to(public_root).as_posix()
        for file in public_root.rglob("*")
        if file.is_file()
    }
    if actual_public_files != expected_public_files:
        raise ValueError("Full-Assembly public pack contains missing or untracked files")
    return {
        "public_sha256": public["sha256"],
        "private_sha256": private["sha256"],
        "track": public["track"],
        "modality": modality,
        **full_assembly_task_identity(str(public["track"]), str(modality)),
        "case_count": len(case_ids),
        "public_leakage_pass": True,
    }
