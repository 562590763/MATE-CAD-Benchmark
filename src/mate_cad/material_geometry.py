"""Strict CAD-kernel gate for material part STEP files in a published release."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simplecadapi.inspect.brep import inspect_step_rsummary

from .published_data import COMPLETE_DATASET_ID, PAIRWISE_DATASET_ID, file_sha256


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _validate_part(path: Path, *, expected_sha256: str, label: str) -> None:
    if file_sha256(path) != expected_sha256:
        raise ValueError(f"{label}: STEP hash mismatch")
    summary = inspect_step_rsummary(path)
    try:
        volume = float(summary["volume"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{label}: STEP has no material volume") from error
    if (
        summary.get("valid") is not True
        or int(summary.get("material_body_count", 0)) != 1
        or summary.get("material_operations_supported") is not True
        or not math.isfinite(volume)
        or volume <= 0.0
    ):
        raise ValueError(
            f"{label}: STEP must contain exactly one valid, positive-volume solid B-Rep"
        )


def validate_dataset_material_geometry(dataset_dir: str | Path) -> dict[str, Any]:
    """Reopen every indexed part and enforce the shared Complete/Pairwise gate."""

    root = Path(dataset_dir).resolve(strict=True)
    manifest = _read_json(root / "dataset.json")
    dataset_id = str(manifest.get("dataset_id", ""))
    if dataset_id not in {COMPLETE_DATASET_ID, PAIRWISE_DATASET_ID}:
        raise ValueError(f"{dataset_id}: no material-part gate is defined")
    rows = manifest.get("cases")
    if not isinstance(rows, list):
        raise ValueError(f"{dataset_id}: case index is invalid")
    part_count = 0
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"{dataset_id}: case row is invalid")
        case_id = str(row.get("case_id", ""))
        case_dir = (root / str(row.get("path", ""))).resolve(strict=True)
        if not case_dir.is_relative_to(root):
            raise ValueError(f"{dataset_id}/{case_id}: case path escapes dataset")
        case = _read_json(case_dir / "case.json")
        parts = case.get("files", {}).get("parts")
        if not isinstance(parts, list) or not parts:
            raise ValueError(f"{dataset_id}/{case_id}: indexed parts are missing")
        for part in parts:
            if not isinstance(part, Mapping):
                raise ValueError(f"{dataset_id}/{case_id}: indexed part is invalid")
            part_id = str(part.get("part_id", ""))
            path = (case_dir / str(part.get("path", ""))).resolve(strict=True)
            if not path.is_relative_to(case_dir):
                raise ValueError(f"{dataset_id}/{case_id}/{part_id}: path escapes case")
            _validate_part(
                path,
                expected_sha256=str(part.get("sha256", "")),
                label=f"{dataset_id}/{case_id}/{part_id}",
            )
            part_count += 1
    return {
        "case_count": len(rows),
        "dataset_id": dataset_id,
        "part_count": part_count,
        "rule": "exactly-one-valid-positive-volume-solid-brep-per-indexed-part",
        "valid": True,
    }


def validate_benchmark_material_geometry(data_root: str | Path) -> dict[str, Any]:
    root = Path(data_root).resolve(strict=True)
    reports = [
        validate_dataset_material_geometry(root / dataset_id)
        for dataset_id in (COMPLETE_DATASET_ID, PAIRWISE_DATASET_ID)
    ]
    return {
        "case_count": sum(int(row["case_count"]) for row in reports),
        "dataset_reports": reports,
        "part_count": sum(int(row["part_count"]) for row in reports),
        "valid": True,
    }


__all__ = ["validate_benchmark_material_geometry", "validate_dataset_material_geometry"]
