"""Read and validate the case-centric MATE-CAD data release.

The public data layout is intentionally boring: every benchmark case owns one
directory containing its inputs and reference files.  This module keeps the
layout simple without flattening the task and scorer implementations.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CASE_SCHEMA = "mate-cad-case-1.0"
DATASET_SCHEMA = "mate-cad-dataset-1.0"
BENCHMARK_SCHEMA = "mate-cad-data-release-1.0"

COMPLETE_DATASET_ID = "complete-assemblies"
PAIRWISE_DATASET_ID = "pairwise-assemblies"
FUNCTIONAL_DATASET_ID = "functional-synthesis"


def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def payload_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _complete_given_step_inputs(
    ground_truth: Mapping[str, Any], part_assets: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Return one immutable STEP reference per GT occurrence, including repeats."""

    path_by_part = {str(item["part_id"]): str(item["path"]) for item in part_assets}
    if len(path_by_part) != len(part_assets):
        raise ValueError("Complete part asset index contains duplicate part IDs")
    raw_instances = ground_truth.get("instances")
    if not isinstance(raw_instances, list) or not raw_instances:
        raise ValueError("Complete ground truth has no part instances")
    instance_ids = [str(item.get("instance_id")) for item in raw_instances]
    if len(instance_ids) != len(set(instance_ids)):
        raise ValueError("Complete ground truth contains duplicate instance IDs")
    ordered = sorted(raw_instances, key=lambda item: str(item["instance_id"]))
    try:
        result = [path_by_part[str(item["part_id"])] for item in ordered]
    except KeyError as error:
        raise ValueError("Complete ground-truth instance references an unknown part") from error
    if set(path_by_part) != {str(item["part_id"]) for item in raw_instances}:
        raise ValueError("Complete part assets and ground-truth instances disagree")
    return result


def _iter_asset_records(files: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    for value in files.values():
        if isinstance(value, list):
            records.extend(value)
        elif isinstance(value, dict):
            records.append(value)
        else:
            raise ValueError("case file index values must be objects or lists")
    return records


def validate_case_centric_dataset(
    dataset_dir: str | Path, *, verify_hashes: bool = False
) -> dict[str, Any]:
    """Validate one published dataset without using construction provenance."""

    dataset_dir = Path(dataset_dir).resolve(strict=True)
    manifest = _read_json(dataset_dir / "dataset.json")
    if manifest.get("schema") != DATASET_SCHEMA:
        raise ValueError("unsupported dataset schema")
    dataset_id = str(manifest["dataset_id"])
    if dataset_dir.name != dataset_id:
        raise ValueError("dataset directory name does not match dataset_id")
    rows = manifest.get("cases")
    if not isinstance(rows, list) or len(rows) != int(manifest["case_count"]):
        raise ValueError("dataset case count mismatch")
    actual_dirs = {path.name for path in (dataset_dir / "cases").iterdir() if path.is_dir()}
    expected_dirs = {str(row["case_id"]) for row in rows}
    if actual_dirs != expected_dirs:
        raise ValueError("dataset manifest/case directory mismatch")

    forbidden = {"train", "validation", "test", "public", "private", "organizer", "task-packs"}
    bad_dirs = sorted(
        path.relative_to(dataset_dir).as_posix()
        for path in dataset_dir.rglob("*")
        if path.is_dir() and path.name.lower() in forbidden
    )
    if bad_dirs:
        raise ValueError(f"published dataset contains forbidden layout layers: {bad_dirs}")

    difficulty_counts: Counter[str] = Counter()
    asset_count = 0
    for row in rows:
        case_id = str(row["case_id"])
        case_dir = dataset_dir / str(row["path"])
        case_path = case_dir / "case.json"
        case = _read_json(case_path)
        if case.get("schema") != CASE_SCHEMA:
            raise ValueError(f"{case_id}: unsupported case schema")
        if case.get("case_id") != case_id or case.get("dataset_id") != dataset_id:
            raise ValueError(f"{case_id}: case identity mismatch")
        if verify_hashes and file_sha256(case_path) != row["case_json_sha256"]:
            raise ValueError(f"{case_id}: case.json hash mismatch")
        difficulty_counts[str(case["difficulty"])] += 1
        seen_paths: set[str] = set()
        for asset in _iter_asset_records(case["files"]):
            relative = str(asset["path"])
            if relative in seen_paths:
                raise ValueError(f"{case_id}: duplicate file index entry {relative}")
            seen_paths.add(relative)
            asset_path = case_dir / relative
            if not asset_path.is_file():
                raise ValueError(f"{case_id}: missing indexed file {relative}")
            if asset_path.stat().st_size != int(asset["bytes"]):
                raise ValueError(f"{case_id}: byte count mismatch for {relative}")
            if verify_hashes and file_sha256(asset_path) != asset["sha256"]:
                raise ValueError(f"{case_id}: hash mismatch for {relative}")
            asset_count += 1
        inputs = case.get("inputs")
        task_ids = case.get("task_ids")
        if (
            not isinstance(inputs, Mapping)
            or not isinstance(task_ids, list)
            or set(inputs) != set(task_ids)
        ):
            raise ValueError(f"{case_id}: task/input index mismatch")
        for task_id, task_files in inputs.items():
            if not isinstance(task_files, list) or not task_files:
                raise ValueError(f"{case_id}: task {task_id} has no inputs")
            if any(str(relative) not in seen_paths for relative in task_files):
                raise ValueError(f"{case_id}: task {task_id} references an unindexed file")
        text_task_id = {
            COMPLETE_DATASET_ID: "text-to-assembly",
            PAIRWISE_DATASET_ID: "pairwise-text-to-assembly",
        }.get(dataset_id)
        if text_task_id is not None:
            natural_asset = case["files"].get("natural_prompt")
            if (
                inputs.get(text_task_id) != ["natural-prompt.txt"]
                or not isinstance(natural_asset, Mapping)
                or natural_asset.get("path") != "natural-prompt.txt"
            ):
                raise ValueError(f"{case_id}: Natural-Text filename is not canonical")
        input_variants = case.get("input_variants", {})
        if not isinstance(input_variants, Mapping):
            raise ValueError(f"{case_id}: input variant index is invalid")
        for task_id, variants in input_variants.items():
            if task_id not in {"text-to-assembly", "pairwise-text-to-assembly"}:
                raise ValueError(f"{case_id}: only text tasks may define input variants")
            if (
                task_id not in inputs
                or not isinstance(variants, Mapping)
                or set(variants) != {"natural-text", "engineering-text"}
            ):
                raise ValueError(f"{case_id}: text input variants are incomplete")
            for variant, variant_files in variants.items():
                if not isinstance(variant_files, list) or not variant_files:
                    raise ValueError(f"{case_id}: {variant} has no inputs")
                if any(str(relative) not in seen_paths for relative in variant_files):
                    raise ValueError(f"{case_id}: {variant} references an unindexed file")
            if variants["natural-text"] != inputs[task_id]:
                raise ValueError(f"{case_id}: default text input is not Natural-Text")
            if (
                variants["natural-text"] != ["natural-prompt.txt"]
                or variants["engineering-text"] != ["engineering-prompt.txt"]
            ):
                raise ValueError(f"{case_id}: text-profile filenames are not canonical")
        if dataset_id == COMPLETE_DATASET_ID:
            given_inputs = inputs.get("given-step-to-assembly")
            occurrence_count = case.get("counts", {}).get("part_occurrences")
            indexed_parts = case.get("files", {}).get("parts")
            if (
                not isinstance(given_inputs, list)
                or isinstance(occurrence_count, bool)
                or not isinstance(occurrence_count, int)
                or len(given_inputs) != occurrence_count
                or not isinstance(indexed_parts, list)
            ):
                raise ValueError(
                    f"{case_id}: Given-STEP inputs must contain one file per part occurrence"
                )
            ground_truth = _read_json(case_dir / "assembly.json")
            if given_inputs != _complete_given_step_inputs(ground_truth, indexed_parts):
                raise ValueError(
                    f"{case_id}: Given-STEP occurrence inventory differs from ground truth"
                )
        references = case.get("references")
        if not isinstance(references, Mapping) or any(
            not isinstance(relative, str) or relative not in seen_paths
            for relative in references.values()
        ):
            raise ValueError(f"{case_id}: reference index is invalid")
        if any(field in case for field in ("partition", "split", "source_split")):
            raise ValueError(f"{case_id}: source/training split metadata was published")
        allowed_files = {"case.json", *seen_paths}
        actual_files = {
            path.relative_to(case_dir).as_posix() for path in case_dir.rglob("*") if path.is_file()
        }
        if actual_files != allowed_files:
            raise ValueError(
                f"{case_id}: unindexed or missing files; "
                f"extra={sorted(actual_files - allowed_files)}, "
                f"missing={sorted(allowed_files - actual_files)}"
            )
    expected_difficulty = manifest["difficulty"]["counts"]
    if dict(sorted(difficulty_counts.items())) != expected_difficulty:
        raise ValueError("dataset difficulty counts mismatch")
    return {
        "asset_count": asset_count,
        "case_count": len(rows),
        "dataset_id": dataset_id,
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "hashes_verified": verify_hashes,
        "valid": True,
    }


def load_published_case(
    data_root: str | Path, *, dataset_id: str, case_id: str
) -> tuple[Path, dict[str, Any]]:
    """Load a case through the dataset index instead of guessing its path."""

    root = Path(data_root).resolve(strict=True)
    dataset_dir = root / dataset_id
    manifest = _read_json(dataset_dir / "dataset.json")
    rows = manifest.get("cases")
    if not isinstance(rows, list):
        raise ValueError("dataset case index is invalid")
    matches = [row for row in rows if row.get("case_id") == case_id]
    if len(matches) != 1:
        raise KeyError(f"unknown or duplicated case id: {dataset_id}/{case_id}")
    resolved_dataset = dataset_dir.resolve(strict=True)
    case_dir = (dataset_dir / str(matches[0]["path"])).resolve(strict=True)
    if not case_dir.is_relative_to(resolved_dataset):
        raise ValueError("case path escapes its dataset")
    case = _read_json(case_dir / "case.json")
    if case.get("schema") != CASE_SCHEMA or case.get("case_id") != case_id:
        raise ValueError("case index binding is invalid")
    return case_dir, case


def materialize_task_inputs(
    *,
    data_root: str | Path,
    dataset_id: str,
    case_id: str,
    task_id: str,
    workspace: str | Path,
    input_variant: str | None = None,
) -> dict[str, Any]:
    """Copy only declared task inputs into an isolated participant workspace."""

    case_dir, case = load_published_case(data_root, dataset_id=dataset_id, case_id=case_id)
    inputs = case.get("inputs")
    if not isinstance(inputs, Mapping) or task_id not in inputs:
        raise KeyError(f"case does not support task: {task_id}")
    relative_inputs = inputs[task_id]
    selected_variant = input_variant
    if selected_variant is not None:
        variants = case.get("input_variants")
        task_variants = variants.get(task_id) if isinstance(variants, Mapping) else None
        if not isinstance(task_variants, Mapping) or selected_variant not in task_variants:
            raise KeyError(f"case does not support input variant: {selected_variant}")
        relative_inputs = task_variants[selected_variant]
    if not isinstance(relative_inputs, list) or not relative_inputs:
        raise ValueError("task input list is invalid")
    workspace = Path(workspace).resolve()
    if workspace.exists():
        raise FileExistsError(f"task workspace already exists: {workspace}")
    input_root = workspace / "inputs"
    copied: list[dict[str, Any]] = []
    try:
        input_root.mkdir(parents=True)
        occurrence_inputs = task_id in {
            "given-step-to-assembly",
            "given-step-pairwise-assembly",
        }
        for index, relative_value in enumerate(relative_inputs, 1):
            relative = Path(str(relative_value))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("task input path must be case-relative")
            source = (case_dir / relative).resolve(strict=True)
            if not source.is_file() or not source.is_relative_to(case_dir):
                raise ValueError("task input path escapes its case")
            target_relative = (
                Path("given-parts") / f"input-{index:05d}{source.suffix.casefold()}"
                if occurrence_inputs
                else relative
            )
            target = input_root / target_relative
            target.parent.mkdir(parents=True, exist_ok=True)
            # Copy instead of hard-linking: participant code may modify its
            # workspace and must never mutate the benchmark source asset.
            shutil.copy2(source, target)
            copied.append(
                {
                    "bytes": target.stat().st_size,
                    "path": f"inputs/{target_relative.as_posix()}",
                    "sha256": file_sha256(target),
                }
            )
        task = {
            "case_id": case_id,
            "dataset_id": dataset_id,
            "inputs": copied,
            "schema": "mate-cad-isolated-task-1.0",
            "task_id": task_id,
        }
        if selected_variant is not None:
            task["input_variant"] = selected_variant
        _write_json(workspace / "task.json", task)
    except Exception:
        if workspace.exists():
            shutil.rmtree(workspace)
        raise
    return task


def validate_benchmark_release(
    data_root: str | Path,
    *,
    verify_hashes: bool = False,
    require_complete: bool = True,
) -> dict[str, Any]:
    """Validate the top index and every case-centric dataset it binds."""

    from .task_taxonomy import CORE_TASK_IDS, OPTIONAL_TASK_IDS

    root = Path(data_root).resolve(strict=True)
    index = _read_json(root / "benchmark.json")
    if index.get("schema") != BENCHMARK_SCHEMA:
        raise ValueError("unsupported benchmark data-release schema")
    dataset_rows = index.get("datasets")
    if not isinstance(dataset_rows, list) or len(dataset_rows) != index.get("dataset_count"):
        raise ValueError("benchmark dataset count mismatch")
    expected_dataset_ids = {
        COMPLETE_DATASET_ID,
        PAIRWISE_DATASET_ID,
        FUNCTIONAL_DATASET_ID,
    }
    observed_dataset_ids = {str(row.get("dataset_id")) for row in dataset_rows}
    if require_complete and observed_dataset_ids != expected_dataset_ids:
        raise ValueError("benchmark release does not contain all three datasets")
    if not observed_dataset_ids <= expected_dataset_ids:
        raise ValueError("benchmark release contains an unknown dataset")
    reports = []
    for row in dataset_rows:
        dataset_id = str(row["dataset_id"])
        expected_manifest = f"{dataset_id}/dataset.json"
        if row.get("manifest") != expected_manifest:
            raise ValueError(f"{dataset_id}: non-canonical dataset manifest path")
        manifest_path = root / expected_manifest
        if verify_hashes and file_sha256(manifest_path) != row.get("manifest_sha256"):
            raise ValueError(f"{dataset_id}: dataset manifest hash mismatch")
        manifest = _read_json(manifest_path)
        if (
            manifest.get("dataset_id") != dataset_id
            or manifest.get("case_count") != row.get("case_count")
            or manifest.get("task_ids") != row.get("task_ids")
        ):
            raise ValueError(f"{dataset_id}: benchmark/dataset index mismatch")
        license_record = manifest.get("license")
        if not isinstance(license_record, Mapping) or not license_record.get("name"):
            raise ValueError(f"{dataset_id}: dataset license is missing")
        license_path = license_record.get("path")
        if license_path is not None and not (manifest_path.parent / str(license_path)).is_file():
            raise ValueError(f"{dataset_id}: dataset license path is missing")
        reports.append(
            validate_case_centric_dataset(
                manifest_path.parent,
                verify_hashes=verify_hashes,
            )
        )
    core_rows = index.get("core_tasks")
    optional_rows = index.get("optional_tasks")
    if (
        not isinstance(core_rows, list)
        or len(core_rows) != index.get("core_task_count")
        or not isinstance(optional_rows, list)
        or len(optional_rows) != index.get("optional_task_count")
    ):
        raise ValueError("benchmark task counts are invalid")
    observed_core = tuple(row.get("task_id") for row in core_rows)
    observed_optional = tuple(row.get("task_id") for row in optional_rows)
    expected_core = tuple(
        task_id
        for task_id in CORE_TASK_IDS
        if any(task_id in row["task_ids"] for row in dataset_rows)
    )
    expected_optional = tuple(
        task_id
        for task_id in OPTIONAL_TASK_IDS
        if any(task_id in row["task_ids"] for row in dataset_rows)
    )
    if observed_core != expected_core or observed_optional != expected_optional:
        raise ValueError("benchmark task registry differs from the canonical taxonomy")
    if require_complete and (
        observed_core != CORE_TASK_IDS or observed_optional != OPTIONAL_TASK_IDS
    ):
        raise ValueError("benchmark release does not contain all canonical tasks")
    return {
        "case_count": sum(report["case_count"] for report in reports),
        "core_task_count": len(observed_core),
        "dataset_count": len(reports),
        "hashes_verified": verify_hashes,
        "optional_task_count": len(observed_optional),
        "valid": True,
    }


__all__ = [
    "BENCHMARK_SCHEMA",
    "CASE_SCHEMA",
    "COMPLETE_DATASET_ID",
    "DATASET_SCHEMA",
    "FUNCTIONAL_DATASET_ID",
    "PAIRWISE_DATASET_ID",
    "file_sha256",
    "load_published_case",
    "materialize_task_inputs",
    "payload_sha256",
    "validate_case_centric_dataset",
    "validate_benchmark_release",
]
