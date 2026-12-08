"""Resumable case-centric batch execution and immutable batch receipts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .full_assembly_capabilities import (
    require_backend_joint_compatibility,
    resolve_full_assembly_backend_capabilities,
)
from .published_data import file_sha256
from .release_execution import (
    default_adapter_command,
    run_published_case,
    validate_public_execution,
)
from .task_taxonomy import TASK_BY_ID

PUBLIC_BATCH_RECEIPT_SCHEMA = "mate-cad-public-batch-receipt-1.1"
PUBLIC_BATCH_PROGRESS_SCHEMA = "mate-cad-public-batch-progress-1.1"


@dataclass(frozen=True)
class PublicBatchSummary:
    dataset_id: str
    task_id: str
    backend_id: str
    evaluation_profile: str
    coverage: str
    case_count: int
    successful_case_count: int
    failed_case_count: int
    output_directory: str
    receipt_sha256: str


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _with_hash(payload: Mapping[str, Any]) -> dict[str, Any]:
    body = dict(payload)
    body["sha256"] = hashlib.sha256(_canonical(body)).hexdigest()
    return body


def _verify_hash(payload: Mapping[str, Any], *, label: str) -> None:
    body = dict(payload)
    observed = body.pop("sha256", None)
    if not isinstance(observed, str) or observed != hashlib.sha256(_canonical(body)).hexdigest():
        raise ValueError(f"{label} SHA-256 mismatch")


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _identifier(value: str, *, name: str) -> str:
    normalized = str(value).strip()
    if not normalized or any(
        not (character.isascii() and (character.isalnum() or character in "-_ ."))
        for character in normalized
    ):
        raise ValueError(f"{name} must contain only portable letters, digits, spaces, -, _, or .")
    return normalized


def _write_json(path: Path, payload: Mapping[str, Any], *, replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if replace else "x"
    with path.open(mode, encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _dataset_cases(data: Path, dataset_id: str, task_id: str) -> tuple[Path, list[str]]:
    definition = TASK_BY_ID.get(task_id)
    if definition is None or definition.dataset_id != dataset_id:
        raise ValueError("task does not belong to the selected dataset")
    manifest_path = data / dataset_id / "dataset.json"
    manifest = _read_json(manifest_path.resolve(strict=True))
    rows = manifest.get("cases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("published dataset contains no cases")
    case_ids = [str(row["case_id"]) for row in rows]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("published dataset contains duplicate case ids")
    return manifest_path, case_ids


def _selected_cases(all_case_ids: Sequence[str], requested: Sequence[str]) -> list[str]:
    if not requested:
        return list(all_case_ids)
    requested_set = set(requested)
    if len(requested_set) != len(requested):
        raise ValueError("batch case selection contains duplicates")
    unknown = requested_set - set(all_case_ids)
    if unknown:
        raise ValueError(f"batch case selection contains unknown ids: {sorted(unknown)}")
    return [case_id for case_id in all_case_ids if case_id in requested_set]


def _progress_body(
    *,
    data: Path,
    dataset_id: str,
    dataset_manifest: Path,
    task_id: str,
    backend_id: str,
    evaluation_profile: str,
    system_id: str,
    system_version: str,
    case_ids: Sequence[str],
    coverage: str,
    adapter_command: Sequence[str],
    capability_policy_sha256: str,
) -> dict[str, Any]:
    return {
        "schema": PUBLIC_BATCH_PROGRESS_SCHEMA,
        "dataset_id": dataset_id,
        "task_id": task_id,
        "backend_id": backend_id,
        "evaluation_profile": evaluation_profile,
        "system_id": system_id,
        "system_version": system_version,
        "coverage": coverage,
        "case_ids": list(case_ids),
        "benchmark_sha256": file_sha256(data / "benchmark.json"),
        "dataset_manifest_sha256": file_sha256(dataset_manifest),
        "adapter_command_sha256": hashlib.sha256(
            _canonical({"command": list(adapter_command)})
        ).hexdigest(),
        "capability_policy_sha256": capability_policy_sha256,
        "candidate_layout": (
            "sources/<case-id>.step or sources/<case-id>.stp"
            if backend_id == "step"
            else "sources/<case-id>/ or sources/<case-id>.py"
        ),
    }


def run_published_batch(
    *,
    data_root: str | Path,
    dataset_id: str,
    task_id: str,
    source_directory: str | Path,
    output_directory: str | Path,
    backend_id: str,
    evaluation_profile: str,
    system_id: str,
    system_version: str,
    timeout_seconds: float = 300.0,
    case_ids: Sequence[str] = (),
    resume: bool = False,
    freecad_command: str | Path | None = None,
    adapter_command: Sequence[str] | None = None,
    environment_keys: Sequence[str] = (),
    capability_policy: str | Path | Mapping[str, Any] | None = None,
) -> PublicBatchSummary:
    """Run one source project, Python file, or STEP artifact per selected case."""

    dataset_id = _identifier(dataset_id, name="dataset_id")
    task_id = _identifier(task_id, name="task_id")
    backend_id = _identifier(backend_id, name="backend_id")
    system_id = _identifier(system_id, name="system_id")
    system_version = _identifier(system_version, name="system_version")
    data = Path(data_root).expanduser().resolve(strict=True)
    sources = Path(source_directory).expanduser().resolve(strict=True)
    if not sources.is_dir():
        raise ValueError("source_directory must be a directory")
    target = Path(output_directory).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"public batch output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f".{target.name}.running")
    dataset_manifest, all_case_ids = _dataset_cases(data, dataset_id, task_id)
    selected = _selected_cases(all_case_ids, tuple(case_ids))
    coverage = "full" if selected == all_case_ids else "subset"
    command = (
        tuple(str(value) for value in adapter_command)
        if adapter_command is not None
        else default_adapter_command(backend_id, freecad_command=freecad_command)
    )
    capabilities = resolve_full_assembly_backend_capabilities(backend_id, capability_policy)
    require_backend_joint_compatibility(
        data, dataset_id, selected, capabilities, evaluation_profile
    )
    progress_body = _progress_body(
        data=data,
        dataset_id=dataset_id,
        dataset_manifest=dataset_manifest,
        task_id=task_id,
        backend_id=backend_id,
        evaluation_profile=evaluation_profile,
        system_id=system_id,
        system_version=system_version,
        case_ids=selected,
        coverage=coverage,
        adapter_command=command,
        capability_policy_sha256=str(capabilities["sha256"]),
    )
    progress_path = staging / "batch-progress.json"
    if staging.exists():
        if not resume:
            raise FileExistsError(
                f"unfinished public batch exists; pass resume=True after inspection: {staging}"
            )
        observed = _read_json(progress_path)
        if observed != progress_body:
            raise ValueError("resumed public batch configuration differs from its progress record")
    else:
        staging.mkdir()
        _write_json(progress_path, progress_body)
    try:
        rows: list[dict[str, Any]] = []
        for case_id in selected:
            case_output = staging / "cases" / case_id
            if case_output.exists():
                validated = validate_public_execution(case_output, data_root=data)
                if (
                    validated["dataset_id"] != dataset_id
                    or validated["task_id"] != task_id
                    or validated["backend_id"] != backend_id
                    or validated["evaluation_profile"] != evaluation_profile
                ):
                    raise ValueError("resumed case output does not match batch configuration")
            else:
                if backend_id == "step":
                    step_sources = [
                        path
                        for path in (
                            sources / f"{case_id}.step",
                            sources / f"{case_id}.stp",
                        )
                        if path.exists()
                    ]
                    if len(step_sources) > 1:
                        raise ValueError(
                            f"ambiguous STEP artifact for {case_id}: both extensions exist"
                        )
                    candidate_source = (
                        step_sources[0]
                        if step_sources
                        else sources / f"{case_id}.step"
                    )
                else:
                    project_source = sources / case_id
                    file_source = sources / f"{case_id}.py"
                    if project_source.exists() and file_source.exists():
                        raise ValueError(
                            f"ambiguous participant source for {case_id}: "
                            "both directory and file exist"
                        )
                    candidate_source = (
                        project_source if project_source.exists() else file_source
                    )
                run_published_case(
                    data_root=data,
                    dataset_id=dataset_id,
                    case_id=case_id,
                    task_id=task_id,
                    candidate_file=candidate_source,
                    output_directory=case_output,
                    backend_id=backend_id,
                    evaluation_profile=evaluation_profile,
                    timeout_seconds=timeout_seconds,
                    freecad_command=freecad_command,
                    adapter_command=command,
                    environment_keys=environment_keys,
                    capability_policy=capabilities,
                )
            receipt = _read_json(case_output / "receipt.json")
            rows.append(
                {
                    "case_id": case_id,
                    "case_relative_path": f"cases/{case_id}",
                    "status": receipt["status"],
                    "receipt_sha256": receipt["sha256"],
                    "participant_source_sha256": receipt[
                        "participant_source_manifest_sha256"
                    ],
                    "failure_code": (
                        receipt["failure"]["code"] if receipt["failure"] is not None else None
                    ),
                    "failure_owner": (
                        receipt["failure"]["owner"] if receipt["failure"] is not None else None
                    ),
                }
            )
        successful = sum(row["status"] == "success" for row in rows)
        body = {
            **progress_body,
            "schema": PUBLIC_BATCH_RECEIPT_SCHEMA,
            "case_count": len(rows),
            "successful_case_count": successful,
            "failed_case_count": len(rows) - successful,
            "cases": rows,
        }
        receipt = _with_hash(body)
        progress_path.unlink()
        _write_json(staging / "batch.json", receipt)
        staging.replace(target)
        return PublicBatchSummary(
            dataset_id=dataset_id,
            task_id=task_id,
            backend_id=backend_id,
            evaluation_profile=evaluation_profile,
            coverage=coverage,
            case_count=len(rows),
            successful_case_count=successful,
            failed_case_count=len(rows) - successful,
            output_directory=str(target),
            receipt_sha256=str(receipt["sha256"]),
        )
    except Exception:
        # Preserve the explicitly named .running directory for a deliberate
        # resume. Each completed case is already immutable and self-validating.
        raise


def validate_public_batch(
    output_directory: str | Path,
    *,
    data_root: str | Path,
) -> dict[str, Any]:
    root = Path(output_directory).expanduser().resolve(strict=True)
    data = Path(data_root).expanduser().resolve(strict=True)
    receipt = _read_json(root / "batch.json")
    if receipt.get("schema") != PUBLIC_BATCH_RECEIPT_SCHEMA:
        raise ValueError("unsupported public batch receipt schema")
    _verify_hash(receipt, label="public batch receipt")
    dataset_id = str(receipt["dataset_id"])
    task_id = str(receipt["task_id"])
    _identifier(str(receipt.get("system_id", "")), name="system_id")
    _identifier(str(receipt.get("system_version", "")), name="system_version")
    dataset_manifest, all_case_ids = _dataset_cases(data, dataset_id, task_id)
    expected_release = {
        "benchmark_sha256": file_sha256(data / "benchmark.json"),
        "dataset_manifest_sha256": file_sha256(dataset_manifest),
    }
    if any(receipt.get(key) != value for key, value in expected_release.items()):
        raise ValueError("public batch is bound to different release data")
    rows = receipt.get("cases")
    if not isinstance(rows, list) or receipt.get("case_count") != len(rows):
        raise ValueError("public batch case count is invalid")
    expected_ids = list(receipt.get("case_ids", []))
    if [str(row.get("case_id")) for row in rows if isinstance(row, Mapping)] != expected_ids:
        raise ValueError("public batch case order/coverage is invalid")
    selected = _selected_cases(all_case_ids, expected_ids)
    expected_coverage = "full" if selected == all_case_ids else "subset"
    if selected != expected_ids or receipt.get("coverage") != expected_coverage:
        raise ValueError("public batch coverage declaration is invalid")
    actual_case_dirs = {
        path.name for path in (root / "cases").iterdir() if path.is_dir()
    }
    if actual_case_dirs != set(expected_ids):
        raise ValueError("public batch case directories do not match its receipt")
    successful = 0
    for row in rows:
        case_id = str(row["case_id"])
        case_root = root / "cases" / case_id
        validated = validate_public_execution(case_root, data_root=data)
        case_receipt = _read_json(case_root / "receipt.json")
        expected = {
            "case_relative_path": f"cases/{case_id}",
            "status": case_receipt["status"],
            "receipt_sha256": case_receipt["sha256"],
            "participant_source_sha256": case_receipt[
                "participant_source_manifest_sha256"
            ],
            "failure_code": (
                case_receipt["failure"]["code"]
                if case_receipt["failure"] is not None
                else None
            ),
            "failure_owner": (
                case_receipt["failure"]["owner"]
                if case_receipt["failure"] is not None
                else None
            ),
        }
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError("public batch case receipt binding mismatch")
        if (
            validated["task_id"] != task_id
            or validated["backend_id"] != receipt["backend_id"]
            or validated["evaluation_profile"] != receipt["evaluation_profile"]
        ):
            raise ValueError("public batch mixes task/backend/profile")
        successful += row["status"] == "success"
    if (
        receipt.get("successful_case_count") != successful
        or receipt.get("failed_case_count") != len(rows) - successful
    ):
        raise ValueError("public batch success/failure counts are invalid")
    if {path.name for path in root.iterdir()} != {"batch.json", "cases"}:
        raise ValueError("public batch contains an unexpected top-level entry")
    return {
        "valid": True,
        "dataset_id": dataset_id,
        "task_id": task_id,
        "backend_id": receipt["backend_id"],
        "evaluation_profile": receipt["evaluation_profile"],
        "coverage": receipt["coverage"],
        "case_count": len(rows),
        "successful_case_count": successful,
        "failed_case_count": len(rows) - successful,
        "receipt_sha256": receipt["sha256"],
    }


def summary_dict(summary: PublicBatchSummary) -> dict[str, Any]:
    return asdict(summary)


__all__ = [
    "PUBLIC_BATCH_PROGRESS_SCHEMA",
    "PUBLIC_BATCH_RECEIPT_SCHEMA",
    "PublicBatchSummary",
    "run_published_batch",
    "summary_dict",
    "validate_public_batch",
]
