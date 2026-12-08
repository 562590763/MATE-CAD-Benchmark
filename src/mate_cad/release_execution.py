"""Case-centric public execution for published MATE-CAD data.

The mature backend adapters predate the intentionally simple ``data/``
layout.  This module is the public bridge: it deterministically derives the
small adapter task needed for one published case, runs participant CAD source,
and writes a release-data-bound receipt.  The compatibility task exists only
for the duration of the adapter process; it is not another released dataset
layout.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .full_assembly_adapter import MAX_STEP_ARTIFACT_BYTES, run_full_assembly_code_adapter
from .full_assembly_capabilities import (
    require_backend_joint_compatibility,
    resolve_full_assembly_backend_capabilities,
)
from .full_assembly_evaluation import (
    FULL_ASSEMBLY_GEOMETRY_PROFILE,
    FULL_ASSEMBLY_STRUCTURED_PROFILE,
    FullAssemblyScoreConfig,
    validate_full_assembly_case_submission,
)
from .full_assembly_protocol import (
    FULL_ASSEMBLY_PRIVATE_PACK_SCHEMA,
    FULL_ASSEMBLY_PUBLIC_PACK_SCHEMA,
    FULL_ASSEMBLY_TASK_SCHEMA,
    validate_full_assembly_task_pack,
)
from .published_data import file_sha256, load_published_case
from .python_entry_discovery import (
    ENTRY_DISCOVERY_SCHEMA,
    SOURCE_MANIFEST_SCHEMA,
    discover_python_entry,
    freeze_python_source,
    write_organizer_wrapper,
)
from .task_taxonomy import TASK_BY_ID

PUBLIC_EXECUTION_RECEIPT_SCHEMA = "mate-cad-public-execution-receipt-1.1"
STEP_ARTIFACT_MANIFEST_SCHEMA = "mate-cad-step-artifact-manifest-1.0"
_SUPPORTED_DATASETS = frozenset({"complete-assemblies", "pairwise-assemblies"})
_BACKEND_MODULES = {
    "cadquery": "mate_cad.adapters.full_assembly_cadquery_command",
    "freecad": "mate_cad.adapters.full_assembly_freecad_command",
    "simplecadapi": "mate_cad.adapters.full_assembly_simplecad_command",
    "step": "mate_cad.adapters.full_assembly_step_command",
}
_PYTHON_FRAME = re.compile(r'\s*File "([^"\r\n]+)", line (\d+)(?:, in .*)?')
_PYTHON_EXCEPTION = re.compile(
    r"((?:[A-Za-z_]\w*\.)*\w*(?:Error|Exception))(?::[ \t]*(.*))?"
)
_SENSITIVE_DIAGNOSTIC = re.compile(
    r"(?i)\b(?:authorization|bearer|password|client[_ -]?secret|api[_ -]?key"
    r"|access[_ -]?token|sk-[\w-]+|[sp]k-lf-[\w-]+)\b"
)
_QUOTED_ABSOLUTE_PATH = re.compile(
    r"""(['"])(?:[A-Za-z]:[\\/]|\\\\|/)[^'"\r\n]+\1"""
)
_ABSOLUTE_PATH_OR_URL = re.compile(r"""(?:https?://|[A-Za-z]:[\\/]|\\\\|(?<!\w)/)[^\s'"<>]+""")


@dataclass(frozen=True)
class PublicExecutionSummary:
    dataset_id: str
    case_id: str
    task_id: str
    backend_id: str
    evaluation_profile: str
    status: str
    output_directory: str
    receipt_sha256: str
    failure_code: str | None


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


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _identifier(value: str, *, name: str) -> str:
    normalized = str(value).strip()
    if not normalized or any(
        not (character.isascii() and (character.isalnum() or character in "-_."))
        for character in normalized
    ):
        raise ValueError(f"{name} must be a portable identifier")
    return normalized


def _mime_type(path: Path) -> str:
    return {
        ".png": "image/png",
        ".step": "model/step",
        ".stp": "model/step",
    }.get(path.suffix.casefold(), "application/octet-stream")


def _task_condition(task_id: str) -> tuple[str, str]:
    if task_id in {"text-to-assembly", "pairwise-text-to-assembly"}:
        return "full-assembly", "text"
    if task_id == "image-to-assembly":
        return "full-assembly", "image"
    if task_id in {"given-step-to-assembly", "given-step-pairwise-assembly"}:
        return "given-parts", "given-parts"
    raise ValueError(
        "functional-synthesis uses its behavior runner; this assembly adapter supports "
        "Complete and Pairwise cases"
    )


def _instruction(case_dir: Path, case: Mapping[str, Any], task_id: str) -> str:
    if task_id in {"text-to-assembly", "pairwise-text-to-assembly"}:
        inputs = case.get("inputs")
        relative_inputs = inputs.get(task_id) if isinstance(inputs, Mapping) else None
        if not isinstance(relative_inputs, list) or len(relative_inputs) != 1:
            raise ValueError("published text task must declare exactly one prompt")
        relative = Path(str(relative_inputs[0]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("published text prompt path is not contained")
        prompt_path = (case_dir / relative).resolve(strict=True)
        if not prompt_path.is_file() or not prompt_path.is_relative_to(case_dir):
            raise ValueError("published text prompt path escapes its case")
        text = prompt_path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError("published text prompt is empty")
        return text
    if task_id == "image-to-assembly":
        return "Generate the complete editable CAD assembly shown in the supplied image."
    if task_id == "given-step-to-assembly":
        return "Assemble every supplied STEP occurrence without changing its geometry."
    if task_id == "given-step-pairwise-assembly":
        return "Assemble the two supplied STEP parts without changing their geometry."
    raise AssertionError("unhandled public assembly task")


def _task_pack(
    *,
    data_root: Path,
    dataset_id: str,
    case_id: str,
    task_id: str,
    destination: Path,
) -> tuple[dict[str, Any], dict[str, Any], Path, dict[str, Any]]:
    """Derive one deterministic legacy-adapter task from a published case."""

    case_dir, case = load_published_case(
        data_root,
        dataset_id=dataset_id,
        case_id=case_id,
    )
    definition = TASK_BY_ID.get(task_id)
    if definition is None or definition.dataset_id != dataset_id:
        raise ValueError("task does not belong to the selected dataset")
    inputs = case.get("inputs")
    if not isinstance(inputs, Mapping) or task_id not in inputs:
        raise ValueError("published case does not expose the selected task")
    track, modality = _task_condition(task_id)
    public = destination / "public"
    private = destination / "private"
    task_relative = PurePosixPath("tasks", case_id, "task.json")
    assets: list[dict[str, Any]] = []
    if modality != "text":
        for index, raw_relative in enumerate(inputs[task_id], 1):
            relative = Path(str(raw_relative))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("published input path is not contained")
            source = (case_dir / relative).resolve(strict=True)
            if not source.is_file() or not source.is_relative_to(case_dir):
                raise ValueError("published input path escapes its case")
            target_relative = PurePosixPath(
                "assets", case_id, f"input-{index:05d}{source.suffix.casefold()}"
            )
            target = public.joinpath(*target_relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            digest = file_sha256(target)
            if digest != file_sha256(source):
                raise ValueError("published input changed while copying")
            assets.append(
                {
                    "role": f"input-{index:05d}",
                    "delivery": "embedded",
                    "file": target_relative.as_posix(),
                    "mime_type": _mime_type(source),
                    "sha256": digest,
                    "bytes": target.stat().st_size,
                }
            )
    task = _with_hash(
        {
            "schema": FULL_ASSEMBLY_TASK_SCHEMA,
            "case_id": case_id,
            "track": track,
            "modality": modality,
            "instruction": _instruction(case_dir, case, task_id),
            "assets": assets,
            "output_contract": {
                "participant_submission": "CAD source code or one assembly STEP artifact",
                "canonical_bundle_producer": "official backend adapter",
                "canonical_primary_geometry": "STEP/B-Rep",
                "canonical_assembly_program": "assembly.json",
                "canonical_executable_replay": "replay.py",
                "evaluation_profiles": [
                    FULL_ASSEMBLY_GEOMETRY_PROFILE,
                    FULL_ASSEMBLY_STRUCTURED_PROFILE,
                ],
                "units": {"angle": "radian", "length": "centimeter"},
            },
            "frozen_tolerances": asdict(FullAssemblyScoreConfig()),
        }
    )
    _write_json(public.joinpath(*task_relative.parts), task)
    public_manifest = _with_hash(
        {
            "schema": FULL_ASSEMBLY_PUBLIC_PACK_SCHEMA,
            "track": track,
            "modality": modality,
            "asset_delivery": {"content_addressed": False, "resolver": None},
            "case_count": 1,
            "cases": [
                {
                    "case_id": case_id,
                    "task": task_relative.as_posix(),
                    "task_sha256": task["sha256"],
                }
            ],
        }
    )
    private_manifest = _with_hash(
        {
            "schema": FULL_ASSEMBLY_PRIVATE_PACK_SCHEMA,
            "public_sha256": public_manifest["sha256"],
            "ground_truth_pack_sha256": "case-centric-release",
            "case_count": 1,
            "cases": [{"case_id": case_id}],
            "curated_inputs_sha256": file_sha256(case_dir / "case.json"),
            "case_selection_sha256": None,
            "construction": {
                "model_calls": 0,
                "manual_cad_authoring": 0,
                "verified_source": True,
            },
        }
    )
    _write_json(public / "manifest.json", public_manifest)
    _write_json(private / "manifest.json", private_manifest)
    validation = validate_full_assembly_task_pack(destination)
    return case, task, case_dir, validation


def default_adapter_command(
    backend_id: str,
    *,
    freecad_command: str | Path | None = None,
) -> tuple[str, ...]:
    backend = _identifier(backend_id, name="backend_id")
    module = _BACKEND_MODULES.get(backend)
    if module is None:
        raise ValueError(f"no bundled public adapter command for backend: {backend}")
    command = [sys.executable, "-m", module]
    if backend == "freecad" and freecad_command is not None:
        command.extend(["--freecad-command", str(Path(freecad_command).resolve(strict=True))])
    return tuple(command)


def _required_capabilities(
    evaluation_profile: str,
    *,
    backend_id: str,
) -> tuple[str, ...]:
    if evaluation_profile == FULL_ASSEMBLY_GEOMETRY_PROFILE:
        if backend_id == "step":
            return "part_brep_export", "occurrence_hierarchy_export"
        return "code_execution", "part_brep_export", "occurrence_hierarchy_export"
    if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE:
        return (
            "code_execution",
            "part_brep_export",
            "occurrence_hierarchy_export",
            "joint_semantics_export",
        )
    raise ValueError("unknown Full-Assembly evaluation profile")


def _freeze_step_artifact(source: Path, destination: Path) -> dict[str, Any]:
    """Copy one bounded, regular STEP artifact into the immutable run bundle."""

    source_stat = source.lstat()
    source_attributes = (
        source_stat.st_file_attributes if sys.platform == "win32" else 0
    )
    if source.is_symlink() or source_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("STEP-only submission must not be a link or reparse point")
    resolved = source.resolve(strict=True)
    if (
        not resolved.is_file()
        or resolved.suffix.casefold() not in {".step", ".stp"}
    ):
        raise ValueError("STEP-only submission must be one regular .step or .stp file")
    size = resolved.stat().st_size
    if size <= 0 or size > MAX_STEP_ARTIFACT_BYTES:
        raise ValueError(
            f"STEP-only submission must be 1..{MAX_STEP_ARTIFACT_BYTES} bytes"
        )
    destination.mkdir(parents=True, exist_ok=False)
    frozen = destination / "assembly.step"
    shutil.copyfile(resolved, frozen)
    digest = file_sha256(resolved)
    if frozen.stat().st_size != size or file_sha256(frozen) != digest:
        raise ValueError("STEP artifact changed while it was being frozen")
    return _with_hash(
        {
            "schema": STEP_ARTIFACT_MANIFEST_SCHEMA,
            "source_kind": "step-artifact",
            "file_count": 1,
            "total_bytes": size,
            "files": [{"path": "assembly.step", "sha256": digest, "bytes": size}],
        }
    )


def _released_files(root: Path) -> list[dict[str, Any]]:
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(item for item in root.rglob("*") if item.is_file())
        if path.name != "receipt.json"
    ]


def _candidate_process_feedback(stderr: str, project_root: Path) -> str | None:
    """Extract a short exception summary without forwarding arbitrary stderr."""
    frames: list[str] = []
    exceptions: list[tuple[int, str, str]] = []
    lines = stderr.splitlines()
    for index, line in enumerate(lines):
        if frame := _PYTHON_FRAME.fullmatch(line):
            path = Path(frame[1])
            if path.is_relative_to(project_root):
                relative = path.relative_to(project_root)
                location = f"{relative.as_posix()}:{frame[2]}"
                if ".." not in relative.parts and location not in frames:
                    frames.append(location)
        elif exception := _PYTHON_EXCEPTION.fullmatch(line):
            exceptions.append((index, exception[1], exception[2] or ""))
    if not frames or not exceptions:
        return None

    index, kind, detail = exceptions[-1]
    # SimpleCADAPI adds the kernel's explanation after the exception headline.
    if kind.endswith(".SimpleCADError") or kind == "SimpleCADError":
        explanation = next(
            (
                line.removeprefix("What happened: ")
                for line in lines[index + 1 :]
                if line.startswith("What happened: ")
            ),
            "",
        )
        detail = " — ".join(text for text in (detail, explanation) if text)
    detail = " ".join(detail.split())
    detail = "".join(character for character in detail if character.isprintable())
    if _SENSITIVE_DIAGNOSTIC.search(detail):
        detail = "diagnostic text omitted"
    else:
        detail = _QUOTED_ABSOLUTE_PATH.sub("<path>", detail)
        detail = _ABSOLUTE_PATH_OR_URL.sub("<path>", detail)[:500]
    message = f"{kind}: {detail}" if detail else kind
    return f"{' → '.join(frames[-3:])} — {message}"


def run_published_case(
    *,
    data_root: str | Path,
    dataset_id: str,
    case_id: str,
    task_id: str,
    candidate_file: str | Path,
    output_directory: str | Path,
    backend_id: str,
    evaluation_profile: str = FULL_ASSEMBLY_STRUCTURED_PROFILE,
    timeout_seconds: float = 300.0,
    freecad_command: str | Path | None = None,
    adapter_command: Sequence[str] | None = None,
    environment_keys: Sequence[str] = (),
    capability_policy: str | Path | Mapping[str, Any] | None = None,
    on_candidate_error: Callable[[str], None] | None = None,
    retain_cad_step_trace: bool = False,
) -> PublicExecutionSummary:
    """Execute one participant source project or STEP artifact for one released case.

    The output directory is immutable-on-success and contains ``receipt.json``,
    an optional low-level ``adapter-receipt.json``, and ``submission/`` only
    when canonical extraction succeeds. Optional candidate error feedback is
    delivered separately and is not part of either receipt.
    An optional CAD step trace is retained alongside the run, outside the bundle.
    """

    dataset_id = _identifier(dataset_id, name="dataset_id")
    case_id = _identifier(case_id, name="case_id")
    task_id = _identifier(task_id, name="task_id")
    backend_id = _identifier(backend_id, name="backend_id")
    if dataset_id not in _SUPPORTED_DATASETS:
        raise ValueError("public assembly execution supports Complete and Pairwise datasets")
    timeout = float(timeout_seconds)
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("timeout_seconds must be finite and positive")
    data = Path(data_root).expanduser().resolve(strict=True)
    candidate = Path(candidate_file).expanduser().absolute()
    candidate_exists = candidate.is_file() or candidate.is_dir()
    target = Path(output_directory).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"public execution output already exists: {target}")
    trace_path = target.with_name(f"{target.name}-cad_step_trace.json")
    if retain_cad_step_trace and (trace_path.exists() or trace_path.is_symlink()):
        raise FileExistsError(f"public execution CAD step trace already exists: {trace_path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f".{target.name}.running")
    if staging.exists():
        raise FileExistsError(f"stale public execution staging directory exists: {staging}")
    capabilities = resolve_full_assembly_backend_capabilities(backend_id, capability_policy)
    official_capabilities = resolve_full_assembly_backend_capabilities(backend_id, None)
    if capabilities["sha256"] != official_capabilities["sha256"]:
        raise ValueError("public execution requires the bundled certified capability policy")
    require_backend_joint_compatibility(
        data, dataset_id, [case_id], capabilities, evaluation_profile
    )
    required = _required_capabilities(evaluation_profile, backend_id=backend_id)
    unsupported = [
        name for name in required if capabilities["capabilities"][name] != "certified"
    ]
    benchmark_path = data / "benchmark.json"
    dataset_path = data / dataset_id / "dataset.json"
    adapter_receipt: dict[str, Any] | None = None
    failure: dict[str, str] | None = None
    case: dict[str, Any]
    task: dict[str, Any]
    validation: dict[str, Any]
    staging.mkdir()
    try:
        frozen_candidate: Path | None = None
        source_manifest: dict[str, Any] | None = None
        source_manifest_path: Path | None = None
        discovery: dict[str, Any] | None = None
        discovery_path: Path | None = None
        source_error: str | None = None
        if candidate_exists:
            try:
                project = staging / "source" / "project"
                source_manifest = (
                    _freeze_step_artifact(candidate, project)
                    if backend_id == "step"
                    else freeze_python_source(candidate, project)
                )
                source_manifest_path = staging / "source" / "source-manifest.json"
                _write_json(source_manifest_path, source_manifest)
            except (OSError, SyntaxError, UnicodeError, ValueError) as error:
                shutil.rmtree(staging / "source", ignore_errors=True)
                source_manifest = None
                source_manifest_path = None
                source_error = str(error)
        with tempfile.TemporaryDirectory(prefix="mate-cad-public-task-") as raw_task:
            case, task, case_dir, validation = _task_pack(
                data_root=data,
                dataset_id=dataset_id,
                case_id=case_id,
                task_id=task_id,
                destination=Path(raw_task),
            )
            if not candidate_exists:
                failure = {
                    "code": "missing-candidate",
                    "stage": "preflight",
                    "owner": "candidate",
                    "message": "no participant source or STEP artifact was supplied for this case",
                }
            elif source_error is not None:
                failure = {
                    "code": (
                        "invalid-step-artifact"
                        if backend_id == "step"
                        else "invalid-source-tree"
                    ),
                    "stage": "preflight",
                    "owner": "candidate",
                    "message": source_error,
                }
            elif unsupported:
                failure = {
                    "code": "unsupported-capability",
                    "stage": "preflight",
                    "owner": "adapter",
                    "message": "backend lacks certified capabilities: " + ", ".join(unsupported),
                }
            else:
                assert source_manifest is not None
                if backend_id != "step":
                    try:
                        discovery = discover_python_entry(
                            staging / "source" / "project", backend_id
                        )
                        discovery_path = staging / "source" / "entry-discovery.json"
                        _write_json(discovery_path, discovery)
                        frozen_candidate = staging / "source" / "organizer-entry.py"
                        write_organizer_wrapper(frozen_candidate, discovery)
                    except (OSError, SyntaxError, UnicodeError, ValueError) as error:
                        failure = {
                            "code": "entry-discovery-failed",
                            "stage": "preflight",
                            "owner": "candidate",
                            "message": str(error),
                        }
                if failure is None:
                    runtime_source = Path(raw_task) / "execution-source"
                    shutil.copytree(
                        staging / "source" / "project", runtime_source / "project"
                    )
                    if backend_id == "step":
                        runtime_candidate = runtime_source / "project" / "assembly.step"
                    else:
                        assert frozen_candidate is not None
                        runtime_candidate = runtime_source / "organizer-entry.py"
                        shutil.copyfile(frozen_candidate, runtime_candidate)
                    def report_candidate_error(stderr: str) -> None:
                        detail = _candidate_process_feedback(stderr, runtime_source / "project")
                        if detail is not None and on_candidate_error is not None:
                            on_candidate_error(detail)

                    summary = run_full_assembly_code_adapter(
                        raw_task,
                        case_id,
                        runtime_candidate,
                        staging / "submission",
                        staging / "adapter-receipt.json",
                        backend_id=backend_id,
                        evaluation_profile=evaluation_profile,
                        adapter_command=(
                            tuple(adapter_command)
                            if adapter_command is not None
                            else default_adapter_command(
                                backend_id,
                                freecad_command=freecad_command,
                            )
                        ),
                        timeout_seconds=timeout,
                        cwd=runtime_source,
                        environment_keys=environment_keys,
                        capability_policy=capabilities,
                        on_process_error=(
                            report_candidate_error if on_candidate_error is not None else None
                        ),
                        cad_step_trace_path=(
                            trace_path
                            if retain_cad_step_trace
                            else runtime_source / "cad_step_trace.json"
                        ),
                    )
                    adapter_receipt = json.loads(
                        (staging / "adapter-receipt.json").read_text(encoding="utf-8")
                    )
                    if summary.status != "success":
                        raw_failure = adapter_receipt.get("failure")
                        if not isinstance(raw_failure, Mapping):
                            raise ValueError("failed adapter attempt contains no failure record")
                        failure = {
                            key: str(raw_failure[key])
                            for key in ("code", "stage", "owner", "message")
                        }
        receipt_body = {
            "schema": PUBLIC_EXECUTION_RECEIPT_SCHEMA,
            "dataset_id": dataset_id,
            "case_id": case_id,
            "task_id": task_id,
            "backend_id": backend_id,
            "evaluation_profile": evaluation_profile,
            "status": "failure" if failure is not None else "success",
            "benchmark_sha256": file_sha256(benchmark_path),
            "dataset_manifest_sha256": file_sha256(dataset_path),
            "case_json_sha256": file_sha256(case_dir / "case.json"),
            "derived_public_task_sha256": task["sha256"],
            "derived_public_pack_sha256": validation["public_sha256"],
            "organizer_wrapper_relative_path": (
                frozen_candidate.relative_to(staging).as_posix()
                if frozen_candidate is not None
                else None
            ),
            "organizer_wrapper_sha256": (
                file_sha256(frozen_candidate) if frozen_candidate is not None else None
            ),
            "participant_source_manifest_relative_path": (
                source_manifest_path.relative_to(staging).as_posix()
                if source_manifest_path is not None
                else None
            ),
            "participant_source_manifest_sha256": (
                source_manifest["sha256"] if source_manifest is not None else None
            ),
            "entry_discovery_relative_path": (
                discovery_path.relative_to(staging).as_posix()
                if discovery_path is not None
                else None
            ),
            "entry_discovery_sha256": (
                discovery["sha256"] if discovery is not None else None
            ),
            "capability_policy_sha256": capabilities["sha256"],
            "capability_vector": capabilities["capabilities"],
            "adapter_receipt_sha256": (
                adapter_receipt["sha256"] if adapter_receipt is not None else None
            ),
            "failure": failure,
            "files": _released_files(staging),
        }
        receipt = _with_hash(receipt_body)
        _write_json(staging / "receipt.json", receipt)
        staging.replace(target)
        return PublicExecutionSummary(
            dataset_id=dataset_id,
            case_id=case_id,
            task_id=task_id,
            backend_id=backend_id,
            evaluation_profile=evaluation_profile,
            status=str(receipt["status"]),
            output_directory=str(target),
            receipt_sha256=str(receipt["sha256"]),
            failure_code=(failure["code"] if failure is not None else None),
        )
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _verify_embedded_hash(payload: Mapping[str, Any], *, label: str) -> None:
    body = dict(payload)
    observed = body.pop("sha256", None)
    if not isinstance(observed, str) or observed != hashlib.sha256(_canonical(body)).hexdigest():
        raise ValueError(f"{label} SHA-256 mismatch")


def validate_public_execution(
    output_directory: str | Path,
    *,
    data_root: str | Path,
) -> dict[str, Any]:
    """Revalidate every byte and release binding in one public run bundle."""

    root = Path(output_directory).expanduser().resolve(strict=True)
    data = Path(data_root).expanduser().resolve(strict=True)
    receipt_path = root / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        raise ValueError("public execution receipt must contain an object")
    expected_fields = {
        "schema",
        "dataset_id",
        "case_id",
        "task_id",
        "backend_id",
        "evaluation_profile",
        "status",
        "benchmark_sha256",
        "dataset_manifest_sha256",
        "case_json_sha256",
        "derived_public_task_sha256",
        "derived_public_pack_sha256",
        "organizer_wrapper_relative_path",
        "organizer_wrapper_sha256",
        "participant_source_manifest_relative_path",
        "participant_source_manifest_sha256",
        "entry_discovery_relative_path",
        "entry_discovery_sha256",
        "capability_policy_sha256",
        "capability_vector",
        "adapter_receipt_sha256",
        "failure",
        "files",
        "sha256",
    }
    if set(receipt) != expected_fields:
        raise ValueError("public execution receipt has missing or unknown fields")
    if receipt.get("schema") != PUBLIC_EXECUTION_RECEIPT_SCHEMA:
        raise ValueError("unsupported public execution receipt schema")
    _verify_embedded_hash(receipt, label="public execution receipt")
    dataset_id = _identifier(str(receipt["dataset_id"]), name="dataset_id")
    case_id = _identifier(str(receipt["case_id"]), name="case_id")
    task_id = _identifier(str(receipt["task_id"]), name="task_id")
    backend_id = _identifier(str(receipt["backend_id"]), name="backend_id")
    evaluation_profile = str(receipt["evaluation_profile"])
    required_capabilities = _required_capabilities(
        evaluation_profile, backend_id=backend_id
    )
    case_dir, _case = load_published_case(data, dataset_id=dataset_id, case_id=case_id)
    expected_release_bindings = {
        "benchmark_sha256": file_sha256(data / "benchmark.json"),
        "dataset_manifest_sha256": file_sha256(data / dataset_id / "dataset.json"),
        "case_json_sha256": file_sha256(case_dir / "case.json"),
    }
    if any(receipt.get(key) != value for key, value in expected_release_bindings.items()):
        raise ValueError("public execution receipt is bound to different release data")
    raw_files = receipt.get("files")
    if not isinstance(raw_files, list):
        raise ValueError("public execution file manifest must be an array")
    expected_paths: set[str] = set()
    for row in raw_files:
        if not isinstance(row, Mapping) or set(row) != {"path", "sha256", "bytes"}:
            raise ValueError("public execution file manifest entry is invalid")
        relative = PurePosixPath(str(row["path"]))
        if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != row["path"]:
            raise ValueError("public execution file path is not canonical")
        path = root.joinpath(*relative.parts).resolve(strict=True)
        if not path.is_file() or not path.is_relative_to(root):
            raise ValueError("public execution file escapes its bundle")
        if path.stat().st_size != row["bytes"] or file_sha256(path) != row["sha256"]:
            raise ValueError("public execution file hash/size mismatch")
        if relative.as_posix() in expected_paths:
            raise ValueError("public execution file manifest contains a duplicate")
        expected_paths.add(relative.as_posix())
    actual_paths = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path != receipt_path
    }
    if actual_paths != expected_paths:
        raise ValueError("public execution bundle contains missing or untracked files")
    if receipt["organizer_wrapper_relative_path"] is None:
        if receipt["organizer_wrapper_sha256"] is not None:
            raise ValueError("missing organizer wrapper has a hash")
    else:
        source_relative = PurePosixPath(str(receipt["organizer_wrapper_relative_path"]))
        if source_relative.as_posix() not in expected_paths:
            raise ValueError("public execution organizer wrapper is not tracked")
        source = root.joinpath(*source_relative.parts).resolve(strict=True)
        if file_sha256(source) != receipt["organizer_wrapper_sha256"]:
            raise ValueError("public execution organizer wrapper binding mismatch")
    source_manifest_relative = receipt["participant_source_manifest_relative_path"]
    if source_manifest_relative is None:
        if receipt["participant_source_manifest_sha256"] is not None:
            raise ValueError("missing participant source manifest has a hash")
        source_manifest = None
    else:
        source_manifest_path = root.joinpath(
            *PurePosixPath(str(source_manifest_relative)).parts
        ).resolve(strict=True)
        if (
            str(source_manifest_relative) not in expected_paths
            or not source_manifest_path.is_relative_to(root)
        ):
            raise ValueError("participant source manifest is not tracked")
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if not isinstance(source_manifest, dict):
            raise ValueError("participant source manifest must contain an object")
        _verify_embedded_hash(source_manifest, label="participant source manifest")
        expected_source_schema = (
            STEP_ARTIFACT_MANIFEST_SCHEMA
            if backend_id == "step"
            else SOURCE_MANIFEST_SCHEMA
        )
        if (
            source_manifest.get("schema") != expected_source_schema
            or source_manifest.get("sha256")
            != receipt["participant_source_manifest_sha256"]
        ):
            raise ValueError("participant source manifest binding mismatch")
        if backend_id == "step":
            if source_manifest.get("source_kind") != "step-artifact":
                raise ValueError("STEP backend has a non-STEP participant manifest")
        elif source_manifest.get("source_kind") not in {"python-file", "python-project"}:
            raise ValueError("code backend has a non-Python participant manifest")
        rows = source_manifest.get("files")
        if not isinstance(rows, list) or len(rows) != source_manifest.get("file_count"):
            raise ValueError("participant source manifest file list is invalid")
        observed_total = 0
        observed_source_paths: set[str] = set()
        for row in rows:
            if not isinstance(row, Mapping) or set(row) != {"path", "sha256", "bytes"}:
                raise ValueError("participant source manifest row is invalid")
            relative = PurePosixPath(str(row["path"]))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("participant source path is not canonical")
            if backend_id == "step":
                if len(rows) != 1 or relative.as_posix() != "assembly.step":
                    raise ValueError("STEP manifest must contain only assembly.step")
            elif relative.suffix != ".py":
                raise ValueError("participant source path is not canonical Python source")
            released_relative = PurePosixPath("source/project", *relative.parts).as_posix()
            if released_relative not in expected_paths:
                raise ValueError("participant source file is not tracked")
            path = root.joinpath(*PurePosixPath(released_relative).parts).resolve(strict=True)
            if path.stat().st_size != row["bytes"] or file_sha256(path) != row["sha256"]:
                raise ValueError("participant source file binding mismatch")
            observed_total += int(row["bytes"])
            observed_source_paths.add(released_relative)
        if (
            observed_total != source_manifest.get("total_bytes")
            or len(observed_source_paths) != len(rows)
        ):
            raise ValueError("participant source manifest totals are invalid")
    if backend_id == "step":
        if (
            receipt["organizer_wrapper_relative_path"] is not None
            or receipt["organizer_wrapper_sha256"] is not None
        ):
            raise ValueError("STEP execution unexpectedly contains an organizer wrapper")
    discovery_relative = receipt["entry_discovery_relative_path"]
    if discovery_relative is None:
        if receipt["entry_discovery_sha256"] is not None:
            raise ValueError("missing entry discovery report has a hash")
        discovery = None
    else:
        discovery_path = root.joinpath(
            *PurePosixPath(str(discovery_relative)).parts
        ).resolve(strict=True)
        if str(discovery_relative) not in expected_paths or not discovery_path.is_relative_to(root):
            raise ValueError("entry discovery report is not tracked")
        discovery = json.loads(discovery_path.read_text(encoding="utf-8"))
        if not isinstance(discovery, dict):
            raise ValueError("entry discovery report must contain an object")
        _verify_embedded_hash(discovery, label="entry discovery report")
        if (
            discovery.get("schema") != ENTRY_DISCOVERY_SCHEMA
            or discovery.get("backend_id") != backend_id
            or discovery.get("sha256") != receipt["entry_discovery_sha256"]
            or discovery.get("uses_ai") is not False
            or discovery.get("uses_ground_truth") is not False
        ):
            raise ValueError("entry discovery report binding mismatch")
        selected = discovery.get("selected")
        if (
            source_manifest is None
            or not isinstance(selected, Mapping)
            or str(selected.get("builder_relative_path"))
            not in {str(row["path"]) for row in source_manifest["files"]}
        ):
            raise ValueError("entry discovery builder is not in the frozen source tree")
        if receipt["organizer_wrapper_relative_path"] is not None:
            with tempfile.TemporaryDirectory(
                prefix="mate-cad-wrapper-validation-"
            ) as raw_wrapper:
                expected_wrapper = Path(raw_wrapper) / "organizer-entry.py"
                write_organizer_wrapper(expected_wrapper, discovery)
                observed_wrapper = root / str(receipt["organizer_wrapper_relative_path"])
                if expected_wrapper.read_bytes() != observed_wrapper.read_bytes():
                    raise ValueError("organizer entry wrapper differs from discovery report")
    if backend_id == "step" and discovery is not None:
        raise ValueError("STEP execution unexpectedly contains entry discovery")
    capabilities = resolve_full_assembly_backend_capabilities(backend_id, None)
    if (
        receipt["capability_policy_sha256"] != capabilities["sha256"]
        or receipt["capability_vector"] != capabilities["capabilities"]
    ):
        raise ValueError("public execution backend capability binding mismatch")
    given_parts_provenance: dict[str, Any] | None = None
    with tempfile.TemporaryDirectory(prefix="mate-cad-public-validation-") as raw_task:
        _case, task, _case_dir, validation = _task_pack(
            data_root=data,
            dataset_id=dataset_id,
            case_id=case_id,
            task_id=task_id,
            destination=Path(raw_task),
        )
        if (
            receipt["derived_public_task_sha256"] != task["sha256"]
            or receipt["derived_public_pack_sha256"] != validation["public_sha256"]
        ):
            raise ValueError("public execution derived-task binding mismatch")
        supplied = [
            str(asset["sha256"])
            for asset in task["assets"]
            if asset["mime_type"] == "model/step"
        ]
        status = receipt.get("status")
        adapter_path = root / "adapter-receipt.json"
        submission = root / "submission"
        if adapter_path.is_file():
            adapter = json.loads(adapter_path.read_text(encoding="utf-8"))
            if not isinstance(adapter, dict):
                raise ValueError("adapter receipt must contain an object")
            _verify_embedded_hash(adapter, label="adapter receipt")
            expected_candidate_sha256 = receipt["organizer_wrapper_sha256"]
            if backend_id == "step":
                if source_manifest is None:
                    raise ValueError("STEP adapter receipt has no artifact manifest")
                expected_candidate_sha256 = source_manifest["files"][0]["sha256"]
            expected_adapter = {
                "case_id": case_id,
                "backend_id": backend_id,
                "evaluation_profile": receipt["evaluation_profile"],
                "candidate_sha256": expected_candidate_sha256,
                "public_pack_sha256": receipt["derived_public_pack_sha256"],
                "task_sha256": receipt["derived_public_task_sha256"],
                "capability_policy_sha256": receipt["capability_policy_sha256"],
            }
            if any(adapter.get(key) != value for key, value in expected_adapter.items()):
                raise ValueError("public execution adapter receipt binding mismatch")
            if receipt["adapter_receipt_sha256"] != adapter["sha256"]:
                raise ValueError("public execution adapter receipt hash binding mismatch")
        else:
            adapter = None
        if status == "success":
            if (
                receipt["failure"] is not None
                or adapter is None
                or adapter.get("status") != "success"
                or source_manifest is None
                or (backend_id != "step" and discovery is None)
                or (backend_id == "step" and discovery is not None)
            ):
                raise ValueError("successful public execution has inconsistent receipts")
            track, _modality = _task_condition(task_id)
            submission_validation = validate_full_assembly_case_submission(
                submission,
                expected_case_id=case_id,
                track=track,
                evaluation_profile=str(receipt["evaluation_profile"]),
                supplied_geometry_hashes=supplied,
            )
            given_parts_provenance = submission_validation["given_parts_provenance"]
        elif status == "failure":
            failure = receipt.get("failure")
            if (
                not isinstance(failure, Mapping)
                or set(failure) != {"code", "stage", "owner", "message"}
                or failure.get("owner")
                not in {"candidate", "adapter", "candidate-or-adapter", "infrastructure"}
                or submission.exists()
            ):
                raise ValueError("failed public execution has inconsistent output")
            if adapter is None:
                if failure.get("code") not in {
                    "entry-discovery-failed",
                    "invalid-step-artifact",
                    "invalid-source-tree",
                    "missing-candidate",
                    "unsupported-capability",
                }:
                    raise ValueError("failure without adapter receipt is not a valid preflight")
                if failure.get("code") in {
                    "missing-candidate",
                    "invalid-source-tree",
                    "invalid-step-artifact",
                }:
                    if expected_paths or source_manifest is not None or discovery is not None:
                        raise ValueError("source-free preflight unexpectedly retained files")
                if failure.get("code") in {
                    "entry-discovery-failed",
                    "unsupported-capability",
                } and source_manifest is None:
                    raise ValueError("source-bound preflight has no participant source manifest")
                if failure.get("code") == "entry-discovery-failed" and discovery is not None:
                    raise ValueError("failed entry discovery unexpectedly retained a report")
                if failure.get("code") == "unsupported-capability" and discovery is not None:
                    raise ValueError("unsupported backend unexpectedly ran entry discovery")
                if receipt["organizer_wrapper_relative_path"] is not None:
                    raise ValueError("preflight failure unexpectedly created an adapter wrapper")
                unsupported = [
                    name
                    for name in required_capabilities
                    if capabilities["capabilities"][name] != "certified"
                ]
                if failure.get("code") == "unsupported-capability" and not unsupported:
                    raise ValueError("unsupported-capability preflight has no unsupported feature")
            else:
                if source_manifest is None or (
                    backend_id != "step" and discovery is None
                ):
                    raise ValueError("adapter execution lacks source/discovery bindings")
                if backend_id == "step" and discovery is not None:
                    raise ValueError("STEP adapter execution unexpectedly used discovery")
                if adapter.get("status") != "failure" or adapter.get("failure") != failure:
                    raise ValueError("public execution failure differs from adapter receipt")
        else:
            raise ValueError("public execution status is invalid")
    return {
        "valid": True,
        "dataset_id": dataset_id,
        "case_id": case_id,
        "task_id": task_id,
        "backend_id": backend_id,
        "evaluation_profile": receipt["evaluation_profile"],
        "status": status,
        "receipt_sha256": receipt["sha256"],
        "given_parts_provenance": given_parts_provenance,
    }


def summary_dict(summary: PublicExecutionSummary) -> dict[str, Any]:
    return asdict(summary)


__all__ = [
    "PUBLIC_EXECUTION_RECEIPT_SCHEMA",
    "STEP_ARTIFACT_MANIFEST_SCHEMA",
    "PublicExecutionSummary",
    "default_adapter_command",
    "run_published_case",
    "summary_dict",
    "validate_public_execution",
]
