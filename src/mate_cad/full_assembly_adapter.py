"""Official code-to-Full-Assembly execution boundary for arbitrary CAD backends."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .full_assembly_capabilities import resolve_full_assembly_backend_capabilities
from .full_assembly_evaluation import (
    FULL_ASSEMBLY_EVALUATION_PROFILES,
    FULL_ASSEMBLY_STRUCTURED_PROFILE,
    validate_full_assembly_case_submission,
)
from .full_assembly_protocol import validate_full_assembly_task_pack

FULL_ASSEMBLY_ADAPTER_REQUEST_SCHEMA = "mate-cad-full-assembly-code-adapter-request-1.2"
FULL_ASSEMBLY_ADAPTER_RESPONSE_SCHEMA = "mate-cad-full-assembly-code-adapter-response-1.2"
FULL_ASSEMBLY_ADAPTER_RECEIPT_SCHEMA = "mate-cad-full-assembly-code-adapter-receipt-1.2"
MAX_CANDIDATE_BYTES = 2_000_000
MAX_STEP_ARTIFACT_BYTES = 512 * 1024 * 1024
MAX_ADAPTER_RESPONSE_BYTES = 1_000_000
_RESPONSE_MARKER = "MATE_CAD_FULL_ASSEMBLY_RESPONSE="


class ExternalAdapterError(RuntimeError):
    """The CAD adapter response does not conform to the execution protocol."""


@dataclass(frozen=True)
class FullAssemblyAdapterRunSummary:
    case_id: str
    backend_id: str
    evaluation_profile: str
    status: str
    adapter_version: str
    output_directory: str | None
    receipt_sha256: str
    assembly_sha256: str | None
    geometry_sha256: tuple[str, ...]
    failure_code: str | None


class _FullAssemblyAttemptFailure(RuntimeError):
    def __init__(self, code: str, stage: str, owner: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.owner = owner
        self.message = message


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


def _captured_bytes(value: str | bytes | None) -> bytes:
    if value is None:
        return b""
    if isinstance(value, bytes):
        return value
    return value.encode("utf-8", errors="replace")


def _read_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON object {path.name}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path.name}")
    return payload


def _write_object(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _identifier(value: str, *, name: str) -> str:
    result = str(value).strip()
    if not result or any(
        not (character.isascii() and (character.isalnum() or character in "-_."))
        for character in result
    ):
        raise ValueError(f"{name} must be a non-empty portable identifier")
    return result


def _safe_relative(value: Any, *, name: str) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"{name} must be a canonical contained POSIX path")
    return path


def _contained(root: Path, relative: PurePosixPath) -> Path:
    candidate = root.joinpath(*relative.parts).resolve(strict=True)
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError("Full-Assembly task path escapes its public pack") from error
    return candidate


def _environment(environment_keys: Sequence[str]) -> dict[str, str]:
    baseline = {
        "COMSPEC",
        "PATH",
        "PATHEXT",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "WINDIR",
    }
    requested = {str(key).strip().upper() for key in environment_keys}
    if "" in requested:
        raise ValueError("adapter environment key names must not be empty")
    allowed = baseline | requested
    result = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    result.update(
        {
            "PYTHONHASHSEED": "0",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
    )
    return result


def _command(arguments: Sequence[str]) -> tuple[str, ...]:
    result = tuple(
        sys.executable if value == "CURRENT_PYTHON" else str(value) for value in arguments
    )
    if not result or not all(result):
        raise ValueError("adapter command must contain non-empty arguments")
    return result


def _task(pack_root: Path, case_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    validate_full_assembly_task_pack(pack_root)
    public_root = pack_root / "public"
    manifest = _read_object(public_root / "manifest.json")
    entry = next(
        (row for row in manifest["cases"] if str(row.get("case_id")) == case_id),
        None,
    )
    if not isinstance(entry, Mapping):
        raise ValueError(f"Full-Assembly task pack contains no case {case_id}")
    task_path = _contained(
        public_root, _safe_relative(entry.get("task"), name="Full-Assembly public task path")
    )
    task = _read_object(task_path)
    if task.get("sha256") != entry.get("task_sha256"):
        raise ValueError("Full-Assembly public task hash binding mismatch")
    return manifest, task


def _resolved_assets(
    pack_root: Path,
    task: Mapping[str, Any],
    bindings: Mapping[str, str | Path],
) -> list[dict[str, Any]]:
    public_root = pack_root / "public"
    result: list[dict[str, Any]] = []
    for row in task["assets"]:
        role = str(row["role"])
        if row.get("delivery", "embedded") == "embedded":
            path = _contained(
                public_root,
                _safe_relative(row.get("file"), name=f"Full-Assembly asset {role}"),
            )
        else:
            keys = (role, str(row.get("asset_id")), str(row.get("sha256")))
            selected = next((bindings[key] for key in keys if key in bindings), None)
            if selected is None:
                raise ValueError(f"content-addressed Full-Assembly asset has no binding: {role}")
            path = Path(selected).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"Full-Assembly asset binding is not a file: {role}")
        digest = _file_sha(path)
        if digest != row.get("sha256") or path.stat().st_size != int(row.get("bytes", -1)):
            raise ValueError(f"Full-Assembly asset binding hash/size mismatch: {role}")
        result.append(
            {
                "role": role,
                "path": str(path),
                "mime_type": str(row["mime_type"]),
                "sha256": digest,
                "bytes": path.stat().st_size,
            }
        )
    return result


def _adapter_response(payload: Any, *, case_id: str, backend_id: str) -> dict[str, Any]:
    required = {
        "schema",
        "case_id",
        "backend_id",
        "evaluation_profile",
        "adapter_version",
        "status",
        "diagnostics",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ExternalAdapterError("Full-Assembly code adapter returned an invalid response schema")
    if (
        payload["schema"] != FULL_ASSEMBLY_ADAPTER_RESPONSE_SCHEMA
        or payload["case_id"] != case_id
        or payload["backend_id"] != backend_id
        or payload["evaluation_profile"] not in FULL_ASSEMBLY_EVALUATION_PROFILES
        or payload["status"] != "ok"
    ):
        raise ExternalAdapterError("Full-Assembly code adapter response binding/status mismatch")
    _identifier(payload["adapter_version"], name="adapter_version")
    diagnostics = payload["diagnostics"]
    if not isinstance(diagnostics, list) or not all(isinstance(item, str) for item in diagnostics):
        raise ExternalAdapterError("Full-Assembly code adapter diagnostics must be a string array")
    return payload


def run_full_assembly_code_adapter(
    task_pack: str | Path,
    case_id: str,
    candidate_file: str | Path,
    output_directory: str | Path,
    receipt_file: str | Path,
    *,
    backend_id: str,
    evaluation_profile: str = FULL_ASSEMBLY_STRUCTURED_PROFILE,
    adapter_command: Sequence[str],
    asset_bindings: Mapping[str, str | Path] | None = None,
    timeout_seconds: float = 300.0,
    cwd: str | Path | None = None,
    environment_keys: Sequence[str] = (),
    capability_policy: str | Path | Mapping[str, Any] | None = None,
    on_process_error: Callable[[str], None] | None = None,
    cad_step_trace_path: Path | None = None,
) -> FullAssemblyAdapterRunSummary:
    """Execute one trusted backend adapter and validate its real Full-Assembly files.

    The adapter command may execute arbitrary model-generated CAD code.  It is
    responsible only for translating its native result to the canonical case
    directory; this runner supplies public inputs, verifies every output byte,
    and records a hash-bound receipt.

    The optional callback receives a bounded, untrusted stderr tail outside
    the receipt. Callers must filter it before exposing it to an agent.
    """

    case_id = _identifier(case_id, name="case_id")
    backend_id = _identifier(backend_id, name="backend_id")
    if evaluation_profile not in FULL_ASSEMBLY_EVALUATION_PROFILES:
        raise ValueError("unknown Full-Assembly evaluation profile")
    timeout = float(timeout_seconds)
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("adapter timeout must be finite and positive")
    pack_root = Path(task_pack).expanduser().resolve(strict=True)
    candidate = Path(candidate_file).expanduser().resolve(strict=True)
    candidate_limit = (
        MAX_STEP_ARTIFACT_BYTES if backend_id == "step" else MAX_CANDIDATE_BYTES
    )
    if not candidate.is_file() or candidate.stat().st_size > candidate_limit:
        raise ValueError("candidate must be a file within the official size limit")
    target = Path(output_directory).expanduser().resolve()
    receipt_path = Path(receipt_file).expanduser().resolve()
    if target.exists() or receipt_path.exists():
        raise FileExistsError("Full-Assembly adapter output or receipt already exists")
    if target == receipt_path or target in receipt_path.parents:
        raise ValueError("adapter receipt must be outside the canonical case directory")
    manifest, task = _task(pack_root, case_id)
    assets = _resolved_assets(pack_root, task, asset_bindings or {})
    command = _command(adapter_command)
    capabilities = resolve_full_assembly_backend_capabilities(backend_id, capability_policy)
    capability_sha256 = str(capabilities["sha256"])
    adapter_command_sha256 = hashlib.sha256(_canonical({"command": command})).hexdigest()
    staging = target.with_name(f".{target.name}.adapter-running")
    if staging.exists():
        raise FileExistsError(f"stale Full-Assembly adapter staging directory exists: {staging}")
    staging.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    request = {
        "schema": FULL_ASSEMBLY_ADAPTER_REQUEST_SCHEMA,
        "case_id": case_id,
        "backend_id": backend_id,
        "evaluation_profile": evaluation_profile,
        "participant_contract": {
            "submitted_artifact": (
                "assembly STEP artifact" if backend_id == "step" else "CAD source code"
            ),
            "adapter_derived_artifacts": [
                "assembly.json",
                "replay.py",
                "parts/*.step",
            ],
            "participant_must_not_hand_author_canonical_bundle": True,
        },
        "organizer_capability_policy": {
            "sha256": capability_sha256,
            "capabilities": capabilities["capabilities"],
            "supported_joint_types": capabilities["supported_joint_types"],
            "supported_drive_joint_types": capabilities["supported_drive_joint_types"],
        },
        "public_pack_sha256": manifest["sha256"],
        "task": task,
        "assets": assets,
        "candidate": {
            "path": str(candidate),
            "sha256": _file_sha(candidate),
            "bytes": candidate.stat().st_size,
        },
        "output_directory": str(staging),
    }
    completed: subprocess.CompletedProcess[str] | None = None
    stdout_bytes = b""
    stderr_bytes = b""
    timed_out = False
    response: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None
    failure: _FullAssemblyAttemptFailure | None = None
    diagnostics: list[str] = []
    try:
        try:
            adapter_environment = _environment(environment_keys)
            if cad_step_trace_path is not None:
                adapter_environment["CAD_STEP_TRACE_PATH"] = str(cad_step_trace_path.resolve())
            completed = subprocess.run(
                command,
                input=_canonical(request).decode("utf-8"),
                cwd=Path(cwd).resolve() if cwd is not None else None,
                env=adapter_environment,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
                check=False,
                shell=False,
            )
            stdout_bytes = _captured_bytes(completed.stdout)
            stderr_bytes = _captured_bytes(completed.stderr)
        except subprocess.TimeoutExpired as error:
            timed_out = True
            stdout_bytes = _captured_bytes(error.stdout)
            stderr_bytes = _captured_bytes(error.stderr)
            raise _FullAssemblyAttemptFailure(
                "timeout",
                "execution",
                "candidate-or-adapter",
                f"Full-Assembly code adapter exceeded {timeout:g} seconds",
            ) from error
        except OSError as error:
            raise _FullAssemblyAttemptFailure(
                "process-start-failure",
                "execution",
                "infrastructure",
                "Full-Assembly code adapter could not start",
            ) from error
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout)[-1000:].strip()
            raise _FullAssemblyAttemptFailure(
                "invalid-step-artifact" if backend_id == "step" else "process-crash",
                "execution",
                "candidate" if backend_id == "step" else "candidate-or-adapter",
                (
                    "STEP artifact normalization failed"
                    + (f": {detail}" if detail else "")
                    if backend_id == "step"
                    else f"Full-Assembly code adapter exited {completed.returncode}"
                ),
            )
        if len(stdout_bytes) > MAX_ADAPTER_RESPONSE_BYTES:
            raise _FullAssemblyAttemptFailure(
                "oversized-response",
                "response",
                "adapter",
                "Full-Assembly code adapter response is oversized",
            )
        if len(stderr_bytes) > MAX_ADAPTER_RESPONSE_BYTES:
            raise _FullAssemblyAttemptFailure(
                "oversized-stderr",
                "response",
                "candidate-or-adapter",
                "Full-Assembly code adapter stderr is oversized",
            )
        marked = [
            line.removeprefix(_RESPONSE_MARKER)
            for line in completed.stdout.splitlines()
            if line.startswith(_RESPONSE_MARKER)
        ]
        if len(marked) != 1:
            raise _FullAssemblyAttemptFailure(
                "missing-or-duplicate-response",
                "response",
                "adapter",
                "Full-Assembly code adapter returned no unique marked response",
            )
        try:
            raw_response = json.loads(marked[0])
        except json.JSONDecodeError as error:
            raise _FullAssemblyAttemptFailure(
                "invalid-response-json",
                "response",
                "adapter",
                "Full-Assembly code adapter returned invalid JSON",
            ) from error
        try:
            response = _adapter_response(
                raw_response,
                case_id=case_id,
                backend_id=backend_id,
            )
        except (ExternalAdapterError, ValueError) as error:
            raise _FullAssemblyAttemptFailure(
                "invalid-response-schema",
                "response",
                "adapter",
                str(error),
            ) from error
        if response["evaluation_profile"] != evaluation_profile:
            raise _FullAssemblyAttemptFailure(
                "response-profile-mismatch",
                "response",
                "adapter",
                "Full-Assembly code adapter response profile mismatch",
            )
        if response["adapter_version"] != capabilities["adapter_version"]:
            raise _FullAssemblyAttemptFailure(
                "response-version-mismatch",
                "response",
                "adapter",
                "Full-Assembly code adapter version differs from organizer capability policy",
            )
        diagnostics = list(response["diagnostics"])
        missing = [
            name
            for name in ("assembly.json", "replay.py", "parts")
            if not (staging / name).exists()
        ]
        if missing:
            raise _FullAssemblyAttemptFailure(
                "missing-canonical-output",
                "output",
                "candidate-or-adapter",
                "Full-Assembly adapter omitted required canonical output: " + ", ".join(missing),
            )
        supplied = [row["sha256"] for row in assets if row["mime_type"] == "model/step"]
        try:
            validation = validate_full_assembly_case_submission(
                staging,
                expected_case_id=case_id,
                track=str(manifest["track"]),
                evaluation_profile=evaluation_profile,
                supplied_geometry_hashes=supplied,
            )
        except Exception as error:
            raise _FullAssemblyAttemptFailure(
                "invalid-canonical-output",
                "output-validation",
                "candidate-or-adapter",
                f"canonical output validation failed: {error}",
            ) from error
    except _FullAssemblyAttemptFailure as error:
        failure = error
    except Exception as error:  # preserve a post-preflight attempt on unexpected runner errors
        failure = _FullAssemblyAttemptFailure(
            "runner-internal-error",
            "runner",
            "infrastructure",
            f"unexpected runner error: {type(error).__name__}: {error}",
        )

    process = {
        "started": completed is not None or timed_out,
        "timed_out": timed_out,
        "return_code": completed.returncode if completed is not None else None,
        "stdout_sha256": hashlib.sha256(stdout_bytes).hexdigest(),
        "stdout_bytes": len(stdout_bytes),
        "stderr_sha256": hashlib.sha256(stderr_bytes).hexdigest(),
        "stderr_bytes": len(stderr_bytes),
    }
    if validation is not None:
        program = _read_object(staging / "assembly.json")
        movable = [joint for joint in program["joints"] if joint["joint_type"] != "fixed"]
        limited = [
            joint
            for joint in movable
            if isinstance(joint.get("motion"), Mapping)
            and bool(joint["motion"].get("coordinate_limits"))
        ]
        extraction = {
            "canonical_validation": "passed",
            "part_brep": {"state": "passed", "observed_count": validation["part_count"]},
            "occurrence_hierarchy": {
                "state": "passed",
                "observed_count": validation["occurrence_count"],
            },
            "joint_semantics": {
                "state": (
                    "unsupported"
                    if capabilities["capabilities"]["joint_semantics_export"] == "unsupported"
                    else "passed"
                ),
                "observed_count": validation["joint_count"],
            },
            "drive_limits": {
                "state": (
                    "unsupported"
                    if capabilities["capabilities"]["drive_limit_export"] == "unsupported"
                    else "passed"
                ),
                "movable_joint_count": len(movable),
                "limited_joint_count": len(limited),
            },
        }
        files = [
            {
                "path": path.relative_to(staging).as_posix(),
                "sha256": _file_sha(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(item for item in staging.rglob("*") if item.is_file())
        ]
    else:
        extraction = {
            "canonical_validation": (
                "failed" if failure and failure.stage.startswith("output") else "not-reached"
            ),
            "part_brep": {"state": "not-reached", "observed_count": None},
            "occurrence_hierarchy": {"state": "not-reached", "observed_count": None},
            "joint_semantics": {"state": "not-reached", "observed_count": None},
            "drive_limits": {
                "state": "not-reached",
                "movable_joint_count": None,
                "limited_joint_count": None,
            },
        }
        files = []
    receipt_body = {
        "schema": FULL_ASSEMBLY_ADAPTER_RECEIPT_SCHEMA,
        "case_id": case_id,
        "backend_id": backend_id,
        "evaluation_profile": evaluation_profile,
        "status": "success" if validation is not None else "failure",
        "adapter_version": capabilities["adapter_version"],
        "adapter_command_sha256": adapter_command_sha256,
        "candidate_sha256": request["candidate"]["sha256"],
        "public_pack_sha256": manifest["sha256"],
        "task_sha256": task["sha256"],
        "capability_policy_sha256": capability_sha256,
        "capability_vector": capabilities["capabilities"],
        "supported_joint_types": capabilities["supported_joint_types"],
        "supported_drive_joint_types": capabilities["supported_drive_joint_types"],
        "process": process,
        "extraction": extraction,
        "assembly_sha256": (validation["submission_sha256"] if validation is not None else None),
        "geometry_sha256": validation["geometry_hashes"] if validation is not None else [],
        "files": files,
        "diagnostics": diagnostics,
        "failure": (
            None
            if failure is None
            else {
                "code": failure.code,
                "stage": failure.stage,
                "owner": failure.owner,
                "message": failure.message,
            }
        ),
    }
    receipt = {**receipt_body, "sha256": _sha(receipt_body)}
    if validation is not None:
        staging.replace(target)
    else:
        shutil.rmtree(staging, ignore_errors=True)
    _write_object(receipt_path, receipt)
    if on_process_error is not None and failure is not None and failure.code == "process-crash":
        on_process_error(stderr_bytes[-16_384:].decode("utf-8", errors="replace"))
    return FullAssemblyAdapterRunSummary(
        case_id=case_id,
        backend_id=backend_id,
        evaluation_profile=evaluation_profile,
        status=str(receipt["status"]),
        adapter_version=str(capabilities["adapter_version"]),
        output_directory=str(target) if validation is not None else None,
        receipt_sha256=receipt["sha256"],
        assembly_sha256=(str(validation["submission_sha256"]) if validation is not None else None),
        geometry_sha256=(tuple(validation["geometry_hashes"]) if validation is not None else ()),
        failure_code=failure.code if failure is not None else None,
    )


def summary_dict(summary: FullAssemblyAdapterRunSummary) -> dict[str, Any]:
    return asdict(summary)


__all__ = [
    "FULL_ASSEMBLY_ADAPTER_RECEIPT_SCHEMA",
    "FULL_ASSEMBLY_ADAPTER_REQUEST_SCHEMA",
    "FULL_ASSEMBLY_ADAPTER_RESPONSE_SCHEMA",
    "FullAssemblyAdapterRunSummary",
    "run_full_assembly_code_adapter",
    "summary_dict",
]
