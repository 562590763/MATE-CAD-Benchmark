"""Case-centric public execution and scoring for Functional Synthesis.

Functional cases differ from reference-geometry assembly tasks: candidate code
must expose ``build(parameters, drives)`` because the evaluator rebuilds and
drives the mechanism at many deterministic intervention points.  This module
binds the mature isolated behavior evaluator to the current ``data/`` release
without reintroducing the historical public/private package layout.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .adapters.simplecad_constraint_suite import validate_simplecadapi_certified_install
from .compiler import build_functional_synthesis_catalog, get_compiled_case
from .functional_quality import FUNCTIONAL_QUALITY_METRIC, response_quality
from .generation.public_runner import MAX_CANDIDATE_SOURCE_BYTES, IsolatedProcessEvaluator
from .published_data import file_sha256, load_published_case

FUNCTIONAL_EXECUTION_SCHEMA = "mate-cad-functional-execution-1.1"
FUNCTIONAL_SCORE_SCHEMA = "mate-cad-functional-score-1.1"
FUNCTIONAL_EVALUATOR_ID = "compiled-functional-synthesis-2.0"


@dataclass(frozen=True)
class FunctionalExecutionSummary:
    case_id: str
    status: str
    passed: bool
    output_directory: str
    receipt_sha256: str
    error: str | None


@dataclass(frozen=True)
class FunctionalScoreSummary:
    case_id: str
    functional_quality: float | None
    functional_success: bool
    output_directory: str
    score_sha256: str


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


def _write_new_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(path)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {label}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain one object")
    return payload


def _verify_embedded_hash(payload: Mapping[str, Any], *, label: str) -> None:
    body = dict(payload)
    stored = body.pop("sha256", None)
    if not isinstance(stored, str) or stored != hashlib.sha256(_canonical(body)).hexdigest():
        raise ValueError(f"{label} SHA-256 mismatch")


def _release_binding(data_root: Path, case_id: str) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    case_dir, case = load_published_case(
        data_root,
        dataset_id="functional-synthesis",
        case_id=case_id,
    )
    if case.get("task_ids") != ["functional-synthesis"]:
        raise ValueError("published Functional Synthesis case has an invalid task binding")
    provenance = case.get("provenance")
    source_id = provenance.get("source_case_id") if isinstance(provenance, Mapping) else None
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("published Functional Synthesis case has no compiler provenance")
    contract = _read_object(case_dir / "contract.json", label="functional contract")
    compiled = get_compiled_case(source_id).contract.to_dict()
    compiled["case_id"] = case_id
    if _canonical(contract) != _canonical(compiled):
        raise ValueError("published functional contract differs from its executable compiler case")
    catalog = build_functional_synthesis_catalog()
    catalog_case = next((row for row in catalog.cases if row.case_id == source_id), None)
    if catalog_case is None:
        raise ValueError("functional compiler catalog does not contain the published case")
    return (
        case_dir,
        case,
        {
            "source_case_id": source_id,
            "catalog_sha256": catalog.sha256,
            "evaluation": dict(catalog.evaluation),
        },
    )


def run_functional_case(
    *,
    data_root: str | Path,
    case_id: str,
    candidate_file: str | Path,
    output_directory: str | Path,
    timeout_seconds: float = 300.0,
    run_process: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    scratch_directory: Path | None = None,
) -> FunctionalExecutionSummary:
    """Evaluate one standalone parameterized SimpleCADAPI candidate."""

    timeout = float(timeout_seconds)
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("timeout_seconds must be finite and positive")
    data = Path(data_root).expanduser().resolve(strict=True)
    candidate_input = Path(candidate_file).expanduser()
    candidate_is_symlink = candidate_input.is_symlink()
    candidate = candidate_input.resolve()
    case_dir, _case, binding = _release_binding(data, case_id)
    destination = Path(output_directory).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(f".{destination.name}.running")
    if staging.exists():
        raise FileExistsError(f"stale functional execution staging directory: {staging}")
    staging.mkdir()
    try:
        evaluation = dict(binding["evaluation"])
        backend_provenance = validate_simplecadapi_certified_install()
        source_bytes: bytes | None = None
        source: str | None = None
        participant_failure: dict[str, str] | None = None
        if not candidate.exists():
            participant_failure = {
                "code": "missing-candidate",
                "owner": "participant",
                "message": "no <case-id>.py candidate was submitted",
            }
        elif (
            not candidate.is_file() or candidate_is_symlink or candidate.suffix.casefold() != ".py"
        ):
            participant_failure = {
                "code": "invalid-candidate",
                "owner": "participant",
                "message": "candidate must be one regular .py file",
            }
        else:
            source_bytes = candidate.read_bytes()
            frozen = staging / "candidate.py"
            shutil.copyfile(candidate, frozen)
            if frozen.read_bytes() != source_bytes:
                raise ValueError("candidate changed while it was frozen")
            if len(source_bytes) > MAX_CANDIDATE_SOURCE_BYTES:
                participant_failure = {
                    "code": "candidate-too-large",
                    "owner": "participant",
                    "message": f"candidate source exceeds {MAX_CANDIDATE_SOURCE_BYTES} bytes",
                }
            else:
                try:
                    source = source_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    participant_failure = {
                        "code": "invalid-candidate-encoding",
                        "owner": "participant",
                        "message": "candidate must be UTF-8",
                    }

        payload: dict[str, Any] | None = None
        evaluator_error: str | None = None
        if participant_failure is None:
            assert source_bytes is not None and source is not None
            result = IsolatedProcessEvaluator(
                str(binding["source_case_id"]),
                timeout_seconds=timeout,
                run_process=run_process,
                scratch_directory=scratch_directory,
            ).evaluate(source, **evaluation)
            evaluator_error = result.error
            if result.payload is not None:
                payload = dict(result.payload)
                if payload.get("case_id") != binding["source_case_id"]:
                    raise RuntimeError("functional evaluator returned a different compiler case")
                payload["compiler_case_id"] = payload.pop("case_id")
                payload["case_id"] = case_id
            if payload is None:
                participant_failure = {
                    "code": "candidate-evaluation-failed",
                    "owner": "participant",
                    "message": evaluator_error or "candidate produced no functional result",
                }
            elif not bool(payload.get("passed")):
                participant_failure = {
                    "code": "functional-requirements-failed",
                    "owner": "participant",
                    "message": "one or more deterministic functional checks failed",
                }

        passed = bool(payload and payload.get("passed"))
        status = "passed" if passed else "failed"
        benchmark_path = data / "benchmark.json"
        dataset_path = data / "functional-synthesis" / "dataset.json"
        case_path = case_dir / "case.json"
        contract_path = case_dir / "contract.json"
        body = {
            "schema": FUNCTIONAL_EXECUTION_SCHEMA,
            "dataset_id": "functional-synthesis",
            "case_id": case_id,
            "task_id": "functional-synthesis",
            "backend_id": "simplecadapi",
            "backend_version": backend_provenance["certification_version"],
            "backend_source_commit": backend_provenance["commit"],
            "evaluator_id": FUNCTIONAL_EVALUATOR_ID,
            "benchmark_sha256": file_sha256(benchmark_path),
            "dataset_manifest_sha256": file_sha256(dataset_path),
            "case_json_sha256": file_sha256(case_path),
            "contract_sha256": file_sha256(contract_path),
            "compiler_catalog_sha256": binding["catalog_sha256"],
            "compiler_case_id": binding["source_case_id"],
            "evaluation": evaluation,
            "candidate_relative_path": "candidate.py" if source_bytes is not None else None,
            "candidate_bytes": len(source_bytes) if source_bytes is not None else None,
            "candidate_sha256": (
                hashlib.sha256(source_bytes).hexdigest() if source_bytes is not None else None
            ),
            "status": status,
            "passed": passed,
            "failure": participant_failure,
            "error": evaluator_error,
            "result": payload,
        }
        receipt = _with_hash(body)
        _write_new_json(staging / "receipt.json", receipt)
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return FunctionalExecutionSummary(
        case_id=case_id,
        status=status,
        passed=passed,
        output_directory=str(destination),
        receipt_sha256=str(receipt["sha256"]),
        error=(participant_failure["message"] if participant_failure is not None else None),
    )


def validate_functional_execution(
    execution_directory: str | Path,
    *,
    data_root: str | Path,
) -> dict[str, Any]:
    root = Path(execution_directory).expanduser().resolve(strict=True)
    data = Path(data_root).expanduser().resolve(strict=True)
    receipt = _read_object(root / "receipt.json", label="functional execution receipt")
    _verify_embedded_hash(receipt, label="functional execution receipt")
    expected_fields = {
        "schema",
        "dataset_id",
        "case_id",
        "task_id",
        "backend_id",
        "backend_version",
        "backend_source_commit",
        "evaluator_id",
        "benchmark_sha256",
        "dataset_manifest_sha256",
        "case_json_sha256",
        "contract_sha256",
        "compiler_catalog_sha256",
        "compiler_case_id",
        "evaluation",
        "candidate_relative_path",
        "candidate_bytes",
        "candidate_sha256",
        "status",
        "passed",
        "failure",
        "error",
        "result",
        "sha256",
    }
    if set(receipt) != expected_fields or receipt.get("schema") != FUNCTIONAL_EXECUTION_SCHEMA:
        raise ValueError("unsupported or malformed functional execution receipt")
    if (
        receipt.get("dataset_id") != "functional-synthesis"
        or receipt.get("task_id") != "functional-synthesis"
        or receipt.get("backend_id") != "simplecadapi"
        or receipt.get("evaluator_id") != FUNCTIONAL_EVALUATOR_ID
    ):
        raise ValueError("functional execution identity mismatch")
    backend_provenance = validate_simplecadapi_certified_install()
    if (
        receipt.get("backend_version") != backend_provenance["certification_version"]
        or receipt.get("backend_source_commit") != backend_provenance["commit"]
    ):
        raise ValueError("functional execution uses a different SimpleCADAPI revision")
    case_id = str(receipt["case_id"])
    case_dir, _case, binding = _release_binding(data, case_id)
    expected = {
        "benchmark_sha256": file_sha256(data / "benchmark.json"),
        "dataset_manifest_sha256": file_sha256(data / "functional-synthesis/dataset.json"),
        "case_json_sha256": file_sha256(case_dir / "case.json"),
        "contract_sha256": file_sha256(case_dir / "contract.json"),
        "compiler_catalog_sha256": binding["catalog_sha256"],
        "compiler_case_id": binding["source_case_id"],
        "evaluation": binding["evaluation"],
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("functional execution is bound to different release data")
    candidate_relative = receipt.get("candidate_relative_path")
    if candidate_relative is None:
        if (
            receipt.get("candidate_bytes") is not None
            or receipt.get("candidate_sha256") is not None
        ):
            raise ValueError("absent functional candidate has inconsistent metadata")
        expected_files = {"receipt.json"}
    elif candidate_relative == "candidate.py":
        candidate = root / "candidate.py"
        if (
            not candidate.is_file()
            or candidate.is_symlink()
            or candidate.stat().st_size != receipt.get("candidate_bytes")
            or file_sha256(candidate) != receipt.get("candidate_sha256")
        ):
            raise ValueError("frozen functional candidate differs from its receipt")
        expected_files = {"candidate.py", "receipt.json"}
    else:
        raise ValueError("functional candidate path is invalid")
    if {path.name for path in root.iterdir()} != expected_files:
        raise ValueError("functional execution contains unexpected files")
    result = receipt.get("result")
    passed = bool(isinstance(result, Mapping) and result.get("passed"))
    failure = receipt.get("failure")
    if (
        receipt.get("passed") is not passed
        or receipt.get("status") != ("passed" if passed else "failed")
        or (receipt.get("error") is not None and result is not None)
        or (passed and failure is not None)
        or (not passed and not isinstance(failure, Mapping))
    ):
        raise ValueError("functional execution outcome is internally inconsistent")
    if isinstance(failure, Mapping) and (
        set(failure) != {"code", "owner", "message"}
        or failure.get("owner") != "participant"
        or not all(isinstance(failure.get(key), str) and failure.get(key) for key in failure)
    ):
        raise ValueError("functional execution failure record is invalid")
    if isinstance(result, Mapping) and (
        result.get("case_id") != case_id
        or result.get("compiler_case_id") != binding["source_case_id"]
    ):
        raise ValueError("functional result case identity mismatch")
    return {
        "valid": True,
        "case_id": case_id,
        "status": receipt["status"],
        "passed": passed,
        "receipt_sha256": receipt["sha256"],
    }


def _bounded(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"functional result {name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"functional result {name} must be in [0, 1]")
    return result


def _score_body(receipt: Mapping[str, Any]) -> dict[str, Any]:
    result = receipt.get("result")
    if not isinstance(result, Mapping):
        check_rate = trajectory_rate = 0.0
        failure = receipt.get("failure") or {}
        quality = (
            None
            if receipt.get("error") or failure.get("code") == "candidate-evaluation-failed"
            else 0.0
        )
        public_rate = hidden_rate = 0.0
        layers: dict[str, float] = {}
    else:
        scenarios = result.get("scenarios")
        trajectories = result.get("trajectories")
        if not isinstance(scenarios, list) or not isinstance(trajectories, list):
            raise ValueError("functional result scenarios/trajectories are invalid")
        checks = [
            check
            for scenario in scenarios
            if isinstance(scenario, Mapping)
            for check in scenario.get("checks", [])
            if isinstance(check, Mapping)
        ]
        check_rate = (
            sum(bool(check.get("passed")) for check in checks) / len(checks) if checks else 0.0
        )
        trajectory_rate = _bounded(result.get("trajectory_pass_rate"), name="trajectory_pass_rate")
        public_rate = _bounded(result.get("public_pass_rate"), name="public_pass_rate")
        hidden_rate = _bounded(result.get("hidden_pass_rate"), name="hidden_pass_rate")
        raw_layers = result.get("layer_pass_rates")
        if not isinstance(raw_layers, Mapping):
            raise ValueError("functional result layer_pass_rates must be an object")
        layers = {
            str(key): _bounded(value, name=f"layer.{key}") for key, value in raw_layers.items()
        }
        contract = get_compiled_case(str(receipt["compiler_case_id"])).contract
        quality = response_quality(result, contract)
    return {
        "schema": FUNCTIONAL_SCORE_SCHEMA,
        "dataset_id": "functional-synthesis",
        "case_id": receipt["case_id"],
        "task_id": "functional-synthesis",
        "execution_receipt_sha256": receipt["sha256"],
        "candidate_sha256": receipt["candidate_sha256"],
        "functional_quality_metric": FUNCTIONAL_QUALITY_METRIC,
        "functional_quality": quality,
        "functional_success": bool(receipt["passed"]),
        "contract_check_pass_rate": check_rate,
        "public_scenario_pass_rate": public_rate,
        "hidden_scenario_pass_rate": hidden_rate,
        "trajectory_pass_rate": trajectory_rate,
        "layer_pass_rates": layers,
        "failure": receipt.get("failure"),
    }


def score_functional_execution(
    execution_directory: str | Path,
    output_directory: str | Path,
    *,
    data_root: str | Path,
) -> FunctionalScoreSummary:
    validate_functional_execution(execution_directory, data_root=data_root)
    execution = Path(execution_directory).expanduser().resolve(strict=True)
    receipt = _read_object(execution / "receipt.json", label="functional execution receipt")
    score = _with_hash(_score_body(receipt))
    destination = Path(output_directory).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    _write_new_json(destination / "score.json", score)
    return FunctionalScoreSummary(
        case_id=str(score["case_id"]),
        functional_quality=score["functional_quality"],
        functional_success=bool(score["functional_success"]),
        output_directory=str(destination),
        score_sha256=str(score["sha256"]),
    )


def validate_functional_score(
    score_directory: str | Path,
    *,
    execution_directory: str | Path,
    data_root: str | Path,
) -> dict[str, Any]:
    validate_functional_execution(execution_directory, data_root=data_root)
    execution = Path(execution_directory).expanduser().resolve(strict=True)
    score_root = Path(score_directory).expanduser().resolve(strict=True)
    if {path.name for path in score_root.iterdir()} != {"score.json"}:
        raise ValueError("functional score directory contains unexpected files")
    receipt = _read_object(execution / "receipt.json", label="functional execution receipt")
    score = _read_object(score_root / "score.json", label="functional score")
    _verify_embedded_hash(score, label="functional score")
    expected = _with_hash(_score_body(receipt))
    if score != expected:
        raise ValueError("functional score differs from deterministic recomputation")
    return {
        "valid": True,
        "case_id": score["case_id"],
        "functional_quality": score["functional_quality"],
        "functional_success": score["functional_success"],
        "score_sha256": score["sha256"],
    }


def execution_summary_dict(summary: FunctionalExecutionSummary) -> dict[str, Any]:
    return asdict(summary)


def score_summary_dict(summary: FunctionalScoreSummary) -> dict[str, Any]:
    return asdict(summary)


__all__ = [
    "FUNCTIONAL_EVALUATOR_ID",
    "FUNCTIONAL_EXECUTION_SCHEMA",
    "FUNCTIONAL_SCORE_SCHEMA",
    "FunctionalExecutionSummary",
    "FunctionalScoreSummary",
    "execution_summary_dict",
    "run_functional_case",
    "score_functional_execution",
    "score_summary_dict",
    "validate_functional_execution",
    "validate_functional_score",
]
