"""Deterministic case-centric scoring bound to public execution receipts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from simplecadapi.inspect.brep import inspect_step_rsummary

from .data.full_assembly_gt import load_full_assembly_ground_truth
from .full_assembly_evaluation import (
    FULL_ASSEMBLY_GEOMETRY_PROFILE,
    assembly_generation_succeeded,
    failed_full_assembly_case_score,
    full_assembly_quality_version,
    score_full_assembly_case,
)
from .full_assembly_evidence import (
    build_full_assembly_organizer_evidence,
    measure_part_material_volumes,
    measure_reference_assembly_diagonal,
)
from .full_assembly_geometry import InvalidCandidateMaterialBRep
from .geometry_registration import GEOMETRY_METRIC_VERSION
from .pairwise_generation_evaluation import (
    PAIRWISE_GENERATION_GEOMETRY_QUALITY_VERSION,
    PAIRWISE_GENERATION_QUALITY_VERSION,
    build_pairwise_generation_evidence,
    failed_pairwise_generation_case_score,
    score_pairwise_generation_case,
)
from .pairwise_reference_schema import FINAL_SELECTION_SCHEMA, GOLD_SCHEMA, ORGANIZER_SCHEMA, PUBLIC_SCHEMA
from .published_data import file_sha256, load_published_case
from .release_execution import validate_public_execution

PUBLIC_CASE_SCORE_SCHEMA = "mate-cad-public-case-score-1.3"


class StaleAssemblyQualityScore(ValueError):
    """The score uses an obsolete quality formula, but its measurements may be reused."""


@dataclass(frozen=True)
class PublicCaseScoreSummary:
    dataset_id: str
    case_id: str
    task_id: str
    backend_id: str
    evaluation_profile: str
    status: str
    suc_pass: bool
    aqs: float
    asr_pass: bool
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


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _complete_truth_paths(case_dir: Path, case: Mapping[str, Any]) -> dict[str, Path]:
    raw_parts = case.get("files", {}).get("parts")
    if not isinstance(raw_parts, list):
        raise ValueError("Complete case contains no indexed reference parts")
    result = {
        str(row["part_id"]): (case_dir / str(row["path"])).resolve(strict=True)
        for row in raw_parts
        if isinstance(row, Mapping)
    }
    if len(result) != len(raw_parts):
        raise ValueError("Complete reference part index is invalid")
    return result


def _candidate_material_brep_failure(submission_root: Path) -> str | None:
    """Return a deterministic candidate failure code before physical replay.

    Public execution validates the canonical bundle, but a syntactically valid
    submission may still reference an open shell, empty shape, or multi-solid
    compound. Those are participant-output failures, not scorer infrastructure
    failures, and must remain in the official denominator as zero scores.
    """

    root = submission_root.resolve(strict=True)
    payload = _read_json(root / "assembly.json")
    parts = payload.get("parts")
    if not isinstance(parts, list) or not parts:
        return "candidate-invalid-part-inventory"
    for part in parts:
        if not isinstance(part, Mapping) or not isinstance(part.get("geometry_file"), str):
            return "candidate-invalid-part-inventory"
        try:
            geometry = (root / str(part["geometry_file"])).resolve(strict=True)
            geometry.relative_to(root)
            summary = inspect_step_rsummary(geometry)
        except (OSError, ValueError):
            return "candidate-invalid-material-brep"
        if summary.get("valid") is not True or summary.get("material_body_count") != 1:
            return "candidate-invalid-material-brep"
    return None


def _score_complete(
    *,
    case_dir: Path,
    case: Mapping[str, Any],
    run_root: Path,
    run_receipt: Mapping[str, Any],
    given_parts_provenance: Mapping[str, Any] | None,
    max_surface_samples: int,
    saved_evidence: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    truth = load_full_assembly_ground_truth(
        case_dir / str(case["references"]["assembly_ground_truth"])
    )
    track = (
        "given-parts"
        if str(run_receipt["task_id"]) == "given-step-to-assembly"
        else "full-assembly"
    )

    def failure_score(code: str, owner: str) -> tuple[None, dict[str, Any]]:
        score = failed_full_assembly_case_score(
            case_id=str(run_receipt["case_id"]),
            track=track,
            evaluation_profile=str(run_receipt["evaluation_profile"]),
            ground_truth_sha256=str(truth["sha256"]),
            attempt_receipt_sha256=str(run_receipt["sha256"]),
            failure_code=code,
            failure_owner=owner,
        )
        return None, score.to_dict()

    if run_receipt["status"] == "failure":
        failure = run_receipt["failure"]
        return failure_score(str(failure["code"]), str(failure["owner"]))
    evidence = saved_evidence
    if evidence is None:
        candidate_failure = _candidate_material_brep_failure(run_root / "submission")
        if candidate_failure is not None:
            return failure_score(candidate_failure, "candidate")
        evaluation = _read_json(case_dir / str(case["references"]["evaluation_reference"]))
        constraint = evaluation.get("constraint_report")
        if not isinstance(constraint, Mapping):
            raise ValueError("Complete evaluation reference has no constraint report")
        try:
            evidence = build_full_assembly_organizer_evidence(
                run_root / "submission",
                truth,
                _complete_truth_paths(case_dir, case),
                expected_dof=int(constraint["degrees_of_freedom"]),
                trajectory_steps=int(evaluation["trajectory_steps"]),
                max_surface_samples=max_surface_samples,
                track=track,
                evaluation_profile=str(run_receipt["evaluation_profile"]),
                given_parts_input_preservation_pass=(
                    bool(given_parts_provenance.get("verified"))
                    if given_parts_provenance is not None
                    else False
                ),
            )
        except InvalidCandidateMaterialBRep:
            return failure_score("candidate-inconsistent-material-brep", "candidate")
    candidate = _read_json(run_root / "submission" / "assembly.json")
    legacy_part_volumes = None
    legacy_reference_diagonal = None
    if saved_evidence is not None and "reference_assembly_diagonal" not in evidence:
        legacy_reference_diagonal = measure_reference_assembly_diagonal(
            truth, _complete_truth_paths(case_dir, case)
        )
    if saved_evidence is not None and "part_material_volumes" not in evidence["scale_alignment"]:
        # Add only the missing per-solid volumes when refreshing archived scores.
        # The saved registration, collisions and other hash-bound evidence stay intact.
        legacy_part_volumes = {
            "predicted": measure_part_material_volumes(
                {
                    str(part["part_id"]): run_root / "submission" / str(part["geometry_file"])
                    for part in candidate["parts"]
                }
            ),
            "truth": measure_part_material_volumes(_complete_truth_paths(case_dir, case)),
        }
    score = score_full_assembly_case(
        candidate,
        truth,
        evidence,
        track=track,
        evaluation_profile=str(run_receipt["evaluation_profile"]),
        attempt_receipt_sha256=str(run_receipt["sha256"]),
        _legacy_part_volumes=legacy_part_volumes,
        _legacy_reference_diagonal=legacy_reference_diagonal,
    )
    return evidence, score.to_dict()


def _materialize_pairwise_reference(
    *,
    data_root: Path,
    case_dir: Path,
    case: Mapping[str, Any],
    output: Path,
) -> Path:
    """Derive the legacy scorer's private view from one case-centric reference."""

    case_id = str(case["case_id"])
    difficulty = str(case["difficulty"])
    published = _read_json(case_dir / str(case["references"]["assembly_ground_truth"]))
    if published.get("schema") != "mate-cad-pairwise-assembly-ground-truth-1.0":
        raise ValueError("unsupported case-centric Pairwise ground-truth schema")
    parts = published.get("parts")
    indexed = case.get("files", {}).get("parts")
    if not isinstance(parts, list) or len(parts) != 2 or not isinstance(indexed, list):
        raise ValueError("Pairwise reference must contain exactly two parts")
    index_by_id = {str(row["part_id"]): row for row in indexed if isinstance(row, Mapping)}
    public_case = output / "public" / "cases" / case_id
    organizer_case = output / "organizer" / "cases" / case_id
    public_case.mkdir(parents=True)
    organizer_case.mkdir(parents=True)
    body_hashes: dict[str, str] = {}
    for role, part in zip(("body_one", "body_two"), parts, strict=True):
        part_id = str(part["part_id"])
        row = index_by_id.get(part_id)
        if row is None or row.get("sha256") != part.get("step_sha256"):
            raise ValueError("Pairwise part index/ground-truth binding mismatch")
        source = (case_dir / str(row["path"])).resolve(strict=True)
        destination = public_case / f"{role}.step"
        shutil.copyfile(source, destination)
        digest = file_sha256(destination)
        if digest != row["sha256"]:
            raise ValueError("Pairwise reference STEP changed while copying")
        body_hashes[f"{role}.step"] = digest
    task = _with_hash(
        {
            "schema": "mate-cad-pairwise-joint-task-1.0",
            "case_id": case_id,
            "difficulty": difficulty,
        }
    )
    _write_json(public_case / "task.json", task)
    public = _with_hash(
        {
            "schema": PUBLIC_SCHEMA,
            "case_count": 1,
            "cases": [
                {
                    "case_id": case_id,
                    "difficulty": difficulty,
                    "task": f"cases/{case_id}/task.json",
                    "task_sha256": task["sha256"],
                    "bodies": {
                        name: {
                            "path": f"cases/{case_id}/{name}",
                            "sha256": digest,
                        }
                        for name, digest in body_hashes.items()
                    },
                }
            ],
        }
    )
    _write_json(output / "public" / "manifest.json", public)
    joints = published.get("joints")
    if not isinstance(joints, list) or not joints:
        raise ValueError("Pairwise case contains no joint alternative")
    normalized_joints = []
    for joint in joints:
        if not isinstance(joint, Mapping):
            raise ValueError("Pairwise joint alternative is invalid")
        normalized_joints.append(
            {
                "joint_type": joint["joint_type"],
                "side_one": joint["part_one"],
                "side_two": joint["part_two"],
                "relative_transform": joint["relative_transform"],
            }
        )
    gold = _with_hash(
        {
            "schema": GOLD_SCHEMA,
            "case_id": case_id,
            "task_sha256": task["sha256"],
            "body_sha256": body_hashes,
            "length_scale": published["length_scale"],
            "joints": normalized_joints,
        }
    )
    _write_json(organizer_case / "gold.json", gold)
    organizer = _with_hash(
        {
            "schema": ORGANIZER_SCHEMA,
            "public_manifest_sha256": public["sha256"],
            "case_count": 1,
            "cases": [
                {
                    "case_id": case_id,
                    "gold": f"cases/{case_id}/gold.json",
                    "gold_sha256": gold["sha256"],
                }
            ],
        }
    )
    _write_json(output / "organizer" / "manifest.json", organizer)
    selection = _with_hash(
        {
            "schema": FINAL_SELECTION_SCHEMA,
            "public_source_pack_manifest_sha256": public["sha256"],
            "organizer_source_pack_manifest_sha256": organizer["sha256"],
            "entries": [
                {
                    "case_id": case_id,
                    "source_case_id": case_id,
                    "difficulty": difficulty,
                }
            ],
            "case_centric_dataset_manifest_sha256": file_sha256(
                data_root / "pairwise-assemblies" / "dataset.json"
            ),
            "case_json_sha256": file_sha256(case_dir / "case.json"),
        }
    )
    selection_path = output / "selection.json"
    _write_json(selection_path, selection)
    return selection_path


def _score_pairwise(
    *,
    data_root: Path,
    case_dir: Path,
    case: Mapping[str, Any],
    run_root: Path,
    run_receipt: Mapping[str, Any],
    max_surface_samples: int,
    saved_evidence: dict[str, Any] | None = None,
    scratch_dir: Path | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="mate-cad-pairwise-reference-", dir=scratch_dir) as raw:
        reference = Path(raw)
        selection = _materialize_pairwise_reference(
            data_root=data_root,
            case_dir=case_dir,
            case=case,
            output=reference,
        )

        def failure_score(code: str, owner: str) -> tuple[None, dict[str, Any]]:
            score = failed_pairwise_generation_case_score(
                reference,
                str(case["case_id"]),
                selection_manifest=selection,
                attempt_receipt_sha256=str(run_receipt["sha256"]),
                failure_code=code,
                failure_owner=owner,
                evaluation_profile=str(run_receipt["evaluation_profile"]),
            )
            return None, score.to_dict()

        if run_receipt["status"] == "failure":
            failure = run_receipt["failure"]
            return failure_score(str(failure["code"]), str(failure["owner"]))
        evidence = saved_evidence
        if evidence is None:
            candidate_failure = _candidate_material_brep_failure(run_root / "submission")
            if candidate_failure is not None:
                return failure_score(candidate_failure, "candidate")
            try:
                evidence = build_pairwise_generation_evidence(
                    run_root / "submission",
                    reference,
                    str(case["case_id"]),
                    selection_manifest=selection,
                    max_surface_samples=max_surface_samples,
                    evaluation_profile=str(run_receipt["evaluation_profile"]),
                )
            except InvalidCandidateMaterialBRep:
                return failure_score("candidate-inconsistent-material-brep", "candidate")
        score = score_pairwise_generation_case(
            run_root / "submission",
            reference,
            evidence,
            selection_manifest=selection,
            evaluation_profile=str(run_receipt["evaluation_profile"]),
        )
        return evidence, score.to_dict()


def _score_published_case_in_process(
    execution_directory: str | Path,
    output_directory: str | Path,
    *,
    data_root: str | Path,
    max_surface_samples: int = 600,
    staging_directory: Path | None = None,
) -> PublicCaseScoreSummary:
    """Measure and score one immutable public execution bundle."""

    if (
        isinstance(max_surface_samples, bool)
        or not isinstance(max_surface_samples, int)
        or max_surface_samples < 16
    ):
        raise ValueError("max_surface_samples must be an integer of at least 16")
    run_root = Path(execution_directory).expanduser().resolve(strict=True)
    data = Path(data_root).expanduser().resolve(strict=True)
    validated_run = validate_public_execution(run_root, data_root=data)
    run_receipt = _read_json(run_root / "receipt.json")
    dataset_id = str(validated_run["dataset_id"])
    case_id = str(validated_run["case_id"])
    case_dir, case = load_published_case(data, dataset_id=dataset_id, case_id=case_id)
    target = Path(output_directory).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"public case score already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = staging_directory or target.with_name(f".{target.name}.scoring")
    if staging_directory is not None and (
        staging.parent != target.parent
        or not staging.name.startswith(f".{target.name}.scoring-")
        or staging.resolve() != staging
    ):
        raise ValueError("invalid private scoring directory")
    if staging.exists():
        raise FileExistsError(f"stale public case scoring directory exists: {staging}")
    staging.mkdir()
    try:
        if dataset_id == "complete-assemblies":
            evidence, case_score = _score_complete(
                case_dir=case_dir,
                case=case,
                run_root=run_root,
                run_receipt=run_receipt,
                given_parts_provenance=validated_run["given_parts_provenance"],
                max_surface_samples=max_surface_samples,
            )
            score_kind = "complete-assembly"
            aqs = float(case_score["profile_aqs"])
            asr_pass = bool(case_score["profile_asr_pass"])
        elif dataset_id == "pairwise-assemblies":
            evidence, case_score = _score_pairwise(
                data_root=data,
                case_dir=case_dir,
                case=case,
                run_root=run_root,
                run_receipt=run_receipt,
                max_surface_samples=max_surface_samples,
            )
            score_kind = "pairwise-assembly"
            aqs = float(case_score["pairwise_aqs"])
            asr_pass = bool(case_score["pairwise_asr_pass"])
        else:
            raise ValueError("assembly scorer supports Complete and Pairwise datasets")
        evidence_sha256 = None
        if evidence is not None:
            _write_json(staging / "evidence.json", evidence)
            evidence_sha256 = str(evidence["sha256"])
        body = {
            "schema": PUBLIC_CASE_SCORE_SCHEMA,
            "dataset_id": dataset_id,
            "case_id": case_id,
            "task_id": validated_run["task_id"],
            "backend_id": validated_run["backend_id"],
            "evaluation_profile": validated_run["evaluation_profile"],
            "score_kind": score_kind,
            "execution_receipt_sha256": validated_run["receipt_sha256"],
            "case_json_sha256": file_sha256(case_dir / "case.json"),
            "given_parts_provenance": validated_run["given_parts_provenance"],
            "max_surface_samples": max_surface_samples,
            "geometry_metric_version": GEOMETRY_METRIC_VERSION,
            "evidence_sha256": evidence_sha256,
            "aqs": aqs,
            "asr_pass": asr_pass,
            "case_score": case_score,
        }
        score = _with_hash(body)
        _write_json(staging / "score.json", score)
        if target.exists():
            raise FileExistsError(f"public case score already exists: {target}")
        staging.rename(target)
        return PublicCaseScoreSummary(
            dataset_id=dataset_id,
            case_id=case_id,
            task_id=str(validated_run["task_id"]),
            backend_id=str(validated_run["backend_id"]),
            evaluation_profile=str(validated_run["evaluation_profile"]),
            status=str(validated_run["status"]),
            suc_pass=assembly_generation_succeeded(case_score),
            aqs=aqs,
            asr_pass=asr_pass,
            output_directory=str(target),
            score_sha256=str(score["sha256"]),
        )
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def score_published_case(
    execution_directory: str | Path,
    output_directory: str | Path,
    *,
    data_root: str | Path,
    max_surface_samples: int = 600,
    timeout_seconds: float = 900.0,
) -> PublicCaseScoreSummary:
    """Score in a killable worker so a CAD-kernel stall cannot block a batch."""

    if (
        isinstance(max_surface_samples, bool)
        or not isinstance(max_surface_samples, int)
        or max_surface_samples < 16
    ):
        raise ValueError("max_surface_samples must be an integer of at least 16")
    timeout = float(timeout_seconds)
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("scoring timeout must be finite and positive")
    run_root = Path(execution_directory).expanduser().resolve(strict=True)
    data = Path(data_root).expanduser().resolve(strict=True)
    target = Path(output_directory).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"public case score already exists: {target}")
    staging = target.with_name(f".{target.name}.scoring-{uuid4().hex}")
    command = [
        sys.executable,
        "-m",
        "mate_cad.execution.public_case_score_worker",
        "--execution-directory",
        str(run_root),
        "--output-directory",
        str(target),
        "--staging-directory",
        str(staging),
        "--data-root",
        str(data),
        "--max-surface-samples",
        str(max_surface_samples),
    ]

    def completed_summary() -> PublicCaseScoreSummary | None:
        if not target.is_dir():
            return None
        try:
            validated = validate_public_case_score(
                target,
                execution_directory=run_root,
                data_root=data,
                max_surface_samples=max_surface_samples,
            )
            run = validate_public_execution(run_root, data_root=data)
        except (OSError, ValueError):
            # A concurrent publisher might own this score. Never delete its target.
            return None
        return PublicCaseScoreSummary(
            dataset_id=str(validated["dataset_id"]),
            case_id=str(validated["case_id"]),
            task_id=str(validated["task_id"]),
            backend_id=str(validated["backend_id"]),
            evaluation_profile=str(validated["evaluation_profile"]),
            status=str(run["status"]),
            suc_pass=bool(validated["suc_pass"]),
            aqs=float(validated["aqs"]),
            asr_pass=bool(validated["asr_pass"]),
            output_directory=str(target),
            score_sha256=str(validated["score_sha256"]),
        )

    try:
        try:
            completed = _run_scoring_worker(command, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            recovered = completed_summary()
            if recovered is not None:
                return recovered
            raise TimeoutError(
                f"public case scoring exceeded {timeout:g} seconds; no score was issued"
            ) from error
        if completed.returncode != 0:
            recovered = completed_summary()
            if recovered is not None:
                return recovered
            detail = (completed.stderr or completed.stdout)[-4000:]
            raise RuntimeError(
                f"public case scoring worker exited {completed.returncode}: {detail}"
            )
        try:
            payload = json.loads(completed.stdout)
            return PublicCaseScoreSummary(**payload)
        except (json.JSONDecodeError, TypeError) as error:
            recovered = completed_summary()
            if recovered is not None:
                return recovered
            raise RuntimeError("public case scoring worker returned an invalid summary") from error
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _run_scoring_worker(command: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    """Run one scorer and terminate its complete process tree on timeout."""

    windows = sys.platform == "win32"
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if windows else 0),
        start_new_session=not windows,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if windows:
            terminated = subprocess.run(
                ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                shell=False,
            )
            if terminated.returncode != 0 and process.poll() is None:
                process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.communicate()
        raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def validate_public_case_score(
    score_directory: str | Path,
    *,
    execution_directory: str | Path,
    data_root: str | Path,
    recompute: bool = False,
    max_surface_samples: int | None = None,
    _allow_stale_quality: bool = False,
) -> dict[str, Any]:
    """Validate bindings and optionally repeat every CAD-kernel measurement."""

    root = Path(score_directory).expanduser().resolve(strict=True)
    run_root = Path(execution_directory).expanduser().resolve(strict=True)
    data = Path(data_root).expanduser().resolve(strict=True)
    score = _read_json(root / "score.json")
    if score.get("schema") != PUBLIC_CASE_SCORE_SCHEMA:
        raise ValueError("unsupported public case score schema")
    _verify_hash(score, label="public case score")
    if score.get("geometry_metric_version") != GEOMETRY_METRIC_VERSION:
        raise ValueError(
            "geometry metric version differs from current scorer; "
            "rescore the existing model output in a fresh score directory"
        )
    stored_samples = score.get("max_surface_samples")
    if (
        isinstance(stored_samples, bool)
        or not isinstance(stored_samples, int)
        or stored_samples < 16
    ):
        raise ValueError("public case score has invalid max_surface_samples")
    if max_surface_samples is not None:
        if (
            isinstance(max_surface_samples, bool)
            or not isinstance(max_surface_samples, int)
            or max_surface_samples < 16
        ):
            raise ValueError("max_surface_samples must be an integer of at least 16")
        if stored_samples != max_surface_samples:
            raise ValueError(
                "max_surface_samples differs from requested scoring configuration; "
                "rescore the existing model output in a fresh score directory"
            )
    run = validate_public_execution(run_root, data_root=data)
    case_dir, _case = load_published_case(
        data,
        dataset_id=str(run["dataset_id"]),
        case_id=str(run["case_id"]),
    )
    expected = {
        "dataset_id": run["dataset_id"],
        "case_id": run["case_id"],
        "task_id": run["task_id"],
        "backend_id": run["backend_id"],
        "evaluation_profile": run["evaluation_profile"],
        "execution_receipt_sha256": run["receipt_sha256"],
        "case_json_sha256": file_sha256(case_dir / "case.json"),
        "given_parts_provenance": run["given_parts_provenance"],
    }
    if any(score.get(key) != value for key, value in expected.items()):
        raise ValueError("public case score binding mismatch")
    expected_files = {"score.json"}
    evidence_path = root / "evidence.json"
    if score["evidence_sha256"] is not None:
        evidence = _read_json(evidence_path)
        _verify_hash(evidence, label="public case evidence")
        if evidence["sha256"] != score["evidence_sha256"]:
            raise ValueError("public case evidence binding mismatch")
        if evidence.get("geometry_metric_version") != score["geometry_metric_version"]:
            raise ValueError("public case evidence geometry metric version mismatch")
        expected_files.add("evidence.json")
    elif evidence_path.exists():
        raise ValueError("failed public case score unexpectedly retains evidence")
    actual_files = {path.name for path in root.iterdir() if path.is_file()}
    if actual_files != expected_files or any(path.is_dir() for path in root.iterdir()):
        raise ValueError("public case score directory contains untracked entries")
    case_score = score.get("case_score")
    if not isinstance(case_score, Mapping):
        raise ValueError("public case score has no case-level score")
    if run["dataset_id"] == "complete-assemblies":
        quality_version = full_assembly_quality_version(run["evaluation_profile"])
    elif run["evaluation_profile"] == FULL_ASSEMBLY_GEOMETRY_PROFILE:
        quality_version = PAIRWISE_GENERATION_GEOMETRY_QUALITY_VERSION
    else:
        quality_version = PAIRWISE_GENERATION_QUALITY_VERSION
    stale_quality = (
        score["evidence_sha256"] is not None
        and case_score.get("quality_score_version") != quality_version
    )
    if stale_quality and not _allow_stale_quality:
        raise StaleAssemblyQualityScore("assembly quality version differs from current scorer")
    if recompute:
        with tempfile.TemporaryDirectory(prefix="mate-cad-score-recompute-") as raw:
            recomputed_root = Path(raw) / "score"
            score_published_case(
                run_root,
                recomputed_root,
                data_root=data,
                max_surface_samples=int(score["max_surface_samples"]),
                timeout_seconds=900.0,
            )
            recomputed = _read_json(recomputed_root / "score.json")
            if recomputed != score:
                raise ValueError("public case score differs from deterministic recomputation")
            if evidence_path.is_file() and _read_json(
                recomputed_root / "evidence.json"
            ) != _read_json(evidence_path):
                raise ValueError("public case evidence differs from deterministic recomputation")
    return {
        "valid": True,
        "recomputed": recompute,
        "dataset_id": score["dataset_id"],
        "case_id": score["case_id"],
        "task_id": score["task_id"],
        "backend_id": score["backend_id"],
        "evaluation_profile": score["evaluation_profile"],
        "aqs": score["aqs"],
        "suc_pass": assembly_generation_succeeded(score),
        "asr_pass": score["asr_pass"],
        "score_sha256": score["sha256"],
        "stale_quality": stale_quality,
    }


def refresh_public_case_quality(
    score_directory: str | Path,
    *,
    execution_directory: str | Path,
    data_root: str | Path,
    max_surface_samples: int,
) -> dict[str, Any]:
    """Re-evaluate a bound score using its existing evidence, never rerunning CAD."""

    result = validate_public_case_score(
        score_directory,
        execution_directory=execution_directory,
        data_root=data_root,
        max_surface_samples=max_surface_samples,
        _allow_stale_quality=True,
    )
    if not result["stale_quality"]:
        return result

    root = Path(score_directory).resolve(strict=True)
    run_root = Path(execution_directory).resolve(strict=True)
    data = Path(data_root).resolve(strict=True)
    path = root / "score.json"
    old = _read_json(path)
    if old["sha256"] != result["score_sha256"]:
        raise ValueError("public case score changed during quality refresh")
    evidence = _read_json(root / "evidence.json")
    case_dir, case = load_published_case(
        data, dataset_id=result["dataset_id"], case_id=result["case_id"]
    )
    common = dict(
        case_dir=case_dir,
        case=case,
        run_root=run_root,
        run_receipt=_read_json(run_root / "receipt.json"),
        max_surface_samples=max_surface_samples,
        saved_evidence=evidence,
    )
    if result["dataset_id"] == "complete-assemblies":
        _, refreshed = _score_complete(
            **common, given_parts_provenance=old["given_parts_provenance"]
        )
        aqs = refreshed["profile_aqs"]
        asr_pass = refreshed["profile_asr_pass"]
    else:
        _, refreshed = _score_pairwise(**common, data_root=data, scratch_dir=root.parent)
        aqs = refreshed["pairwise_aqs"]
        asr_pass = refreshed["pairwise_asr_pass"]
    updated = _with_hash(
        {
            **{key: value for key, value in old.items() if key != "sha256"},
            "case_score": refreshed,
            "aqs": aqs,
            "asr_pass": asr_pass,
        }
    )
    if assembly_generation_succeeded(updated) != result["suc_pass"]:
        raise ValueError("quality refresh changed assembly generation success")
    staged = root / f".quality-{uuid4().hex}.json"
    try:
        _write_json(staged, updated)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return {
        **result,
        "aqs": aqs,
        "asr_pass": asr_pass,
        "score_sha256": updated["sha256"],
        "stale_quality": False,
        "quality_refreshed": True,
    }


def summary_dict(summary: PublicCaseScoreSummary) -> dict[str, Any]:
    return asdict(summary)


__all__ = [
    "PUBLIC_CASE_SCORE_SCHEMA",
    "PublicCaseScoreSummary",
    "StaleAssemblyQualityScore",
    "_score_published_case_in_process",
    "refresh_public_case_quality",
    "score_published_case",
    "summary_dict",
    "validate_public_case_score",
]
