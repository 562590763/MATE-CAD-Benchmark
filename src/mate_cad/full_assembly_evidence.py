"""Organizer-only generation of geometry, replay, physical, and kinematic evidence."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

from simplecadapi.inspect.brep import inspect_step_rsummary, load_step_rshape

from .full_assembly_constraints import analyze_constraint_system, joint_drive_samples
from .full_assembly_evaluation import (
    FULL_ASSEMBLY_EVALUATION_PROFILES,
    FULL_ASSEMBLY_EVIDENCE_SCHEMA,
    FULL_ASSEMBLY_STRUCTURED_PROFILE,
    validate_full_assembly_submission_payload,
)
from .full_assembly_geometry import gauge_invariant_brep_pair_metrics
from .full_assembly_oracle import build_full_assembly_oracle_program
from .full_assembly_replay import (
    reference_assembly_diagonal,
    replay_geometry_collision_report,
    replay_physical_kinematic_report,
)
from .geometry_registration import GEOMETRY_METRIC_VERSION

_MAX_PARALLEL_GEOMETRY_PAIRS = 4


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


def select_geometry_pair_candidates(
    predicted_paths: Mapping[str, Path],
    truth_paths: Mapping[str, Path],
) -> tuple[set[tuple[str, str]], dict[str, Any]]:
    """Keep every pair so coarse descriptors cannot hide the best IoU match."""
    pairs = {(left, right) for left in predicted_paths for right in truth_paths}
    return pairs, {
        "schema": "mate-cad-geometry-pair-selection-1.0",
        "strategy": "exhaustive-cartesian",
        "cartesian_pair_count": len(pairs),
        "selected_pair_count": len(pairs),
    }


def measure_part_material_volumes(paths: Mapping[str, Path]) -> dict[str, float | None]:
    """Measure each definition once, in the STEP kernel's cubic units."""

    volumes: dict[str, float | None] = {}
    for part_id, path in paths.items():
        summary = inspect_step_rsummary(path)
        volume = float(summary.get("volume") or 0.0)
        volumes[part_id] = (
            volume
            if summary.get("valid") is True
            and int(summary.get("material_body_count", 0)) == 1
            and math.isfinite(volume)
            and volume > 0.0
            else None
        )
    return volumes


def measure_reference_assembly_diagonal(
    truth: Mapping[str, Any], paths: Mapping[str, str | Path]
) -> float:
    return reference_assembly_diagonal(
        truth["instances"],
        {part_id: load_step_rshape(Path(path)) for part_id, path in paths.items()},
    )


def assembly_scale_alignment(
    predicted_paths: Mapping[str, Path],
    predicted_occurrences: list[Mapping[str, Any]],
    truth_paths: Mapping[str, Path],
    truth_occurrences: list[Mapping[str, Any]],
    *,
    allow_uniform_scale: bool,
) -> dict[str, Any]:
    """Derive one global candidate-to-truth scale from total material volume."""

    def material_volume(
        volumes: Mapping[str, float | None], occurrences: list[Mapping[str, Any]], *, strict: bool
    ) -> float | None:
        if any(volume is None for volume in volumes.values()):
            if strict:
                raise ValueError("private truth contains an invalid material B-Rep")
            return None
        try:
            total = sum(float(volumes[str(row["part_id"])] or 0.0) for row in occurrences)
        except KeyError as error:
            raise ValueError("occurrence inventory references an unknown part") from error
        if not math.isfinite(total) or total <= 0.0:
            if strict:
                raise ValueError("private truth has non-positive material volume")
            return None
        return total

    predicted_part_volumes = measure_part_material_volumes(predicted_paths)
    truth_part_volumes = measure_part_material_volumes(truth_paths)
    predicted_volume = material_volume(predicted_part_volumes, predicted_occurrences, strict=False)
    truth_volume = material_volume(truth_part_volumes, truth_occurrences, strict=True)
    if allow_uniform_scale and predicted_volume is not None:
        factor = (float(truth_volume) / predicted_volume) ** (1.0 / 3.0)
        policy = "uniform-global-material-volume"
    else:
        factor = 1.0
        policy = "identity-given-step" if not allow_uniform_scale else "identity-unavailable"
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError("derived candidate-to-truth scale is invalid")
    return {
        "policy": policy,
        "candidate_to_truth": factor,
        "candidate_material_volume_kernel_units": predicted_volume,
        "truth_material_volume_kernel_units": truth_volume,
        "part_material_volumes": {"predicted": predicted_part_volumes, "truth": truth_part_volumes},
    }


def build_full_assembly_geometry_pair_evidence(
    predicted_part_id: str,
    predicted_path: Path,
    truth_part_id: str,
    truth_path: Path,
    *,
    max_surface_samples: int,
    exact_cover_nonmatch: bool = False,
    candidate_uniform_scale: float = 1.0,
) -> dict[str, Any]:
    exact = _file_sha(predicted_path) == _file_sha(truth_path)
    exact_without_scaling = exact and abs(float(candidate_uniform_scale) - 1.0) <= 1e-12
    metrics = (
        {
            "geometry_measurement_performed": True,
            "valid_brep": True,
            "material_iou_valid": True,
            "material_iou": 1.0,
            "material_iou_method": "identical-step",
            "topology_match": True,
            "volume_relative_error": 0.0,
            "area_relative_error": 0.0,
            "bounds_relative_error": 0.0,
            "chamfer_distance_normalized": 0.0,
            "hd95_distance_normalized": 0.0,
            "surface_distance_normalized": 0.0,
            "surface_distance_method": "exact STEP SHA-256 identity",
            "surface_distance_max_samples": 0,
            "rigid_registration_candidates": 0,
            "candidate_uniform_scale": 1.0,
            "candidate_to_target_transforms_kernel_units": [
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ],
        }
        if exact_without_scaling
        else {
            "geometry_measurement_performed": False,
            "valid_brep": True,
            "material_iou_valid": False,
            "material_iou": 0.0,
            "topology_match": False,
            "volume_relative_error": 1e30,
            "area_relative_error": 1e30,
            "bounds_relative_error": 1e30,
            "chamfer_distance_normalized": 1e30,
            "hd95_distance_normalized": 1e30,
            "surface_distance_normalized": 1e30,
            "surface_distance_method": (
                "not evaluated: complete exact-SHA part cover "
                "provides a dominant compatible bijection"
            ),
            "surface_distance_max_samples": 0,
            "rigid_registration_candidates": 0,
            "candidate_uniform_scale": float(candidate_uniform_scale),
            "candidate_to_target_transforms_kernel_units": [],
        }
        if exact_cover_nonmatch
        else gauge_invariant_brep_pair_metrics(
            truth_path,
            predicted_path,
            max_surface_samples=max_surface_samples,
            candidate_uniform_scale=candidate_uniform_scale,
        )
    )
    kernel_transforms = metrics.pop("candidate_to_target_transforms_kernel_units")
    metrics.pop("registration_length_unit", None)
    canonical_transforms = []
    for transform in kernel_transforms:
        canonical = [[float(value) for value in row] for row in transform]
        for row in range(3):
            canonical[row][3] /= 10.0
        canonical_transforms.append(canonical)
    return {
        "predicted_part_id": predicted_part_id,
        "truth_part_id": truth_part_id,
        "exact_sha256": exact,
        "candidate_to_truth_transforms": canonical_transforms,
        "registration_length_unit": "centimeter",
        **metrics,
        "geometry_metric_version": GEOMETRY_METRIC_VERSION,
    }


def _build_full_assembly_geometry_pair_job(
    spec: tuple[str, Path, str, Path, int, float, bool],
) -> dict[str, Any]:
    """Measure one pair in a process so OCCT state is never shared by threads."""

    (
        predicted_id,
        predicted_path,
        truth_id,
        truth_path,
        max_surface_samples,
        candidate_uniform_scale,
        exact_cover_nonmatch,
    ) = spec
    return build_full_assembly_geometry_pair_evidence(
        predicted_id,
        predicted_path,
        truth_id,
        truth_path,
        max_surface_samples=max_surface_samples,
        candidate_uniform_scale=candidate_uniform_scale,
        exact_cover_nonmatch=exact_cover_nonmatch,
    )


def _measure_geometry_pairs_in_pool(
    jobs: list[tuple[str, Path, str, Path, int, float, bool]],
    *,
    workers: int,
) -> list[dict[str, Any]]:
    """Retain completed measurements and retry only work lost with a native process."""
    measured: dict[int, dict[str, Any]] = {}
    for worker_count in (workers, max(1, min(2, workers - 1))):
        pool_error = None
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            pending = {}
            for index, job in enumerate(jobs):
                if index not in measured:
                    try:
                        future = executor.submit(_build_full_assembly_geometry_pair_job, job)
                        pending[future] = index
                    except BrokenProcessPool as error:
                        pool_error = error
                        break
            for future in as_completed(pending):
                try:
                    measured[pending[future]] = future.result()
                except BrokenProcessPool as error:
                    pool_error = error
        if len(measured) == len(jobs):
            return [measured[index] for index in range(len(jobs))]
        assert pool_error is not None
    raise pool_error


def _truth_trajectory_states(
    truth_program: Mapping[str, Any], *, trajectory_steps: int
) -> list[dict[str, Any]]:
    program = validate_full_assembly_submission_payload(truth_program)
    states: list[dict[str, Any]] = []
    for joint in program["joints"]:
        if str(joint["joint_type"]) == "fixed":
            continue
        for step, coordinates in enumerate(joint_drive_samples(joint, steps=trajectory_steps)):
            solved = analyze_constraint_system(
                program,
                drives={str(joint["joint_id"]): coordinates},
                solve=True,
            )
            states.append(
                {
                    "joint_id": str(joint["joint_id"]),
                    "step": step,
                    "drive_coordinates": list(coordinates),
                    "solved": solved.consistent,
                    "maximum_constraint_residual": solved.maximum_absolute_residual,
                    "occurrence_world_transforms": solved.transforms,
                }
            )
    return states


def _measure_full_assembly_geometry(
    root: Path,
    submission: Mapping[str, Any],
    truth: Mapping[str, Any],
    truth_geometry_paths: Mapping[str, str | Path],
    *,
    max_surface_samples: int,
    allow_uniform_scale: bool,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Measure only part geometry; physical and kinematic replay are deliberately absent."""

    predicted_paths = {
        str(part["part_id"]): (root / str(part["geometry_file"])).resolve(strict=True)
        for part in submission["parts"]
    }
    truth_paths = {
        str(part_id): Path(path).expanduser().resolve(strict=True)
        for part_id, path in truth_geometry_paths.items()
    }
    expected_truth_parts = {str(part["part_id"]) for part in truth.get("parts", [])}
    if set(truth_paths) != expected_truth_parts:
        raise ValueError("truth geometry paths must cover every private GT part exactly")
    predicted_hashes = {part_id: _file_sha(path) for part_id, path in predicted_paths.items()}
    truth_hashes = {part_id: _file_sha(path) for part_id, path in truth_paths.items()}
    exact_geometry_cover = Counter(predicted_hashes.values()) == Counter(truth_hashes.values())
    scale_alignment = assembly_scale_alignment(
        predicted_paths,
        list(submission["occurrences"]),
        truth_paths,
        list(truth["instances"]),
        allow_uniform_scale=allow_uniform_scale,
    )
    candidate_uniform_scale = float(scale_alignment["candidate_to_truth"])
    selected_pairs, pair_selection = select_geometry_pair_candidates(predicted_paths, truth_paths)
    if exact_geometry_cover:
        pair_selection["strategy"] = "strict-invariant-cover"
    pair_jobs = [
        (
            predicted_id,
            predicted_paths[predicted_id],
            truth_id,
            truth_paths[truth_id],
            max_surface_samples,
            candidate_uniform_scale,
            exact_geometry_cover and predicted_hashes[predicted_id] != truth_hashes[truth_id],
        )
        for predicted_id, truth_id in sorted(selected_pairs)
    ]
    if len(pair_jobs) <= 1:
        geometry_pairs = [_build_full_assembly_geometry_pair_job(spec) for spec in pair_jobs]
        pair_workers = len(pair_jobs)
    else:
        pair_workers = min(_MAX_PARALLEL_GEOMETRY_PAIRS, len(pair_jobs))
        geometry_pairs = _measure_geometry_pairs_in_pool(pair_jobs, workers=pair_workers)
    return (
        scale_alignment,
        {**pair_selection, "parallel_worker_count": pair_workers},
        geometry_pairs,
    )


def build_full_assembly_organizer_evidence(
    case_dir: str | Path,
    truth: Mapping[str, Any],
    truth_geometry_paths: Mapping[str, str | Path],
    *,
    expected_dof: int,
    trajectory_steps: int = 5,
    max_surface_samples: int = 600,
    allowed_penetration_by_pair: Mapping[frozenset[str], float] | None = None,
    track: str = "full-assembly",
    evaluation_profile: str = FULL_ASSEMBLY_STRUCTURED_PROFILE,
    given_parts_input_preservation_pass: bool = False,
) -> dict[str, Any]:
    """Run all measurements locally; no participant-provided validity bit is accepted."""

    root = Path(case_dir).expanduser().resolve(strict=True)
    submission = validate_full_assembly_submission_payload(
        json.loads((root / "assembly.json").read_text(encoding="utf-8")),
        expected_case_id=str(truth.get("case_id", "")),
    )
    if track not in {"full-assembly", "given-parts"}:
        raise ValueError("unknown Full-Assembly evidence track")
    if evaluation_profile not in FULL_ASSEMBLY_EVALUATION_PROFILES:
        raise ValueError("unknown Full-Assembly evaluation profile")
    if track == "full-assembly" and given_parts_input_preservation_pass:
        raise ValueError("GivenParts preservation evidence is invalid for Full-Assembly")
    if truth.get("sha256") is None:
        raise ValueError("private ground truth must be hash-bound")
    scale_alignment, pair_selection, geometry_pairs = _measure_full_assembly_geometry(
        root,
        submission,
        truth,
        truth_geometry_paths,
        max_surface_samples=max_surface_samples,
        allow_uniform_scale=track == "full-assembly",
    )
    candidate_uniform_scale = float(scale_alignment["candidate_to_truth"])
    if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE:
        truth_oracle = build_full_assembly_oracle_program(truth)
        truth_oracle_program = truth_oracle["program"]
        validated_truth_program = validate_full_assembly_submission_payload(
            truth_oracle_program, expected_case_id=str(truth.get("case_id", ""))
        )
        truth_trajectory_applicable = bool(truth_oracle["trajectory_eligible"]) and any(
            str(joint["joint_type"]) != "fixed" for joint in validated_truth_program["joints"]
        )
        replay = replay_physical_kinematic_report(
            root,
            expected_dof=expected_dof,
            trajectory_steps=trajectory_steps,
            allowed_penetration_by_pair=allowed_penetration_by_pair,
            evaluate_trajectory=truth_trajectory_applicable,
        )
    else:
        truth_trajectory_applicable = False
        validated_truth_program = None
        replay = replay_geometry_collision_report(
            root,
            allowed_penetration_by_pair=allowed_penetration_by_pair,
        )
    truth_trajectory_states = (
        _truth_trajectory_states(validated_truth_program, trajectory_steps=trajectory_steps)
        if truth_trajectory_applicable and validated_truth_program is not None
        else []
    )
    diagonal_kernel = float(replay["collision"]["assembly_diagonal_kernel_units"])
    if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE:
        residual = replay.get("maximum_constraint_residual")
        if residual is None:
            residual = float(replay["maximum_constraint_translation_residual_kernel_units"]) / max(
                diagonal_kernel, 1e-12
            )
        trajectory_states = replay["trajectory_states"]
        predicted_dof = int(replay["predicted_nominal_dof"])
        solved = bool(replay["constraint_solved"])
        maximum_trajectory_residual = max(
            (
                float(
                    state.get(
                        "maximum_constraint_residual",
                        state.get("maximum_translation_residual", 0.0)
                        / max(diagonal_kernel, 1e-12),
                    )
                )
                for state in trajectory_states
            ),
            default=0.0,
        )
    else:
        residual = None
        trajectory_states = []
        predicted_dof = None
        solved = None
        maximum_trajectory_residual = None
    body = {
        "schema": FULL_ASSEMBLY_EVIDENCE_SCHEMA,
        "geometry_metric_version": GEOMETRY_METRIC_VERSION,
        "case_id": submission["case_id"],
        "evaluation_profile": evaluation_profile,
        "submission_sha256": submission["sha256"],
        "ground_truth_sha256": truth["sha256"],
        "protocol_pass": True,
        "given_parts_input_preservation_pass": (
            bool(given_parts_input_preservation_pass) if track == "given-parts" else None
        ),
        "assembly_diagonal": diagonal_kernel / 10.0 * candidate_uniform_scale,
        "reference_assembly_diagonal": measure_reference_assembly_diagonal(
            truth, truth_geometry_paths
        ),
        "scale_alignment": scale_alignment,
        "geometry_pair_selection": pair_selection,
        "geometry_pairs": geometry_pairs,
        "physical": (
            {
                "organizer_measured": True,
                "constraint_solved": solved,
                "constraint_residual_normalized": float(residual),
                "predicted_nominal_dof": int(predicted_dof),
                "expected_dof": int(expected_dof),
                "dof_match": bool(replay["dof_match"]),
                "overconstrained": (not bool(solved)) or int(predicted_dof) < expected_dof,
                "underconstrained": int(predicted_dof) > expected_dof,
                "unintended_penetration_normalized_volume": float(
                    replay["collision"]["maximum_excess_normalized_volume"]
                ),
                "initial_contact_policy_pass": bool(replay["collision"]["passed"]),
                "rank_certification": replay["rank_certification"],
            }
            if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE
            else {
                "organizer_measured": True,
                "unintended_penetration_normalized_volume": float(
                    replay["collision"]["maximum_excess_normalized_volume"]
                ),
                "initial_contact_policy_pass": bool(replay["collision"]["passed"]),
            }
        ),
        "backend_report": replay,
    }
    if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE:
        body["kinematic"] = {
            "organizer_measured": True,
            "applicable": truth_trajectory_applicable,
            "joint_limits_pass": bool(replay["trajectory_pass"]),
            "motion_range_pass": bool(replay["trajectory_pass"]),
            "collision_free_trajectory": all(
                bool(state["collision_pass"]) for state in trajectory_states
            ) and not replay.get("trajectory_unbounded_joint_ids"),
            "topology_stable": bool(replay["topology_stable"]),
            "loop_closure_error_normalized": maximum_trajectory_residual,
            "trajectory_state_count": int(replay["trajectory_state_count"]),
            "trajectory_step_count": trajectory_steps,
            "candidate_trajectory_states": trajectory_states,
            "truth_program_sha256": validated_truth_program["sha256"],
            "truth_trajectory_states": truth_trajectory_states,
        }
    return {**body, "sha256": _sha(body)}


__all__ = [
    "assembly_scale_alignment",
    "build_full_assembly_geometry_pair_evidence",
    "build_full_assembly_organizer_evidence",
]
