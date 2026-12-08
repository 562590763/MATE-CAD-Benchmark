"""Replay assembly states for constraint, collision, and trajectory checks.

The SE(3) rank solver covers the seven canonical joint families. OCCT
measures positive-volume interference in nominal and driven states.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from OCP.Bnd import Bnd_Box
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.gp import gp_Trsf
from simplecadapi.inspect.brep import inspect_step_rsummary, load_step_rshape
from simplecadapi.inspect.brep.io import measure_shape_mass_rtuple

from .full_assembly_constraints import (
    MissingJointDriveLimits,
    analyze_constraint_system,
    joint_drive_samples,
)
from .full_assembly_evaluation import (
    FullAssemblyScoreConfig,
    validate_full_assembly_case_submission,
    validate_full_assembly_submission_payload,
)

FULL_ASSEMBLY_REPLAY_REPORT_SCHEMA = "mate-cad-full-assembly-replay-report-1.0"
_LENGTH_SCALE_TO_KERNEL = 10.0  # canonical Full-Assembly centimeters -> OCCT/SimpleCAD millimeters


def _transformed_shape(shape: Any, transform: Mapping[str, Any]) -> Any:
    trsf = gp_Trsf()
    origin = [float(value) * _LENGTH_SCALE_TO_KERNEL for value in transform["origin"]]
    x_axis = transform["x_axis"]
    y_axis = transform["y_axis"]
    z_axis = transform["z_axis"]
    trsf.SetValues(
        float(x_axis[0]),
        float(y_axis[0]),
        float(z_axis[0]),
        origin[0],
        float(x_axis[1]),
        float(y_axis[1]),
        float(z_axis[1]),
        origin[1],
        float(x_axis[2]),
        float(y_axis[2]),
        float(z_axis[2]),
        origin[2],
    )
    operation = BRepBuilderAPI_Transform(shape, trsf, True)
    operation.Build()
    if not operation.IsDone():
        raise RuntimeError("OCCT occurrence transform failed")
    return operation.Shape()


def _replay_hook(
    case_root: Path, payload: Mapping[str, Any], *, timeout_seconds: float = 10.0
) -> dict[str, Any]:
    replay_path = case_root / str(payload["replay_file"])
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("replay hook timeout must be positive and finite")
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "mate_cad.execution.full_assembly_replay_hook_worker",
                _subprocess_filesystem_path(replay_path),
            ],
            # Win32 rejects a current directory longer than MAX_PATH even when
            # the executable argument uses an extended path. The replay file is
            # already absolute and hash-bound, so use the short repository root
            # as process cwd rather than the deeply nested submission directory.
            cwd=Path(__file__).resolve().parents[2],
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            check=False,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("Full-Assembly replay hook exceeded its time limit") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip()[-2000:]
        raise ValueError(f"Full-Assembly replay hook worker failed: {detail}")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise ValueError("Full-Assembly replay hook worker returned invalid JSON") from error
    if not isinstance(result, dict):
        raise ValueError("mate_cad_replay() must return a dict")
    if result != {
        "assembly_json_sha256": payload["sha256"],
        "schema": "mate-cad-full-assembly-replay-hook-1.0",
    }:
        raise ValueError("replay hook is not bound to assembly.json")
    return result


def _subprocess_filesystem_path(path: Path) -> str:
    """Use the Win32 extended-path form for deeply nested experiment runs."""

    value = str(path.resolve())
    if os.name != "nt" or value.startswith("\\\\?\\"):
        return value
    if value.startswith("\\\\"):
        return "\\\\?\\UNC\\" + value[2:]
    return "\\\\?\\" + value


def _load_full_assembly_geometry(
    case_dir: str | Path, *, execute_hook: bool
) -> tuple[
    Path,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Mapping[str, Any]],
]:
    root = Path(case_dir).expanduser().resolve(strict=True)
    payload = validate_full_assembly_submission_payload(
        json.loads((root / "assembly.json").read_text(encoding="utf-8"))
    )
    if execute_hook:
        before_files = {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*")
            if path.is_file()
        }
        _replay_hook(root, payload)
        validate_full_assembly_case_submission(
            root,
            expected_case_id=str(payload["case_id"]),
            track="full-assembly",
        )
        after_files = {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*")
            if path.is_file()
        }
        if before_files != after_files:
            raise ValueError("Full-Assembly replay hook modified its immutable case files")
    shape_by_part: dict[str, Any] = {}
    summaries: dict[str, Mapping[str, Any]] = {}
    for part in payload["parts"]:
        part_id = str(part["part_id"])
        path = (root / str(part["geometry_file"])).resolve(strict=True)
        summary = inspect_step_rsummary(path)
        if summary.get("valid") is not True or summary.get("material_body_count") != 1:
            raise ValueError(f"Full-Assembly part {part_id} is not one valid material B-Rep")
        shape_by_part[part_id] = load_step_rshape(path)
        summaries[part_id] = summary
    local_shapes = {
        str(occurrence["occurrence_id"]): shape_by_part[str(occurrence["part_id"])]
        for occurrence in payload["occurrences"]
    }
    world_shapes = {
        str(occurrence["occurrence_id"]): _transformed_shape(
            local_shapes[str(occurrence["occurrence_id"])], occurrence["world_transform"]
        )
        for occurrence in payload["occurrences"]
    }
    return root, payload, local_shapes, world_shapes, summaries


def _bounding_diagonal(shapes: Sequence[Any]) -> float:
    box = Bnd_Box()
    for shape in shapes:
        BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        raise ValueError("replayed assembly has no bounds")
    x_min, y_min, z_min, x_max, y_max, z_max = box.Get()
    return math.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2 + (z_max - z_min) ** 2)


def reference_assembly_diagonal(
    instances: Sequence[Mapping[str, Any]], shapes_by_part: Mapping[str, Any]
) -> float:
    """Measure the reference B-Reps in their recorded assembled pose, in centimetres."""

    box = Bnd_Box()
    for instance in instances:
        placed = _transformed_shape(
            shapes_by_part[str(instance["part_id"])], instance["world_transform"]
        )
        BRepBndLib.AddOptimal_s(placed, box, False, False)
    if box.IsVoid():
        raise ValueError("reference assembly has no material bounds")
    x_min, y_min, z_min, x_max, y_max, z_max = box.Get()
    diagonal = math.dist((x_min, y_min, z_min), (x_max, y_max, z_max)) / _LENGTH_SCALE_TO_KERNEL
    if not math.isfinite(diagonal) or diagonal <= 0.0:
        raise ValueError("reference assembly has a degenerate diagonal")
    return diagonal


def _shape_bounds(shape: Any) -> tuple[float, float, float, float, float, float]:
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        raise ValueError("collision shape has no bounds")
    return tuple(float(value) for value in box.Get())


def _bounds_overlap(one: Sequence[float], two: Sequence[float], *, tolerance: float = 1e-9) -> bool:
    return all(
        one[axis] <= two[axis + 3] + tolerance and two[axis] <= one[axis + 3] + tolerance
        for axis in range(3)
    )


def collision_report(
    shapes_by_occurrence: Mapping[str, Any],
    *,
    allowed_penetration_by_pair: Mapping[frozenset[str], float] | None = None,
    penetration_tolerance_normalized_volume: float | None = None,
) -> dict[str, Any]:
    """Measure positive common volume; tangent contacts remain zero-volume contacts."""

    allowed = allowed_penetration_by_pair or {}
    pass_tolerance = (
        FullAssemblyScoreConfig().unintended_penetration_normalized_volume
        if penetration_tolerance_normalized_volume is None
        else float(penetration_tolerance_normalized_volume)
    )
    if not math.isfinite(pass_tolerance) or pass_tolerance < 0:
        raise ValueError("penetration tolerance must be finite and non-negative")
    ordered = sorted(shapes_by_occurrence.items())
    diagonal = max(_bounding_diagonal([shape for _, shape in ordered]), 1e-12)
    total_volume = 0.0
    maximum_excess = 0.0
    pairs: list[dict[str, Any]] = []
    bounds = {occurrence_id: _shape_bounds(shape) for occurrence_id, shape in ordered}
    broad_phase_rejected_pair_count = 0
    for index, (one_id, one_shape) in enumerate(ordered):
        for two_id, two_shape in ordered[index + 1 :]:
            tolerance = float(allowed.get(frozenset((one_id, two_id)), 0.0))
            if not _bounds_overlap(bounds[one_id], bounds[two_id]):
                broad_phase_rejected_pair_count += 1
                pairs.append(
                    {
                        "occurrence_one": one_id,
                        "occurrence_two": two_id,
                        "intersection_volume": 0.0,
                        "normalized_intersection_volume": 0.0,
                        "allowed_normalized_volume": tolerance,
                        "excess_normalized_volume": 0.0,
                        "broad_phase_rejected": True,
                    }
                )
                continue
            operation = BRepAlgoAPI_Common(one_shape, two_shape)
            operation.Build()
            if not operation.IsDone():
                from .full_assembly_geometry import checked_common_volume

                retry = checked_common_volume(one_shape, two_shape, diagonal)
                if retry is None:
                    raise RuntimeError(
                        f"OCCT collision common-volume operation failed for {one_id}/{two_id}"
                    )
                volume = retry[0]
            else:
                volume = max(0.0, float(measure_shape_mass_rtuple(operation.Shape(), "volume")[0]))
            normalized = volume / (diagonal**3)
            excess = max(0.0, normalized - tolerance)
            total_volume += volume
            maximum_excess = max(maximum_excess, excess)
            pairs.append(
                {
                    "occurrence_one": one_id,
                    "occurrence_two": two_id,
                    "intersection_volume": volume,
                    "normalized_intersection_volume": normalized,
                    "allowed_normalized_volume": tolerance,
                    "excess_normalized_volume": excess,
                    "broad_phase_rejected": False,
                }
            )
    return {
        "assembly_diagonal_kernel_units": diagonal,
        "total_intersection_volume": total_volume,
        "maximum_excess_normalized_volume": maximum_excess,
        "penetration_tolerance_normalized_volume": pass_tolerance,
        "passed": maximum_excess <= pass_tolerance,
        "broad_phase": "OCCT axis-aligned bounding boxes; exact common-volume for overlaps",
        "broad_phase_rejected_pair_count": broad_phase_rejected_pair_count,
        "pairs": pairs,
    }


def replay_geometry_collision_report(
    case_dir: str | Path,
    *,
    allowed_penetration_by_pair: Mapping[frozenset[str], float] | None = None,
) -> dict[str, Any]:
    """Load derived STEP occurrences and measure nominal interference only.

    This path deliberately does not construct or solve constraints. It is the
    organizer evidence boundary for Geometry Assembly submissions whose native
    backend exposes parts and placements but no trustworthy Joint/Mate model.
    """

    _root, payload, _local_shapes, world_shapes, summaries = _load_full_assembly_geometry(
        case_dir, execute_hook=True
    )
    collision = collision_report(
        world_shapes,
        allowed_penetration_by_pair=allowed_penetration_by_pair,
    )
    return {
        "schema": "mate-cad-full-assembly-geometry-replay-report-1.0",
        "case_id": payload["case_id"],
        "submission_sha256": payload["sha256"],
        "part_summaries": summaries,
        "collision": collision,
    }


def replay_physical_kinematic_report(
    case_dir: str | Path,
    *,
    expected_dof: int,
    trajectory_steps: int = 5,
    allowed_penetration_by_pair: Mapping[frozenset[str], float] | None = None,
    evaluate_trajectory: bool = True,
) -> dict[str, Any]:
    """Produce backend-neutral rank, collision, and trajectory measurements.

    The public structured protocol permits legitimately underconstrained
    assemblies and source assemblies without an explicitly grounded
    occurrence.  SimpleCADAPI's native solver deliberately rejects those
    models in strict mode, so it cannot be the scoring oracle.  All submission
    backends use the same numerical SE(3) rank analysis and OCCT collision
    measurements.
    """

    if trajectory_steps < 2:
        raise ValueError("trajectory_steps must be at least two")
    _, payload, local_shapes, world_shapes, _ = _load_full_assembly_geometry(
        case_dir, execute_hook=True
    )
    return _generic_physical_kinematic_report(
        payload,
        local_shapes,
        world_shapes,
        expected_dof=expected_dof,
        trajectory_steps=trajectory_steps,
        allowed_penetration_by_pair=allowed_penetration_by_pair,
        evaluate_trajectory=evaluate_trajectory,
    )


def _generic_physical_kinematic_report(
    payload: Mapping[str, Any],
    local_shapes: Mapping[str, Any],
    world_shapes: Mapping[str, Any],
    *,
    expected_dof: int,
    trajectory_steps: int,
    allowed_penetration_by_pair: Mapping[frozenset[str], float] | None,
    evaluate_trajectory: bool = True,
) -> dict[str, Any]:
    nominal = analyze_constraint_system(payload)
    collision = collision_report(
        world_shapes,
        allowed_penetration_by_pair=allowed_penetration_by_pair,
    )
    trajectory_states: list[dict[str, Any]] = []
    unbounded_joints: list[str] = []
    movable_joints = [joint for joint in payload["joints"] if str(joint["joint_type"]) != "fixed"]
    for joint in movable_joints if evaluate_trajectory else ():
        joint_id = str(joint["joint_id"])
        try:
            samples = joint_drive_samples(joint, steps=trajectory_steps)
        except MissingJointDriveLimits:
            unbounded_joints.append(joint_id)
            continue
        for step, coordinates in enumerate(samples):
            solved = analyze_constraint_system(
                payload,
                drives={joint_id: coordinates},
                solve=True,
            )
            state_shapes = {
                occurrence_id: _transformed_shape(
                    local_shapes[occurrence_id], solved.transforms[occurrence_id]
                )
                for occurrence_id in local_shapes
            }
            state_collision = collision_report(
                state_shapes,
                allowed_penetration_by_pair=allowed_penetration_by_pair,
            )
            trajectory_states.append(
                {
                    "joint_id": joint_id,
                    "step": step,
                    "drive_coordinates": list(coordinates),
                    "solved": solved.consistent,
                    "maximum_constraint_residual": solved.maximum_absolute_residual,
                    "jacobian_rank": solved.jacobian_rank,
                    "collision_pass": state_collision["passed"],
                    "maximum_excess_normalized_volume": state_collision[
                        "maximum_excess_normalized_volume"
                    ],
                    "occurrence_world_transforms": solved.transforms,
                }
            )
    trajectory_pass = not unbounded_joints and all(
        state["solved"] and state["collision_pass"] for state in trajectory_states
    )
    return {
        "schema": FULL_ASSEMBLY_REPLAY_REPORT_SCHEMA,
        "backend": "mate-cad-se3-rank-plus-occt",
        "supported_joint_types": sorted(_MOTION_DOF_TYPES),
        "case_id": payload["case_id"],
        "submission_sha256": payload["sha256"],
        "geometry_load_pass": True,
        "editable_replay_pass": True,
        "constraint_solved": nominal.consistent,
        "maximum_constraint_residual": nominal.maximum_absolute_residual,
        "constraint_jacobian_rank": nominal.jacobian_rank,
        "constraint_count": nominal.constraint_count,
        "redundant_constraint_count": nominal.redundant_constraint_count,
        "predicted_nominal_dof": nominal.degrees_of_freedom,
        "expected_dof": expected_dof,
        "dof_match": nominal.degrees_of_freedom == expected_dof,
        "rank_certification": "numerical SE(3) constraint Jacobian",
        "collision": collision,
        "trajectory_applicable": evaluate_trajectory and bool(movable_joints),
        "trajectory_unavailable_reason": (
            None
            if evaluate_trajectory or not movable_joints
            else "source does not provide finite enabled limits for every movable coordinate"
        ),
        "trajectory_state_count": len(trajectory_states),
        "trajectory_pass": trajectory_pass,
        "trajectory_states": trajectory_states,
        **({"trajectory_unbounded_joint_ids": unbounded_joints} if unbounded_joints else {}),
        "topology_stable": True,
    }


_MOTION_DOF_TYPES = frozenset(
    {"fixed", "revolute", "prismatic", "cylindrical", "pin_slot", "planar", "ball"}
)


def replay_full_assembly_payload_shapes(
    payload: Mapping[str, Any],
    shapes_by_part: Mapping[str, Any],
    *,
    expected_dof: int,
    trajectory_steps: int = 5,
    evaluate_trajectory: bool = True,
    allowed_penetration_by_pair: Mapping[frozenset[str], float] | None = None,
) -> dict[str, Any]:
    """Replay an already loaded private oracle program without copying STEP files."""

    validated = validate_full_assembly_submission_payload(payload)
    expected_parts = {str(part["part_id"]) for part in validated["parts"]}
    if set(shapes_by_part) != expected_parts:
        raise ValueError("loaded private shapes must cover every oracle part exactly")
    local_shapes = {
        str(occurrence["occurrence_id"]): shapes_by_part[str(occurrence["part_id"])]
        for occurrence in validated["occurrences"]
    }
    world_shapes = {
        str(occurrence["occurrence_id"]): _transformed_shape(
            local_shapes[str(occurrence["occurrence_id"])], occurrence["world_transform"]
        )
        for occurrence in validated["occurrences"]
    }
    return _generic_physical_kinematic_report(
        validated,
        local_shapes,
        world_shapes,
        expected_dof=expected_dof,
        trajectory_steps=trajectory_steps,
        allowed_penetration_by_pair=allowed_penetration_by_pair,
        evaluate_trajectory=evaluate_trajectory,
    )
