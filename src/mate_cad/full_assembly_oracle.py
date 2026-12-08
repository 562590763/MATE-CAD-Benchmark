"""Convert normalized private GT into the same executable Full-Assembly constraint semantics."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .full_assembly_constraints import analyze_constraint_system
from .full_assembly_evaluation import FULL_ASSEMBLY_SUBMISSION_SCHEMA, canonical_truth_structure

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


def _transform(value: Mapping[str, Any]) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = np.column_stack(
        [np.asarray(value[field], dtype=float) for field in ("x_axis", "y_axis", "z_axis")]
    )
    result[:3, 3] = np.asarray(value["origin"], dtype=float)
    return result


def _unit(value: Sequence[float]) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    length = float(np.linalg.norm(result))
    if result.shape != (3,) or not np.all(np.isfinite(result)) or length <= 1e-12:
        raise ValueError("oracle connector direction must be finite and non-zero")
    return result / length


def _perpendicular(axis: np.ndarray) -> np.ndarray:
    source = np.asarray((1.0, 0.0, 0.0)) if abs(axis[0]) < 0.9 else np.asarray((0.0, 1.0, 0.0))
    return _unit(source - float(np.dot(source, axis)) * axis)


def _common_world_frame(
    joint: Mapping[str, Any], world_one: np.ndarray, world_two: np.ndarray
) -> np.ndarray:
    sides = [joint.get("side_one"), joint.get("side_two"), joint.get("joint_geometry")]
    source = next((side for side in sides if isinstance(side, Mapping)), {})
    origin = source.get("origin") if isinstance(source, Mapping) else None
    if origin is None:
        origin = ((world_one[:3, 3] + world_two[:3, 3]) / 2.0).tolist()
    primary = source.get("primary_axis_vector") if isinstance(source, Mapping) else None
    if primary is None:
        primary = (0.0, 0.0, 1.0)
    z_axis = _unit(primary)
    secondary = source.get("secondary_axis_vector") if isinstance(source, Mapping) else None
    x_axis = _unit(secondary) if secondary is not None else _perpendicular(z_axis)
    x_axis = _unit(x_axis - float(np.dot(x_axis, z_axis)) * z_axis)
    y_axis = np.cross(z_axis, x_axis)
    result = np.eye(4)
    result[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    result[:3, 3] = np.asarray(origin, dtype=float)
    return result


def _local_connector(world_occurrence: np.ndarray, common_world: np.ndarray) -> dict[str, Any]:
    local = np.linalg.inv(world_occurrence) @ common_world
    return {
        "entity_type": "axis",
        "entity_index": None,
        "origin": [float(value) for value in local[:3, 3]],
        "axis": [float(value) for value in local[:3, 2]],
        "reference_axis": [float(value) for value in local[:3, 0]],
    }


def _enabled_limits(motion: Mapping[str, Any], prefix: str) -> dict[str, float] | None:
    limits = motion.get(f"{prefix}_limits")
    if not isinstance(limits, Mapping):
        return None
    if (
        limits.get("is_minimum_value_enabled") is not True
        or limits.get("is_maximum_value_enabled") is not True
    ):
        return None
    lower, upper = limits.get("minimum_value"), limits.get("maximum_value")
    if not isinstance(lower, (int, float)) or not isinstance(upper, (int, float)):
        return None
    return {"lower": float(lower), "upper": float(upper)}


def _coordinate_limits(motion: Mapping[str, Any]) -> list[dict[str, float]] | None:
    kind = str(motion["joint_type"])
    prefixes = {
        "fixed": (),
        "revolute": ("rotation",),
        "prismatic": ("slide",),
        "cylindrical": ("slide", "rotation"),
        "pin_slot": ("slide", "rotation"),
        "planar": ("primary_slide", "secondary_slide", "rotation"),
        "ball": ("roll", "pitch", "yaw"),
    }[kind]
    result = [_enabled_limits(motion, prefix) for prefix in prefixes]
    return [value for value in result if value is not None] if all(result) else None


def build_full_assembly_oracle_program(ground_truth: Mapping[str, Any]) -> dict[str, Any]:
    """Convert reference assembly records into an in-memory constraint program."""

    case_id = ground_truth.get("case_id")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("ground truth has no case_id")
    instances = ground_truth.get("instances")
    if (
        not isinstance(instances, Sequence)
        or isinstance(instances, (str, bytes))
        or len(instances) < 2
    ):
        raise ValueError("ground truth must contain at least two instances")
    structure = canonical_truth_structure(ground_truth)
    occurrences: list[dict[str, Any]] = []
    worlds: dict[str, np.ndarray] = {}
    for occurrence in structure["occurrences"]:
        instance_id = str(occurrence["occurrence_id"])
        occurrences.append(
            {
                "occurrence_id": instance_id,
                "part_id": str(occurrence["part_id"]),
                "parent_assembly_id": str(occurrence["parent_assembly_id"]),
                "local_transform": occurrence["local_transform"],
                "world_transform": occurrence["world_transform"],
            }
        )
        worlds[instance_id] = _transform(occurrence["world_transform"])
    joints: list[dict[str, Any]] = []
    trajectory_eligible = True
    for joint in ground_truth.get("joints", []):
        one, two = str(joint["instance_one"]), str(joint["instance_two"])
        common = _common_world_frame(joint, worlds[one], worlds[two])
        motion = joint["motion"]
        limits = _coordinate_limits(motion)
        kind = str(motion["joint_type"])
        if kind != "fixed" and limits is None:
            trajectory_eligible = False
        joints.append(
            {
                "joint_id": str(joint["joint_id"]),
                "joint_type": kind,
                "occurrence_one": one,
                "occurrence_two": two,
                "connector_one": _local_connector(worlds[one], common),
                "connector_two": _local_connector(worlds[two], common),
                "motion": {"coordinate_limits": limits} if limits is not None else {},
            }
        )
    parts = [
        {
            "part_id": str(part["part_id"]),
            "geometry_file": f"private/{part['part_id']}.step",
            "geometry_sha256": str(part["geometry"]["step"]["sha256"]),
        }
        for part in ground_truth.get("parts", [])
    ]
    body = {
        "schema": FULL_ASSEMBLY_SUBMISSION_SCHEMA,
        "case_id": case_id,
        "units": {"angle": "radian", "length": "centimeter"},
        "parts": parts,
        "assemblies": structure["assemblies"],
        "occurrences": occurrences,
        "joints": joints,
        "grounded_occurrence_ids": sorted(
            str(instance["instance_id"])
            for instance in instances
            if instance.get("grounded") is True
        ),
        "replay_file": "private/replay.py",
    }
    program = {**body, "sha256": _sha(body)}
    report = analyze_constraint_system(program)
    return {
        "program": program,
        "constraint_report": {
            "consistent": report.consistent,
            "maximum_absolute_residual": report.maximum_absolute_residual,
            "jacobian_rank": report.jacobian_rank,
            "constraint_count": report.constraint_count,
            "redundant_constraint_count": report.redundant_constraint_count,
            "degrees_of_freedom": report.degrees_of_freedom,
        },
        "trajectory_eligible": trajectory_eligible,
        "trajectory_reason": (
            "all movable coordinates have source-enabled finite limits"
            if trajectory_eligible
            else "one or more movable coordinates lack source-enabled finite limits"
        ),
    }
