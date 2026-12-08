"""Backend-neutral SE(3) constraint residuals, rank/DOF, and driven solve."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .full_assembly_evaluation import validate_full_assembly_submission_payload

_MOTION_DOF = {
    "fixed": 0,
    "revolute": 1,
    "prismatic": 1,
    "cylindrical": 2,
    "pin_slot": 2,
    "planar": 3,
    "ball": 3,
}


class MissingJointDriveLimits(ValueError):
    """A joint is allowed to move but has no complete finite sampling range."""


@dataclass(frozen=True)
class ConstraintSystemReport:
    residual_norm: float
    maximum_absolute_residual: float
    jacobian_rank: int
    variable_count: int
    constraint_count: int
    degrees_of_freedom: int
    redundant_constraint_count: int
    consistent: bool
    transforms: Mapping[str, Mapping[str, list[float]]]
    iterations: int


def _unit(value: Sequence[float], *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain three finite values")
    length = float(np.linalg.norm(result))
    if length <= 1e-12:
        raise ValueError(f"{name} must be non-zero")
    return result / length


def _skew(value: np.ndarray) -> np.ndarray:
    x, y, z = value
    return np.asarray(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))


def _exp_rotation(value: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(value))
    if angle <= 1e-12:
        return np.eye(3) + _skew(value)
    axis = value / angle
    cross = _skew(axis)
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def _rotation_vector(rotation: np.ndarray) -> np.ndarray:
    cosine = max(-1.0, min(1.0, (float(np.trace(rotation)) - 1.0) / 2.0))
    angle = math.acos(cosine)
    if angle <= 1e-10:
        return np.asarray(
            (
                (rotation[2, 1] - rotation[1, 2]) / 2.0,
                (rotation[0, 2] - rotation[2, 0]) / 2.0,
                (rotation[1, 0] - rotation[0, 1]) / 2.0,
            )
        )
    # The generic sin(angle) formula becomes ill-conditioned well before the
    # exact pi branch.  Fusion commonly uses +/-pi as a hard revolute limit.
    if abs(math.pi - angle) <= 1e-4:
        diagonal = np.maximum((np.diag(rotation) + 1.0) / 2.0, 0.0)
        axis = np.sqrt(diagonal)
        axis[1] = math.copysign(axis[1], rotation[0, 1] + rotation[1, 0])
        axis[2] = math.copysign(axis[2], rotation[0, 2] + rotation[2, 0])
        return _unit(axis, name="pi rotation axis") * angle
    axis = np.asarray(
        (
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        )
    ) / (2.0 * math.sin(angle))
    return axis * angle


def _transform(value: Mapping[str, Any]) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = np.column_stack(
        [np.asarray(value[field], dtype=float) for field in ("x_axis", "y_axis", "z_axis")]
    )
    result[:3, 3] = np.asarray(value["origin"], dtype=float)
    return result


def _serialized(value: np.ndarray) -> dict[str, list[float]]:
    return {
        "origin": [float(item) for item in value[:3, 3]],
        "x_axis": [float(item) for item in value[:3, 0]],
        "y_axis": [float(item) for item in value[:3, 1]],
        "z_axis": [float(item) for item in value[:3, 2]],
    }


def _connector(value: Mapping[str, Any]) -> np.ndarray:
    origin = np.asarray(value.get("origin", (0.0, 0.0, 0.0)), dtype=float)
    z_axis = _unit(value.get("axis", (0.0, 0.0, 1.0)), name="connector axis")
    reference = value.get("reference_axis")
    if reference is None:
        reference = (1.0, 0.0, 0.0) if abs(z_axis[0]) < 0.9 else (0.0, 1.0, 0.0)
    x_source = _unit(reference, name="connector reference_axis")
    x_axis = x_source - float(np.dot(x_source, z_axis)) * z_axis
    x_axis = _unit(x_axis, name="connector transverse axis")
    y_axis = np.cross(z_axis, x_axis)
    result = np.eye(4)
    result[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    result[:3, 3] = origin
    return result


def _relative_connector(
    joint: Mapping[str, Any], transforms: Mapping[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    one = transforms[str(joint["occurrence_one"])] @ _connector(joint["connector_one"])
    two = transforms[str(joint["occurrence_two"])] @ _connector(joint["connector_two"])
    relative = np.linalg.inv(one) @ two
    return relative[:3, 3], _rotation_vector(relative[:3, :3])


def _forbidden_residual(kind: str, translation: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    if kind == "fixed":
        return np.concatenate((translation, rotation))
    if kind == "revolute":
        return np.concatenate((translation, rotation[:2]))
    if kind == "prismatic":
        return np.concatenate((translation[:2], rotation))
    if kind == "cylindrical":
        return np.concatenate((translation[:2], rotation[:2]))
    if kind == "pin_slot":
        return np.concatenate((translation[1:], rotation[:2]))
    if kind == "planar":
        return np.concatenate((translation[2:3], rotation[:2]))
    if kind == "ball":
        return translation
    raise ValueError(f"unsupported joint type: {kind}")


def _allowed_coordinates(kind: str, translation: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    if kind == "fixed":
        return np.empty(0)
    if kind == "revolute":
        return rotation[2:3]
    if kind == "prismatic":
        return translation[2:3]
    if kind == "cylindrical":
        return np.asarray((translation[2], rotation[2]))
    if kind == "pin_slot":
        return np.asarray((translation[0], rotation[2]))
    if kind == "planar":
        return np.asarray((translation[0], translation[1], rotation[2]))
    if kind == "ball":
        return rotation
    raise ValueError(f"unsupported joint type: {kind}")


def _assembly_diagonal(payload: Mapping[str, Any]) -> float:
    origins = np.asarray(
        [row["world_transform"]["origin"] for row in payload["occurrences"]], dtype=float
    )
    span = np.ptp(origins, axis=0)
    return max(float(np.linalg.norm(span)), 1.0)


def _variables(
    payload: Mapping[str, Any], values: np.ndarray
) -> tuple[dict[str, np.ndarray], list[str]]:
    grounded = set(str(value) for value in payload["grounded_occurrence_ids"])
    movable = sorted(
        str(row["occurrence_id"])
        for row in payload["occurrences"]
        if str(row["occurrence_id"]) not in grounded
    )
    base = {
        str(row["occurrence_id"]): _transform(row["world_transform"])
        for row in payload["occurrences"]
    }
    transforms = dict(base)
    for index, occurrence_id in enumerate(movable):
        delta = values[index * 6 : index * 6 + 6]
        transform = base[occurrence_id].copy()
        transform[:3, :3] = _exp_rotation(delta[3:]) @ transform[:3, :3]
        transform[:3, 3] += delta[:3]
        transforms[occurrence_id] = transform
    return transforms, movable


def _residual(
    payload: Mapping[str, Any],
    values: np.ndarray,
    drives: Mapping[str, Sequence[float]],
) -> np.ndarray:
    transforms, _ = _variables(payload, values)
    diagonal = _assembly_diagonal(payload)
    result: list[float] = []
    for joint in payload["joints"]:
        translation, rotation = _relative_connector(joint, transforms)
        kind = str(joint["joint_type"])
        forbidden = _forbidden_residual(kind, translation / diagonal, rotation)
        result.extend(float(value) for value in forbidden)
        joint_id = str(joint["joint_id"])
        if joint_id in drives:
            target = np.asarray(drives[joint_id], dtype=float)
            coordinate = _allowed_coordinates(kind, translation, rotation)
            translation_dimensions = {
                "prismatic": (0,),
                "cylindrical": (0,),
                "pin_slot": (0,),
                "planar": (0, 1),
            }.get(kind, ())
            scaled = coordinate.copy()
            target_scaled = target.copy()
            for dimension in translation_dimensions:
                scaled[dimension] /= diagonal
                target_scaled[dimension] /= diagonal
            if target.shape != scaled.shape or not np.all(np.isfinite(target)):
                raise ValueError(f"drive {joint_id} has the wrong coordinate dimension")
            difference = scaled - target_scaled
            angular_dimensions = {
                "revolute": (0,),
                "cylindrical": (1,),
                "pin_slot": (1,),
                "planar": (2,),
            }.get(kind, ())
            for dimension in angular_dimensions:
                # Axial angles live on the unit circle: +pi and -pi are the same state. A
                # raw subtraction makes the solver discontinuous exactly at a
                # common Fusion limit endpoint.
                difference[dimension] = math.atan2(
                    math.sin(float(difference[dimension])),
                    math.cos(float(difference[dimension])),
                )
            result.extend(float(value) for value in difference)
    return np.asarray(result, dtype=float)


def _jacobian(
    function: Any, values: np.ndarray, residual: np.ndarray, *, step: float = 1e-7
) -> np.ndarray:
    result = np.empty((len(residual), len(values)), dtype=float)
    for column in range(len(values)):
        perturbed = values.copy()
        perturbed[column] += step
        result[:, column] = (function(perturbed) - residual) / step
    return result


def analyze_constraint_system(
    payload: Mapping[str, Any],
    *,
    drives: Mapping[str, Sequence[float]] | None = None,
    solve: bool = False,
    tolerance: float = 1e-7,
    maximum_iterations: int = 30,
) -> ConstraintSystemReport:
    """Evaluate residuals and numerical rank, optionally solving driven coordinates."""

    validated = validate_full_assembly_submission_payload(payload)
    for joint in validated["joints"]:
        if not isinstance(joint.get("connector_one"), Mapping) or not isinstance(
            joint.get("connector_two"), Mapping
        ):
            raise ValueError("generic constraint analysis requires explicit connector frames")
    drives = drives or {}
    known_joint_ids = {str(joint["joint_id"]) for joint in validated["joints"]}
    if set(drives) - known_joint_ids:
        raise ValueError("drive references an unknown joint")
    _, movable = _variables(
        validated,
        np.zeros(
            6
            * sum(
                str(row["occurrence_id"]) not in set(validated["grounded_occurrence_ids"])
                for row in validated["occurrences"]
            )
        ),
    )
    values = np.zeros(6 * len(movable), dtype=float)

    iterations = 0
    if solve and values.size:
        # Continuation avoids starting a periodic angular solve exactly at the
        # branch cut (for example a source limit of -pi).  Connector frames are
        # defined at the nominal state, so zero is the canonical drive origin.
        fractions = (0.25, 0.5, 0.75, 1.0) if drives else (1.0,)
        for fraction in fractions:
            active_drives = {
                joint_id: tuple(float(value) * fraction for value in target)
                for joint_id, target in drives.items()
            }

            def stage_function(
                candidate: np.ndarray,
                selected_drives: Mapping[str, Sequence[float]] = active_drives,
            ) -> np.ndarray:
                return _residual(validated, candidate, selected_drives)

            damping = 1e-10
            for _ in range(maximum_iterations):
                iterations += 1
                residual = stage_function(values)
                if float(np.max(np.abs(residual), initial=0.0)) <= tolerance:
                    break
                jacobian = _jacobian(stage_function, values, residual)
                left = jacobian.T @ jacobian + damping * np.eye(len(values))
                right = -(jacobian.T @ residual)
                delta = np.linalg.solve(left, right)
                baseline = float(np.linalg.norm(residual))
                step = 1.0
                accepted = False
                while step >= 1e-4:
                    candidate = values + step * delta
                    if float(np.linalg.norm(stage_function(candidate))) < baseline:
                        values = candidate
                        accepted = True
                        break
                    step *= 0.5
                if not accepted:
                    break
                if float(np.linalg.norm(step * delta)) <= tolerance:
                    break

    def function(candidate: np.ndarray) -> np.ndarray:
        return _residual(validated, candidate, drives)

    residual = function(values)
    jacobian = (
        _jacobian(function, values, residual) if values.size else np.zeros((len(residual), 0))
    )
    rank = int(np.linalg.matrix_rank(jacobian, tol=1e-7))
    transforms, _ = _variables(validated, values)
    maximum = float(np.max(np.abs(residual), initial=0.0))
    return ConstraintSystemReport(
        residual_norm=float(np.linalg.norm(residual)),
        maximum_absolute_residual=maximum,
        jacobian_rank=rank,
        variable_count=len(values),
        constraint_count=len(residual),
        degrees_of_freedom=max(0, len(values) - rank),
        redundant_constraint_count=max(0, len(residual) - rank),
        consistent=maximum <= tolerance,
        transforms={key: _serialized(value) for key, value in sorted(transforms.items())},
        iterations=iterations,
    )


def joint_drive_samples(joint: Mapping[str, Any], *, steps: int) -> tuple[tuple[float, ...], ...]:
    """Return deterministic finite-limit samples for every motion coordinate."""

    if steps < 2:
        raise ValueError("joint drive sampling requires at least two steps")
    kind = str(joint["joint_type"])
    dimensions = _MOTION_DOF[kind]
    if dimensions == 0:
        return ()
    motion = joint.get("motion")
    if motion is None:
        raise MissingJointDriveLimits("movable joint requires finite limits for every DOF")
    if not isinstance(motion, Mapping):
        raise ValueError("movable joint requires a motion object")
    limits = motion.get("coordinate_limits")
    if limits is None or isinstance(limits, list) and len(limits) < dimensions:
        raise MissingJointDriveLimits("movable joint requires finite limits for every DOF")
    if not isinstance(limits, list) or len(limits) > dimensions:
        raise ValueError("movable joint requires finite limits for every DOF")
    endpoints: list[tuple[float, float]] = []
    for limit in limits:
        if not isinstance(limit, Mapping):
            raise ValueError("joint coordinate limit must be an object")
        lower, upper = limit.get("lower"), limit.get("upper")
        if not isinstance(lower, (int, float)) or not isinstance(upper, (int, float)):
            raise ValueError("joint coordinate limits must be finite")
        if not math.isfinite(float(lower)) or not math.isfinite(float(upper)) or lower > upper:
            raise ValueError("joint coordinate limits are invalid")
        endpoints.append((float(lower), float(upper)))
    samples = []
    for step in range(steps):
        fraction = step / (steps - 1)
        samples.append(tuple(lower + fraction * (upper - lower) for lower, upper in endpoints))
    return tuple(samples)
