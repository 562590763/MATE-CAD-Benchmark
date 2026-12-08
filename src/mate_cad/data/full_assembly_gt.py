"""Backend-neutral, hash-bound ground truth for one complete CAD assembly."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np


FULL_ASSEMBLY_GT_SCHEMA = "mate-cad-full-assembly-ground-truth-1.0"
_PROVENANCE_VALUES = {"source", "deterministically_derived", "unavailable"}

_JOINT_TYPE_MAP = {
    "RigidJointType": "fixed",
    "RevoluteJointType": "revolute",
    "SliderJointType": "prismatic",
    "CylindricalJointType": "cylindrical",
    "PinSlotJointType": "pin_slot",
    "PlanarJointType": "planar",
    "BallJointType": "ball",
}
_JOINT_DIRECTIONS = {
    "XAxisJointDirection",
    "YAxisJointDirection",
    "ZAxisJointDirection",
}
_MOTION_DIRECTION_FIELDS = (
    "rotation_axis",
    "slide_direction",
    "primary_slide_direction",
    "secondary_slide_direction",
    "normal_direction",
    "pitch_direction",
    "yaw_direction",
)
_MOTION_VECTOR_FIELDS = (
    "rotation_axis_vector",
    "slide_direction_vector",
    "primary_slide_direction_vector",
    "secondary_slide_direction_vector",
)
_MOTION_SCALAR_FIELDS = (
    "rotation_value",
    "slide_value",
    "primary_slide_value",
    "secondary_slide_value",
    "roll_value",
    "pitch_value",
    "yaw_value",
)
_MOTION_LIMIT_PREFIXES = (
    "rotation",
    "slide",
    "primary_slide",
    "secondary_slide",
    "roll",
    "pitch",
    "yaw",
)


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _sha(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _vector(value: Any, *, name: str) -> list[float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    try:
        return [_finite(value[key], name=f"{name}.{key}") for key in ("x", "y", "z")]
    except KeyError as error:
        raise ValueError(f"{name} must contain x/y/z") from error


def _unit_vector(value: Any, *, name: str) -> list[float]:
    result = _vector(value, name=name)
    if not math.isclose(float(np.linalg.norm(result)), 1.0, abs_tol=1e-6, rel_tol=1e-6):
        raise ValueError(f"{name} must be a unit vector")
    return result


def _transform(value: Any, *, name: str) -> dict[str, list[float]]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    result = {
        "origin": _vector(value.get("origin"), name=f"{name}.origin"),
        "x_axis": _vector(value.get("x_axis"), name=f"{name}.x_axis"),
        "y_axis": _vector(value.get("y_axis"), name=f"{name}.y_axis"),
        "z_axis": _vector(value.get("z_axis"), name=f"{name}.z_axis"),
    }
    axes = np.column_stack([result["x_axis"], result["y_axis"], result["z_axis"]])
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6, rtol=1e-6):
        raise ValueError(f"{name} axes are not orthonormal")
    if not math.isclose(float(np.linalg.det(axes)), 1.0, abs_tol=1e-6, rel_tol=1e-6):
        raise ValueError(f"{name} axes are not right-handed")
    return result


def _serialized_transform(value: Any, *, name: str) -> np.ndarray:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")

    result = np.eye(4, dtype=float)
    result[:3, :3] = np.column_stack(
        [
            _serialized_vector(value.get(field), name=f"{name}.{field}", unit=True)
            for field in ("x_axis", "y_axis", "z_axis")
        ]
    )
    result[:3, 3] = _serialized_vector(value.get("origin"), name=f"{name}.origin")
    if not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-6, rtol=1e-6):
        raise ValueError(f"{name} axes are not orthonormal")
    if not math.isclose(float(np.linalg.det(result[:3, :3])), 1.0, abs_tol=1e-6, rel_tol=1e-6):
        raise ValueError(f"{name} axes are not right-handed")
    return result


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _pointer_token(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _leaf_items(value: Any, tokens: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], Any]]:
    if isinstance(value, Mapping):
        if not value:
            return [(tokens, value)]
        result: list[tuple[tuple[str, ...], Any]] = []
        for key, child in value.items():
            result.extend(_leaf_items(child, (*tokens, str(key))))
        return result
    if isinstance(value, (list, tuple)):
        if not value:
            return [(tokens, value)]
        result = []
        for index, child in enumerate(value):
            result.extend(_leaf_items(child, (*tokens, str(index))))
        return result
    return [(tokens, value)]


def _pointer(tokens: tuple[str, ...]) -> str:
    return "/" + "/".join(_pointer_token(token) for token in tokens)


def _provenance_for(tokens: tuple[str, ...], value: Any) -> str:
    if value is None:
        return "unavailable"
    if not tokens:
        return "deterministically_derived"
    top = tokens[0]
    if top == "assembly_properties":
        return "source"
    if top == "source_binding" and len(tokens) > 1:
        return "source" if tokens[1] == "assembly_relative_path" else "deterministically_derived"
    if top == "parts" and len(tokens) > 2:
        field = tokens[2]
        if field in {
            "source_body_id",
            "name",
            "source_type",
            "material",
            "appearance",
            "physical_properties",
        }:
            return "source"
        if field == "geometry" and len(tokens) > 4 and tokens[4] == "filename":
            return "source"
    if top == "occurrences" and len(tokens) > 2:
        field = tokens[2]
        if field in {
            "source_occurrence_id",
            "component_id",
            "name",
            "source_type",
            "timeline_index",
            "is_visible",
            "is_grounded",
            "physical_properties",
            "local_transform",
        }:
            return "source"
    if top == "instances" and len(tokens) > 2:
        field = tokens[2]
        if field in {"component_id", "grounded", "local_transform"}:
            return "source"
    if top == "joints" and len(tokens) > 2:
        field = tokens[2]
        if field in {
            "source_joint_id",
            "source_metadata",
            "motion",
            "side_one",
            "side_two",
            "joint_geometry",
            "offset",
            "angle",
            "is_flipped",
        }:
            return "source"
    if top == "contacts" and len(tokens) > 2 and tokens[2] != "contact_id":
        return "source"
    if (
        top == "bom"
        and len(tokens) > 2
        and tokens[2]
        in {
            "component_id",
            "component_name",
            "part_number",
        }
    ):
        return "source"
    return "deterministically_derived"


def _field_provenance(payload: Mapping[str, Any]) -> dict[str, str]:
    result = {
        _pointer(tokens): _provenance_for(tokens, value) for tokens, value in _leaf_items(payload)
    }
    result["/sha256"] = "deterministically_derived"
    return dict(sorted(result.items()))


def _serialized_vector(value: Any, *, name: str, unit: bool = False) -> np.ndarray:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must contain three numbers")
    result = np.asarray([_finite(item, name=name) for item in value], dtype=float)
    if unit and not math.isclose(float(np.linalg.norm(result)), 1.0, abs_tol=1e-6, rel_tol=1e-6):
        raise ValueError(f"{name} must be a unit vector")
    return result


def _parameter(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = value.get("value")
    if value is None:
        return None
    return _finite(value, name="joint parameter")


def _motion_payload(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("joint_motion must be an object")
    source_type = str(value.get("joint_type", ""))
    try:
        normalized = _JOINT_TYPE_MAP[source_type]
    except KeyError as error:
        raise ValueError(f"unsupported full-assembly joint type: {source_type!r}") from error
    result: dict[str, Any] = {
        "joint_type": normalized,
        "source_joint_type": source_type,
    }
    recognized = {"joint_type"}
    for field in _MOTION_DIRECTION_FIELDS:
        if field in value and value[field] is not None:
            direction = value[field]
            if direction not in _JOINT_DIRECTIONS:
                raise ValueError(f"joint_motion.{field} has an unsupported direction")
            result[field] = direction
        if field in value:
            recognized.add(field)
    for field in _MOTION_VECTOR_FIELDS:
        if field in value and value[field] is not None:
            result[field] = _unit_vector(value[field], name=f"joint_motion.{field}")
        if field in value:
            recognized.add(field)
    for field in _MOTION_SCALAR_FIELDS:
        if field in value and value[field] is not None:
            result[field] = _parameter(value[field])
        if field in value:
            recognized.add(field)
    for prefix in _MOTION_LIMIT_PREFIXES:
        key = f"{prefix}_limits"
        if key not in value:
            continue
        recognized.add(key)
        raw_limits = value[key]
        if raw_limits is None:
            continue
        if not isinstance(raw_limits, Mapping):
            raise ValueError(f"joint_motion.{key} must be an object or null")
        limits: dict[str, float | bool] = {}
        for field in ("minimum_value", "maximum_value", "rest_value"):
            if field in raw_limits and raw_limits[field] is not None:
                limits[field] = _finite(raw_limits[field], name=f"joint_motion.{key}.{field}")
        for field in (
            "is_minimum_value_enabled",
            "is_maximum_value_enabled",
            "is_rest_value_enabled",
        ):
            if field in raw_limits:
                if not isinstance(raw_limits[field], bool):
                    raise ValueError(f"joint_motion.{key}.{field} must be boolean")
                limits[field] = raw_limits[field]
        unknown_limit_fields = set(raw_limits) - {
            "minimum_value",
            "maximum_value",
            "rest_value",
            "is_minimum_value_enabled",
            "is_maximum_value_enabled",
            "is_rest_value_enabled",
        }
        if unknown_limit_fields:
            raise ValueError(
                f"unsupported fields in joint_motion.{key}: {sorted(unknown_limit_fields)}"
            )
        for enabled_field, value_field in (
            ("is_minimum_value_enabled", "minimum_value"),
            ("is_maximum_value_enabled", "maximum_value"),
            ("is_rest_value_enabled", "rest_value"),
        ):
            if limits.get(enabled_field) is True and value_field not in limits:
                raise ValueError(f"joint_motion.{key} enables missing {value_field}")
        minimum = limits.get("minimum_value")
        maximum = limits.get("maximum_value")
        rest = limits.get("rest_value")
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(f"joint_motion.{key} has reversed limits")
        if (
            rest is not None
            and limits.get("is_rest_value_enabled") is True
            and (
                (limits.get("is_minimum_value_enabled") is True and rest < minimum)
                or (limits.get("is_maximum_value_enabled") is True and rest > maximum)
            )
        ):
            raise ValueError(f"joint_motion.{key} rest is outside limits")
        result[key] = limits
    unknown_fields = set(value) - recognized
    if unknown_fields:
        raise ValueError(f"unsupported joint_motion fields: {sorted(unknown_fields)}")
    required_directions = {
        "revolute": {"rotation_axis"},
        "prismatic": {"slide_direction"},
        "cylindrical": {"rotation_axis"},
        "pin_slot": {"rotation_axis", "slide_direction"},
        "planar": {"normal_direction", "primary_slide_direction"},
        "ball": {"pitch_direction", "yaw_direction"},
    }
    if not required_directions.get(normalized, set()) <= set(result):
        raise ValueError("joint_motion is missing required direction fields")
    return result


def _tree_occurrence_ids(subtree: Mapping[str, Any]) -> set[str]:
    result: set[str] = set()
    for source_occurrence, child in subtree.items():
        occurrence_id = str(source_occurrence)
        if occurrence_id in result:
            raise ValueError(f"duplicate hierarchy occurrence: {occurrence_id}")
        if not isinstance(child, Mapping):
            raise ValueError(f"hierarchy subtree for {occurrence_id} must be an object")
        result.add(occurrence_id)
        descendants = _tree_occurrence_ids(child)
        if result & descendants:
            raise ValueError(f"duplicate hierarchy occurrence below {occurrence_id}")
        result.update(descendants)
    return result


def _transform_matrix(value: Mapping[str, list[float]]) -> np.ndarray:
    result = np.eye(4, dtype=float)
    result[:3, :3] = np.column_stack([value["x_axis"], value["y_axis"], value["z_axis"]])
    result[:3, 3] = value["origin"]
    return result


def validate_full_assembly_ground_truth(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate hash integrity and the complete normalized assembly graph."""

    if not isinstance(payload, dict) or payload.get("schema") != FULL_ASSEMBLY_GT_SCHEMA:
        raise ValueError("unsupported full assembly ground-truth schema")
    expected = payload.get("sha256")
    if not _valid_sha256(expected):
        raise ValueError("full assembly ground truth has no valid sha256")
    unhashed = dict(payload)
    del unhashed["sha256"]
    if _sha(unhashed) != expected:
        raise ValueError("full assembly ground-truth sha256 mismatch")
    # Dataclass ``to_dict`` values contain tuples, while persisted JSON contains
    # arrays.  Normalize both callers through the same JSON representation before
    # applying schema checks.
    try:
        payload = json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("full assembly ground truth is not strict JSON") from error
    provenance = payload.get("field_provenance")
    if not isinstance(provenance, dict):
        raise ValueError("ground-truth field_provenance must be an object")
    semantic_payload = {
        key: value for key, value in payload.items() if key not in {"field_provenance", "sha256"}
    }
    leaf_values = {_pointer(tokens): value for tokens, value in _leaf_items(semantic_payload)}
    leaf_values["/sha256"] = payload["sha256"]
    if set(provenance) != set(leaf_values):
        raise ValueError("ground-truth field provenance does not cover every leaf")
    if any(label not in _PROVENANCE_VALUES for label in provenance.values()):
        raise ValueError("ground-truth field provenance has an invalid label")
    if any(
        provenance[pointer] != "unavailable"
        for pointer, value in leaf_values.items()
        if value is None
    ):
        raise ValueError("ground-truth null fields must be marked unavailable")
    if not isinstance(payload.get("case_id"), str) or not payload["case_id"]:
        raise ValueError("ground-truth case_id must be non-empty")
    source_binding = payload.get("source_binding")
    if not isinstance(source_binding, Mapping):
        raise ValueError("ground-truth source_binding must be an object")
    if not isinstance(source_binding.get("source_id"), str) or not source_binding["source_id"]:
        raise ValueError("ground-truth source binding has no source_id")
    source_path = source_binding.get("assembly_relative_path")
    if not isinstance(source_path, str) or not source_path:
        raise ValueError("ground-truth source binding has no assembly path")
    parsed_source_path = PurePosixPath(source_path)
    if parsed_source_path.is_absolute() or ".." in parsed_source_path.parts:
        raise ValueError("ground-truth source binding contains an unsafe path")
    if not _valid_sha256(source_binding.get("assembly_json_sha256")):
        raise ValueError("ground-truth source binding has no valid assembly hash")
    if payload.get("units") != {"length": "centimeter", "angle": "radian"}:
        raise ValueError("ground-truth units are unsupported")
    if not isinstance(payload.get("assembly_properties"), Mapping):
        raise ValueError("ground-truth assembly_properties must be an object")
    for name in (
        "parts",
        "occurrences",
        "instances",
        "hierarchy_edges",
        "joints",
        "contacts",
        "bom",
    ):
        if not isinstance(payload.get(name), list):
            raise ValueError(f"ground truth {name} must be an array")
        if not all(isinstance(item, Mapping) for item in payload[name]):
            raise ValueError(f"ground-truth {name} must contain objects")

    def unique_ids(items: list[Any], field: str, *, name: str) -> set[str]:
        values = [item.get(field) for item in items]
        if not all(isinstance(value, str) and value for value in values):
            raise ValueError(f"ground-truth {name} ids must be non-empty strings")
        if len(values) != len(set(values)):
            raise ValueError(f"ground-truth {name} ids must be unique")
        return set(values)

    known_parts = unique_ids(payload["parts"], "part_id", name="part")
    known_occurrences = unique_ids(payload["occurrences"], "occurrence_id", name="occurrence")
    known_instances = unique_ids(payload["instances"], "instance_id", name="instance")
    if not known_parts or len(known_instances) < 2:
        raise ValueError("ground truth must contain at least one part and two instances")

    source_body_ids: set[str] = set()
    for part in payload["parts"]:
        source_body_id = part.get("source_body_id")
        if not isinstance(source_body_id, str) or not source_body_id:
            raise ValueError("ground-truth part has no source_body_id")
        if source_body_id in source_body_ids:
            raise ValueError("ground-truth source body ids must be unique")
        source_body_ids.add(source_body_id)
        if part.get("source_type") is not None and not isinstance(part["source_type"], str):
            raise ValueError("ground-truth part has an invalid source_type")
        if part.get("physical_properties") is not None and not isinstance(
            part["physical_properties"], Mapping
        ):
            raise ValueError("ground-truth part physical_properties must be an object or null")
        geometry = part.get("geometry")
        if not isinstance(geometry, Mapping) or not geometry:
            raise ValueError("ground-truth part has no geometry binding")
        if not set(geometry) <= {"step", "smt", "obj"}:
            raise ValueError("ground-truth part has an unsupported geometry format")
        for geometry_record in geometry.values():
            if not isinstance(geometry_record, Mapping):
                raise ValueError("ground-truth geometry binding must be an object")
            filename = geometry_record.get("filename")
            if not isinstance(filename, str) or not filename:
                raise ValueError("ground-truth geometry binding has no filename")
            parsed_filename = PurePosixPath(filename)
            if (
                parsed_filename.is_absolute()
                or ".." in parsed_filename.parts
                or (parsed_filename.parts and ":" in parsed_filename.parts[0])
            ):
                raise ValueError("ground-truth geometry binding has an unsafe filename")
            if not isinstance(geometry_record.get("bytes"), int) or geometry_record["bytes"] < 0:
                raise ValueError("ground-truth geometry binding has invalid byte count")
            if not _valid_sha256(geometry_record.get("sha256")):
                raise ValueError("ground-truth geometry binding has no valid sha256")

    occurrence_payloads = {str(item["occurrence_id"]): item for item in payload["occurrences"]}
    occurrence_local: dict[str, np.ndarray] = {}
    occurrence_world: dict[str, np.ndarray] = {}
    source_occurrence_ids: set[str] = set()
    for occurrence_id, occurrence in occurrence_payloads.items():
        source_id = occurrence.get("source_occurrence_id")
        if not isinstance(source_id, str) or not source_id or source_id in source_occurrence_ids:
            raise ValueError("ground-truth source occurrence ids must be unique and non-empty")
        source_occurrence_ids.add(source_id)
        if not isinstance(occurrence.get("component_id"), str) or not occurrence["component_id"]:
            raise ValueError("ground-truth occurrence has no component_id")
        if occurrence.get("source_type") is not None and not isinstance(
            occurrence["source_type"], str
        ):
            raise ValueError("ground-truth occurrence has an invalid source_type")
        if occurrence.get("timeline_index") is not None and not isinstance(
            occurrence["timeline_index"], int
        ):
            raise ValueError("ground-truth occurrence has an invalid timeline_index")
        if occurrence.get("physical_properties") is not None and not isinstance(
            occurrence["physical_properties"], Mapping
        ):
            raise ValueError(
                "ground-truth occurrence physical_properties must be an object or null"
            )
        occurrence_local[occurrence_id] = _serialized_transform(
            occurrence.get("local_transform"),
            name=f"occurrences.{occurrence_id}.local_transform",
        )
        occurrence_world[occurrence_id] = _serialized_transform(
            occurrence.get("world_transform"),
            name=f"occurrences.{occurrence_id}.world_transform",
        )

    children_by_parent: dict[str, list[str]] = defaultdict(list)
    hierarchy_children: list[str] = []
    for edge in payload["hierarchy_edges"]:
        parent = edge.get("parent")
        child = edge.get("child")
        if parent != "root" and parent not in known_occurrences:
            raise ValueError("ground-truth hierarchy edge has an unknown parent")
        if child not in known_occurrences:
            raise ValueError("ground-truth hierarchy edge has an unknown child")
        if parent == child:
            raise ValueError("ground-truth hierarchy contains a self edge")
        children_by_parent[str(parent)].append(str(child))
        hierarchy_children.append(str(child))
    if sorted(hierarchy_children) != sorted(known_occurrences):
        raise ValueError("ground-truth hierarchy must contain every occurrence exactly once")
    visited: set[str] = set()

    def visit(parent: str, parent_world: np.ndarray) -> None:
        for child in children_by_parent[parent]:
            if child in visited:
                raise ValueError("ground-truth hierarchy contains a cycle")
            visited.add(child)
            expected_world = parent_world @ occurrence_local[child]
            if not np.allclose(expected_world, occurrence_world[child], atol=1e-8, rtol=1e-8):
                raise ValueError("ground-truth occurrence world transform is inconsistent")
            visit(child, expected_world)

    visit("root", np.eye(4, dtype=float))
    if visited != known_occurrences:
        raise ValueError("ground-truth hierarchy is not rooted or is cyclic")

    instance_payloads = {str(item["instance_id"]): item for item in payload["instances"]}
    referenced_parts: set[str] = set()
    component_instances: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for instance_id, instance in instance_payloads.items():
        part_id = instance.get("part_id")
        if part_id not in known_parts:
            raise ValueError("ground-truth instance references an unknown part")
        referenced_parts.add(str(part_id))
        component_id = instance.get("component_id")
        if not isinstance(component_id, str) or not component_id:
            raise ValueError("ground-truth instance has no component_id")
        component_instances[component_id].append(instance)
        occurrence_id = instance.get("occurrence_id")
        world = _serialized_transform(
            instance.get("world_transform"),
            name=f"instances.{instance_id}.world_transform",
        )
        if occurrence_id == "root":
            if instance.get("local_transform") is not None or not np.allclose(
                world, np.eye(4), atol=1e-8, rtol=1e-8
            ):
                raise ValueError("ground-truth root instance transform is inconsistent")
        elif occurrence_id in known_occurrences:
            local = _serialized_transform(
                instance.get("local_transform"),
                name=f"instances.{instance_id}.local_transform",
            )
            if not np.allclose(local, occurrence_local[str(occurrence_id)], atol=1e-8, rtol=1e-8):
                raise ValueError("ground-truth instance local transform is inconsistent")
            if not np.allclose(world, occurrence_world[str(occurrence_id)], atol=1e-8, rtol=1e-8):
                raise ValueError("ground-truth instance world transform is inconsistent")
        else:
            raise ValueError("ground-truth instance references an unknown occurrence")
    if referenced_parts != known_parts:
        raise ValueError("ground-truth contains an uninstantiated part")

    def validate_entity(entity: Any, *, name: str) -> None:
        if not isinstance(entity, Mapping):
            raise ValueError(f"{name} must be an object")
        instance_id = entity.get("instance_id")
        if instance_id not in known_instances:
            raise ValueError(f"{name} references an unknown instance")
        if entity.get("part_id") != instance_payloads[str(instance_id)].get("part_id"):
            raise ValueError(f"{name} part does not match its instance")
        index = entity.get("index")
        if index is not None and (not isinstance(index, int) or index < 0):
            raise ValueError(f"{name} has an invalid entity index")
        for field in ("entity_type", "surface_type", "curve_type"):
            if field in entity and not isinstance(entity[field], str):
                raise ValueError(f"{name} has an invalid {field}")
        if entity.get("point_on_entity") is not None:
            _serialized_vector(entity["point_on_entity"], name=f"{name}.point_on_entity")
        if entity.get("bounding_box") is not None:
            bounds = entity["bounding_box"]
            if not isinstance(bounds, Mapping):
                raise ValueError(f"{name}.bounding_box must be an object")
            minimum = _serialized_vector(bounds.get("minimum"), name=f"{name}.minimum")
            maximum = _serialized_vector(bounds.get("maximum"), name=f"{name}.maximum")
            if np.any(minimum > maximum):
                raise ValueError(f"{name} has reversed bounding-box bounds")

    def validate_motion(motion: Any) -> None:
        if not isinstance(motion, Mapping):
            raise ValueError("ground-truth joint motion must be an object")
        source_type = motion.get("source_joint_type")
        normalized_type = motion.get("joint_type")
        if source_type not in _JOINT_TYPE_MAP or _JOINT_TYPE_MAP[source_type] != normalized_type:
            raise ValueError("ground-truth joint has an unsupported motion")
        allowed = {"joint_type", "source_joint_type"}
        allowed.update(_MOTION_DIRECTION_FIELDS)
        allowed.update(_MOTION_VECTOR_FIELDS)
        allowed.update(_MOTION_SCALAR_FIELDS)
        allowed.update(f"{prefix}_limits" for prefix in _MOTION_LIMIT_PREFIXES)
        unknown = set(motion) - allowed
        if unknown:
            raise ValueError(f"ground-truth joint motion has unsupported fields: {sorted(unknown)}")
        for field in _MOTION_DIRECTION_FIELDS:
            if field in motion and motion[field] not in _JOINT_DIRECTIONS:
                raise ValueError(f"ground-truth joint motion has invalid {field}")
        for field in _MOTION_VECTOR_FIELDS:
            if field in motion:
                _serialized_vector(motion[field], name=f"joint.motion.{field}", unit=True)
        for field in _MOTION_SCALAR_FIELDS:
            if field in motion and motion[field] is not None:
                _finite(motion[field], name=f"joint.motion.{field}")
        for prefix in _MOTION_LIMIT_PREFIXES:
            field = f"{prefix}_limits"
            if field not in motion:
                continue
            limits = motion[field]
            if not isinstance(limits, Mapping):
                raise ValueError(f"ground-truth joint motion {field} must be an object")
            allowed_limit_fields = {
                "minimum_value",
                "maximum_value",
                "rest_value",
                "is_minimum_value_enabled",
                "is_maximum_value_enabled",
                "is_rest_value_enabled",
            }
            if set(limits) - allowed_limit_fields:
                raise ValueError(f"ground-truth joint motion {field} has unsupported fields")
            for value_field in ("minimum_value", "maximum_value", "rest_value"):
                if value_field in limits:
                    _finite(limits[value_field], name=f"joint.motion.{field}.{value_field}")
            for enabled_field in (
                "is_minimum_value_enabled",
                "is_maximum_value_enabled",
                "is_rest_value_enabled",
            ):
                if enabled_field in limits and not isinstance(limits[enabled_field], bool):
                    raise ValueError(
                        f"ground-truth joint motion {field}.{enabled_field} must be boolean"
                    )
            for enabled_field, value_field in (
                ("is_minimum_value_enabled", "minimum_value"),
                ("is_maximum_value_enabled", "maximum_value"),
                ("is_rest_value_enabled", "rest_value"),
            ):
                if limits.get(enabled_field) is True and value_field not in limits:
                    raise ValueError(
                        f"ground-truth joint motion {field} enables missing {value_field}"
                    )
            minimum = limits.get("minimum_value")
            maximum = limits.get("maximum_value")
            if minimum is not None and maximum is not None and float(minimum) > float(maximum):
                raise ValueError(f"ground-truth joint motion {field} has reversed limits")
            rest = limits.get("rest_value")
            if (
                rest is not None
                and limits.get("is_rest_value_enabled") is True
                and (
                    (
                        limits.get("is_minimum_value_enabled") is True
                        and float(rest) < float(minimum)
                    )
                    or (
                        limits.get("is_maximum_value_enabled") is True
                        and float(rest) > float(maximum)
                    )
                )
            ):
                raise ValueError(f"ground-truth joint motion {field} rest is outside limits")
        required_directions = {
            "revolute": {"rotation_axis"},
            "prismatic": {"slide_direction"},
            "cylindrical": {"rotation_axis"},
            "pin_slot": {"rotation_axis", "slide_direction"},
            "planar": {"normal_direction", "primary_slide_direction"},
            "ball": {"pitch_direction", "yaw_direction"},
        }
        if not required_directions.get(str(normalized_type), set()) <= set(motion):
            raise ValueError("ground-truth joint motion is missing its direction fields")

    joint_ids = unique_ids(payload["joints"], "joint_id", name="joint")
    del joint_ids
    for joint in payload["joints"]:
        one = joint.get("instance_one")
        two = joint.get("instance_two")
        if one not in known_instances or two not in known_instances or one == two:
            raise ValueError("ground-truth joint references invalid endpoints")
        source_metadata = joint.get("source_metadata")
        if not isinstance(source_metadata, Mapping):
            raise ValueError("ground-truth joint has no source_metadata")
        if source_metadata.get("timeline_index") is not None and not isinstance(
            source_metadata["timeline_index"], int
        ):
            raise ValueError("ground-truth joint has an invalid timeline_index")
        validate_motion(joint.get("motion"))
        for field in ("offset", "angle"):
            if joint.get(field) is not None:
                _finite(joint[field], name=f"joint.{field}")
        for side_name in ("side_one", "side_two", "joint_geometry"):
            side = joint.get(side_name)
            if side is not None:
                if not isinstance(side, Mapping):
                    raise ValueError("ground-truth joint geometry must be an object")
                for entity_field in ("entity_one", "entity_two"):
                    side_entity = side.get(entity_field)
                    if side_entity is not None:
                        validate_entity(
                            side_entity,
                            name=f"joint.{side_name}.{entity_field}",
                        )
                if side.get("source_joint_origin_id") is not None and not isinstance(
                    side["source_joint_origin_id"], str
                ):
                    raise ValueError("ground-truth joint origin id must be a string")
                if side.get("origin") is not None:
                    _serialized_vector(side["origin"], name=f"joint.{side_name}.origin")
                for axis_field in (
                    "primary_axis_vector",
                    "secondary_axis_vector",
                    "tertiary_axis_vector",
                ):
                    if side.get(axis_field) is not None:
                        _serialized_vector(
                            side[axis_field],
                            name=f"joint.{side_name}.{axis_field}",
                            unit=True,
                        )

    unique_ids(payload["contacts"], "contact_id", name="contact")
    for contact in payload["contacts"]:
        validate_entity(contact.get("entity_one"), name="contact.entity_one")
        validate_entity(contact.get("entity_two"), name="contact.entity_two")
        if contact["entity_one"]["instance_id"] == contact["entity_two"]["instance_id"]:
            raise ValueError("ground-truth contact has identical endpoints")

    bom_components: set[str] = set()
    for item in payload["bom"]:
        component_id = item.get("component_id")
        if (
            not isinstance(component_id, str)
            or not component_id
            or component_id in bom_components
            or component_id not in component_instances
        ):
            raise ValueError("ground-truth BOM component ids are invalid")
        bom_components.add(component_id)
        instances = component_instances[component_id]
        expected_quantity = len({str(instance["occurrence_id"]) for instance in instances})
        if item.get("quantity") != expected_quantity:
            raise ValueError("ground-truth BOM quantity does not match instances")
        part_ids = item.get("part_ids")
        expected_part_ids = sorted({str(instance["part_id"]) for instance in instances})
        if not isinstance(part_ids, list) or sorted(part_ids) != expected_part_ids:
            raise ValueError("ground-truth BOM parts do not match instances")
    if bom_components != set(component_instances):
        raise ValueError("ground-truth BOM does not cover every component")
    return dict(payload)


def load_full_assembly_ground_truth(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve(strict=True)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read full assembly ground truth {source}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("full assembly ground truth must contain an object")
    return validate_full_assembly_ground_truth(payload)


__all__ = [
    "FULL_ASSEMBLY_GT_SCHEMA",
    "load_full_assembly_ground_truth",
    "validate_full_assembly_ground_truth",
]
