"""Export a native SimpleCADAPI assembly to the canonical Full-Assembly case bundle."""

from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
from collections import defaultdict, deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import simplecadapi as scad
from OCP.BRepTools import BRepTools
from OCP.TopoDS import TopoDS_Shape
from OCP.TopTools import TopTools_FormatVersion
from simplecadapi.inspect.brep import load_step_rshape
from simplecadapi.product import resolve_connector_placement

from ..full_assembly_evaluation import (
    FULL_ASSEMBLY_STRUCTURED_PROFILE,
    FULL_ASSEMBLY_SUBMISSION_SCHEMA,
    validate_full_assembly_case_submission,
)

_MM_TO_CM = 0.1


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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _brep_signature(shape: TopoDS_Shape) -> str:
    """Compare the native B-Rep in its local frame, ignoring cached display meshes."""
    stream = io.BytesIO()
    BRepTools.Write_s(
        shape, stream, False, False, TopTools_FormatVersion.TopTools_FormatVersion_VERSION_3
    )
    return hashlib.sha256(stream.getvalue()).hexdigest()


def _write_given_parts(
    parts_root: Path,
    occurrences: list[dict[str, Any]],
    parts_by_id: Mapping[str, scad.Part],
    assets: tuple[tuple[Path, str], ...],
) -> list[dict[str, Any]]:
    """Bind every unchanged occurrence to one input, then copy the exact STEP bytes."""
    if not assets or len(occurrences) != len(assets):
        raise ValueError("Given-STEP must use each supplied STEP occurrence exactly once")
    available: dict[str, deque[tuple[Path, str]]] = defaultdict(deque)
    source_signatures: dict[str, str] = {}
    for path, digest in assets:
        if _file_sha(path) != digest:
            raise ValueError("Given-STEP asset bytes do not match the public input digest")
        if digest not in source_signatures:
            source = scad.Solid(load_step_rshape(path))
            source_signatures[digest] = _brep_signature(source.wrapped)
        available[source_signatures[digest]].append((path, digest))

    return_signatures = {
        part_id: _brep_signature(part.body.wrapped) for part_id, part in parts_by_id.items()
    }
    canonical_ids: dict[str, str] = {}
    parts: list[dict[str, Any]] = []
    for occurrence in occurrences:
        signature = return_signatures[occurrence["part_id"]]
        if not available[signature]:
            raise ValueError("Given-STEP occurrence is not an unchanged supplied B-Rep")
        source, digest = available[signature].popleft()
        if digest not in canonical_ids:
            part_id = f"given-part-{len(parts) + 1:05d}"
            geometry = parts_root / f"{part_id}.step"
            shutil.copyfile(source, geometry)
            canonical_ids[digest] = part_id
            parts.append(
                {
                    "part_id": part_id,
                    "geometry_file": f"parts/{geometry.name}",
                    "geometry_sha256": digest,
                }
            )
        occurrence["part_id"] = canonical_ids[digest]
    return parts


def _matrix(value: scad.Placement) -> tuple[tuple[float, ...], ...]:
    return (
        (value.x_axis[0], value.y_axis[0], value.z_axis[0], value.origin[0]),
        (value.x_axis[1], value.y_axis[1], value.z_axis[1], value.origin[1]),
        (value.x_axis[2], value.y_axis[2], value.z_axis[2], value.origin[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


def _matmul(
    left: tuple[tuple[float, ...], ...], right: tuple[tuple[float, ...], ...]
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(sum(left[row][k] * right[k][column] for k in range(4)) for column in range(4))
        for row in range(4)
    )


def _inverse(value: tuple[tuple[float, ...], ...]) -> tuple[tuple[float, ...], ...]:
    rotation = tuple(tuple(value[column][row] for column in range(3)) for row in range(3))
    origin = tuple(value[row][3] for row in range(3))
    translated = tuple(-sum(rotation[row][k] * origin[k] for k in range(3)) for row in range(3))
    return tuple(rotation[row] + (translated[row],) for row in range(3)) + ((0.0, 0.0, 0.0, 1.0),)


def _serialized(value: tuple[tuple[float, ...], ...]) -> dict[str, list[float]]:
    return {
        "origin": [float(value[index][3]) * _MM_TO_CM for index in range(3)],
        "x_axis": [float(value[index][0]) for index in range(3)],
        "y_axis": [float(value[index][1]) for index in range(3)],
        "z_axis": [float(value[index][2]) for index in range(3)],
    }


def _path_id(parts: tuple[str, ...]) -> str:
    return "root" if not parts else "__".join(parts)


def _leaf_for_connector(
    assembly: scad.Assembly,
    component_id: str,
    connector_id: str,
    path: tuple[str, ...],
    *,
    seen: frozenset[tuple[int, str]] = frozenset(),
) -> str:
    component = assembly.get_component(component_id)
    if isinstance(component.item, scad.Part):
        component.item.get_connector(connector_id)
        return _path_id((*path, component_id))
    connector = component.item.get_connector(connector_id)
    key = (id(component.item), connector.connector_id)
    if key in seen or connector.anchor.anchor_kind != "forwarded":
        raise ValueError("subassembly constraint endpoint must use an acyclic forwarded connector")
    return _leaf_for_connector(
        component.item,
        str(connector.anchor.source_component_id),
        str(connector.anchor.source_connector_id),
        (*path, component_id),
        seen=seen | {key},
    )


def _connector_payload(
    assembly: scad.Assembly,
    component_id: str,
    connector_id: str,
    assembly_world: tuple[tuple[float, ...], ...],
    leaf_world: tuple[tuple[float, ...], ...],
) -> dict[str, Any]:
    component = assembly.get_component(component_id)
    connector = component.item.get_connector(connector_id)
    owner = component.item if isinstance(component.item, scad.Assembly) else None
    connector_in_assembly = component.placement.compose(
        resolve_connector_placement(connector, owner_assembly=owner)
    )
    connector_world = _matmul(assembly_world, _matrix(connector_in_assembly))
    connector_local = _matmul(_inverse(leaf_world), connector_world)
    entity_type = "axis"
    entity_index = None
    if connector.anchor.anchor_kind == "geometry" and connector.geometry_ref is not None:
        entity_type = connector.geometry_ref.kind
    return {
        "entity_type": entity_type,
        "entity_index": entity_index,
        "origin": [float(connector_local[index][3]) * _MM_TO_CM for index in range(3)],
        "axis": [float(connector_local[index][2]) for index in range(3)],
        "reference_axis": [float(connector_local[index][0]) for index in range(3)],
    }


def _motion(constraint: scad.Constraint) -> dict[str, Any]:
    if constraint.constraint_kind == "fixed":
        return {"coordinate_limits": []}
    if constraint.constraint_kind == "revolute":
        result: dict[str, Any] = {}
        if constraint.angle_limit is not None:
            result["coordinate_limits"] = [
                {
                    "lower": math.radians(constraint.angle_limit.lower_value),
                    "upper": math.radians(constraint.angle_limit.upper_value),
                }
            ]
        if constraint.drive_angle_degrees is not None:
            result["rest"] = math.radians(constraint.drive_angle_degrees)
        return result
    if constraint.constraint_kind == "prismatic":
        result = {}
        if constraint.distance_limit is not None:
            result["coordinate_limits"] = [
                {
                    "lower": constraint.distance_limit.lower_value * _MM_TO_CM,
                    "upper": constraint.distance_limit.upper_value * _MM_TO_CM,
                }
            ]
        if constraint.drive_distance is not None:
            result["rest"] = constraint.drive_distance * _MM_TO_CM
        return result
    raise ValueError(
        "Full-Assembly SimpleCAD adapter supports fixed/revolute/prismatic native constraints; "
        "gear, belt, and rack-pinion couplings belong to Functional-Synthesis"
    )


def export_simplecad_full_assembly_case(
    assembly: scad.Assembly,
    output_directory: str | Path,
    *,
    case_id: str,
    track: str = "full-assembly",
    evaluation_profile: str = FULL_ASSEMBLY_STRUCTURED_PROFILE,
    supplied_step_assets: tuple[tuple[Path, str], ...] = (),
) -> dict[str, Any]:
    """Write STEP-per-definition, full hierarchy, joints, and replay hook."""

    if not isinstance(assembly, scad.Assembly):
        raise TypeError("SimpleCAD Full-Assembly candidate must return simplecadapi.Assembly")
    target = Path(output_directory).resolve()
    if any(target.iterdir()):
        raise ValueError("SimpleCAD Full-Assembly output directory must be empty")
    parts_root = target / "parts"
    parts_root.mkdir()
    identity = _matrix(scad.Placement((0.0, 0.0, 0.0)))
    assemblies: list[dict[str, Any]] = [
        {
            "assembly_id": "root",
            "parent_assembly_id": None,
            "local_transform": _serialized(identity),
            "world_transform": _serialized(identity),
        }
    ]
    occurrences: list[dict[str, Any]] = []
    parts_by_id: dict[str, scad.Part] = {}
    occurrence_world: dict[str, tuple[tuple[float, ...], ...]] = {}
    assembly_contexts: list[
        tuple[scad.Assembly, tuple[str, ...], tuple[tuple[float, ...], ...]]
    ] = []
    grounded: set[str] = set()

    def visit(
        current: scad.Assembly,
        path: tuple[str, ...],
        world: tuple[tuple[float, ...], ...],
    ) -> None:
        assembly_contexts.append((current, path, world))
        for component in current.components:
            child_path = (*path, component.component_id)
            local = _matrix(component.placement)
            child_world = _matmul(world, local)
            child_id = _path_id(child_path)
            if isinstance(component.item, scad.Assembly):
                assemblies.append(
                    {
                        "assembly_id": child_id,
                        "parent_assembly_id": _path_id(path),
                        "local_transform": _serialized(local),
                        "world_transform": _serialized(child_world),
                    }
                )
                visit(component.item, child_path, child_world)
                if component.component_id in current.grounded_component_ids:
                    grounded.update(
                        occurrence_id
                        for occurrence_id in occurrence_world
                        if occurrence_id.startswith(f"{child_id}__")
                    )
                continue
            part = component.item
            previous = parts_by_id.get(part.part_id)
            if previous is not None and previous is not part:
                try:
                    same_shape = previous.body.wrapped.IsSame(part.body.wrapped)
                except AttributeError:
                    same_shape = False
                if not same_shape:
                    raise ValueError("one SimpleCAD part_id refers to different B-Reps")
            parts_by_id.setdefault(part.part_id, part)
            occurrences.append(
                {
                    "occurrence_id": child_id,
                    "part_id": part.part_id,
                    "parent_assembly_id": _path_id(path),
                    "local_transform": _serialized(local),
                    "world_transform": _serialized(child_world),
                }
            )
            occurrence_world[child_id] = child_world
            if component.component_id in current.grounded_component_ids:
                grounded.add(child_id)

    visit(assembly, (), identity)
    if track == "given-parts":
        parts = _write_given_parts(parts_root, occurrences, parts_by_id, supplied_step_assets)
    else:
        parts = []
        for part_id, part in sorted(parts_by_id.items()):
            geometry = parts_root / f"{part_id}.step"
            scad.export_step(part.body, str(geometry))
            parts.append(
                {
                    "part_id": part_id,
                    "geometry_file": geometry.relative_to(target).as_posix(),
                    "geometry_sha256": _file_sha(geometry),
                }
            )
    joints: list[dict[str, Any]] = []
    for current, path, world in assembly_contexts:
        for constraint in current.constraints:
            one = _leaf_for_connector(
                current,
                constraint.connector_a.component_id,
                constraint.connector_a.connector_id,
                path,
            )
            two = _leaf_for_connector(
                current,
                constraint.connector_b.component_id,
                constraint.connector_b.connector_id,
                path,
            )
            joints.append(
                {
                    "joint_id": f"{_path_id(path)}__{constraint.constraint_id}",
                    "joint_type": constraint.constraint_kind,
                    "occurrence_one": one,
                    "occurrence_two": two,
                    "connector_one": _connector_payload(
                        current,
                        constraint.connector_a.component_id,
                        constraint.connector_a.connector_id,
                        world,
                        occurrence_world[one],
                    ),
                    "connector_two": _connector_payload(
                        current,
                        constraint.connector_b.component_id,
                        constraint.connector_b.connector_id,
                        world,
                        occurrence_world[two],
                    ),
                    "motion": _motion(constraint),
                }
            )
    replay_path = target / "replay.py"
    body: dict[str, Any] = {
        "schema": FULL_ASSEMBLY_SUBMISSION_SCHEMA,
        "case_id": case_id,
        "units": {"angle": "radian", "length": "centimeter"},
        "parts": parts,
        "assemblies": assemblies,
        "occurrences": occurrences,
        "joints": joints,
        "grounded_occurrence_ids": sorted(grounded),
        "replay_file": "replay.py",
    }
    payload = {**body, "sha256": _sha(body)}
    (target / "assembly.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    replay_path.write_text(
        "def mate_cad_replay():\n"
        f"    return {{'schema': 'mate-cad-full-assembly-replay-hook-1.0', "
        f"'assembly_json_sha256': '{payload['sha256']}'}}\n",
        encoding="utf-8",
    )
    return validate_full_assembly_case_submission(
        target,
        expected_case_id=case_id,
        track=track,
        evaluation_profile=evaluation_profile,
        supplied_geometry_hashes=tuple(digest for _, digest in supplied_step_assets),
    )


__all__ = ["export_simplecad_full_assembly_case"]
