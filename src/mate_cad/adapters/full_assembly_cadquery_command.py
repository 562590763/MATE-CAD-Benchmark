"""Official CadQuery native assembly command adapter.

The participant returns a native :class:`cadquery.Assembly`. Geometry and
hierarchy are read directly. Structured evaluation uses a deliberately small,
explicit root-metadata convention instead of guessing mechanical joints from
CadQuery solver constraints.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..full_assembly_adapter import (
    FULL_ASSEMBLY_ADAPTER_REQUEST_SCHEMA,
    FULL_ASSEMBLY_ADAPTER_RESPONSE_SCHEMA,
)
from ..full_assembly_evaluation import FULL_ASSEMBLY_GEOMETRY_PROFILE
from .full_assembly_native_common import (
    asset_table,
    file_sha,
    matmul,
    portable_id,
    serialize_transform,
    write_bundle,
)

# The official runner deliberately removes HOME/USERPROFILE.  ezdxf, imported
# transitively by CadQuery, otherwise fails before candidate code starts.
_ISOLATED_CADQUERY_HOME = Path(tempfile.gettempdir()) / "mate-cad-cadquery-home"
os.environ.setdefault("HOME", str(_ISOLATED_CADQUERY_HOME))
os.environ.setdefault("USERPROFILE", str(_ISOLATED_CADQUERY_HOME))
for _xdg_name, _xdg_child in (
    ("XDG_CACHE_HOME", "cache"),
    ("XDG_CONFIG_HOME", "config"),
    ("XDG_DATA_HOME", "data"),
):
    os.environ.setdefault(_xdg_name, str(_ISOLATED_CADQUERY_HOME / _xdg_child))

import cadquery as cq  # noqa: E402

_MM_TO_CM = 0.1
CADQUERY_SEMANTICS_SCHEMA = "mate-cad-cadquery-semantics-1.0"
_CADQUERY_STRUCTURED_JOINT_TYPES = frozenset({"fixed", "prismatic", "revolute"})


def _load(path: Path) -> Any:
    module_name = (
        "mate_cad_cadquery_candidate_"
        + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
    )
    specification = importlib.util.spec_from_file_location(module_name, path)
    if specification is None or specification.loader is None:
        raise ValueError("cannot load CadQuery candidate module")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _location_matrix(location: cq.Location) -> tuple[tuple[float, ...], ...]:
    transform = location.wrapped.Transformation()
    return tuple(
        tuple(float(transform.Value(row, column)) for column in range(1, 5)) for row in range(1, 4)
    ) + ((0.0, 0.0, 0.0, 1.0),)


def _shape(value: Any) -> cq.Shape:
    if isinstance(value, cq.Shape):
        return value
    if isinstance(value, cq.Workplane):
        shapes = [item for item in value.vals() if isinstance(item, cq.Shape)]
        if not shapes:
            raise ValueError("CadQuery occurrence Workplane contains no B-Rep shape")
        return shapes[0] if len(shapes) == 1 else cq.Compound.makeCompound(shapes)
    raise TypeError("CadQuery assembly leaves must contain a Shape or Workplane")


def _brep_sha(shape: cq.Shape) -> str:
    stream = io.BytesIO()
    if shape.exportBrep(stream) is not True:
        raise RuntimeError("CadQuery failed to serialize a B-Rep fingerprint")
    return hashlib.sha256(stream.getvalue()).hexdigest()


def _metadata(node: cq.Assembly) -> dict[str, Any]:
    if node.metadata is None:
        return {}
    if not isinstance(node.metadata, dict):
        raise TypeError("CadQuery assembly metadata must be a dictionary")
    return dict(node.metadata)


def _rigid_inverse(
    matrix: tuple[tuple[float, ...], ...],
) -> tuple[tuple[float, ...], ...]:
    rotation = tuple(tuple(matrix[column][row] for column in range(3)) for row in range(3))
    translation = tuple(float(matrix[row][3]) for row in range(3))
    inverse_translation = tuple(
        -sum(rotation[row][column] * translation[column] for column in range(3)) for row in range(3)
    )
    return tuple(
        tuple(rotation[row][column] for column in range(3)) + (inverse_translation[row],)
        for row in range(3)
    ) + ((0.0, 0.0, 0.0, 1.0),)


def _vector(value: Any, *, name: str) -> tuple[float, float, float]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value)
    ):
        raise ValueError(f"CadQuery semantics {name} must contain three numbers")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"CadQuery semantics {name} must be finite")
    return result


def _unit(value: Any, *, name: str) -> tuple[float, float, float]:
    vector = _vector(value, name=name)
    length = math.sqrt(sum(item * item for item in vector))
    if length <= 1e-12:
        raise ValueError(f"CadQuery semantics {name} must be non-zero")
    return tuple(item / length for item in vector)


def _local_connector(
    occurrence_world: tuple[tuple[float, ...], ...],
    *,
    world_origin_mm: tuple[float, float, float],
    world_axis: tuple[float, float, float],
    world_reference_axis: tuple[float, float, float],
) -> dict[str, Any]:
    inverse = _rigid_inverse(occurrence_world)
    local_origin = tuple(
        sum(inverse[row][column] * world_origin_mm[column] for column in range(3)) + inverse[row][3]
        for row in range(3)
    )
    local_axis = _unit(
        [sum(inverse[row][column] * world_axis[column] for column in range(3)) for row in range(3)],
        name="local joint axis",
    )
    local_reference = _unit(
        [
            sum(inverse[row][column] * world_reference_axis[column] for column in range(3))
            for row in range(3)
        ],
        name="local joint reference axis",
    )
    return {
        "entity_type": "axis",
        "entity_index": None,
        "origin": [item * _MM_TO_CM for item in local_origin],
        "axis": list(local_axis),
        "reference_axis": list(local_reference),
    }


def _motion(joint: Mapping[str, Any], kind: str) -> dict[str, Any]:
    raw_limits = joint.get("coordinate_limits")
    if not isinstance(raw_limits, list) or len(raw_limits) > 1:
        raise ValueError("CadQuery semantics coordinate_limits must be an empty or one-item array")
    if kind == "fixed" and raw_limits:
        raise ValueError("CadQuery fixed semantics cannot declare coordinate limits")
    if not raw_limits:
        return {"coordinate_limits": []}
    limit = raw_limits[0]
    if not isinstance(limit, Mapping) or set(limit) != {"lower", "upper"}:
        raise ValueError("CadQuery semantics coordinate limit must contain lower and upper")
    lower = limit["lower"]
    upper = limit["upper"]
    if (
        isinstance(lower, bool)
        or isinstance(upper, bool)
        or not isinstance(lower, (int, float))
        or not isinstance(upper, (int, float))
        or not math.isfinite(float(lower))
        or not math.isfinite(float(upper))
        or float(lower) > float(upper)
    ):
        raise ValueError("CadQuery semantics coordinate limit is invalid")
    scale = _MM_TO_CM if kind == "prismatic" else 1.0
    return {"coordinate_limits": [{"lower": float(lower) * scale, "upper": float(upper) * scale}]}


def _structured_semantics(
    assembly: cq.Assembly,
    occurrence_world: Mapping[str, tuple[tuple[float, ...], ...]],
) -> tuple[list[dict[str, Any]], list[str]]:
    semantics = _metadata(assembly).get("mate_cad")
    if not isinstance(semantics, Mapping) or set(semantics) != {
        "schema",
        "grounded_occurrence_ids",
        "joints",
    }:
        raise ValueError("structured CadQuery evaluation requires root metadata['mate_cad']")
    if semantics.get("schema") != CADQUERY_SEMANTICS_SCHEMA:
        raise ValueError("unsupported CadQuery structured semantics schema")
    grounded = semantics.get("grounded_occurrence_ids")
    raw_joints = semantics.get("joints")
    if (
        not isinstance(grounded, list)
        or len(grounded) != len(set(grounded))
        or any(item not in occurrence_world for item in grounded)
    ):
        raise ValueError("CadQuery semantics grounded occurrences are invalid")
    if not isinstance(raw_joints, list) or not raw_joints:
        raise ValueError("CadQuery structured semantics must declare at least one joint")
    joints: list[dict[str, Any]] = []
    joint_ids: set[str] = set()
    expected_fields = {
        "joint_id",
        "joint_type",
        "occurrence_one",
        "occurrence_two",
        "world_origin_mm",
        "world_axis",
        "world_reference_axis",
        "coordinate_limits",
    }
    for raw in raw_joints:
        if not isinstance(raw, Mapping) or set(raw) != expected_fields:
            raise ValueError("CadQuery structured joint has missing or unknown fields")
        joint_id = portable_id(raw["joint_id"], fallback="joint")
        kind = str(raw["joint_type"])
        one = str(raw["occurrence_one"])
        two = str(raw["occurrence_two"])
        if joint_id in joint_ids:
            raise ValueError("CadQuery semantics contains duplicate joint ids")
        if kind not in _CADQUERY_STRUCTURED_JOINT_TYPES:
            raise ValueError("CadQuery semantics supports fixed, prismatic, or revolute joints")
        if one not in occurrence_world or two not in occurrence_world or one == two:
            raise ValueError("CadQuery semantics joint endpoints do not resolve")
        origin = _vector(raw["world_origin_mm"], name="world_origin_mm")
        axis = _unit(raw["world_axis"], name="world_axis")
        reference = _unit(raw["world_reference_axis"], name="world_reference_axis")
        if abs(sum(axis[index] * reference[index] for index in range(3))) > 1e-6:
            raise ValueError("CadQuery semantics reference axis must be perpendicular")
        joint_ids.add(joint_id)
        joints.append(
            {
                "joint_id": joint_id,
                "joint_type": kind,
                "occurrence_one": one,
                "occurrence_two": two,
                "connector_one": _local_connector(
                    occurrence_world[one],
                    world_origin_mm=origin,
                    world_axis=axis,
                    world_reference_axis=reference,
                ),
                "connector_two": _local_connector(
                    occurrence_world[two],
                    world_origin_mm=origin,
                    world_axis=axis,
                    world_reference_axis=reference,
                ),
                "motion": _motion(raw, kind),
            }
        )
    return joints, [str(item) for item in grounded]


def export_cadquery_full_assembly_case(
    assembly: cq.Assembly,
    output_directory: str | Path,
    *,
    case_id: str,
    track: str,
    assets: list[dict[str, Any]],
    evaluation_profile: str = FULL_ASSEMBLY_GEOMETRY_PROFILE,
) -> dict[str, Any]:
    """Export a native CadQuery assembly as a canonical geometry/structured bundle."""

    if not isinstance(assembly, cq.Assembly):
        raise TypeError("CadQuery candidate must return cadquery.Assembly")
    target = Path(output_directory).resolve(strict=True)
    if any(target.iterdir()):
        raise ValueError("CadQuery adapter output directory must be empty")
    parts_root = target / "parts"
    parts_root.mkdir()
    bound_assets = asset_table(assets)
    assemblies: list[dict[str, Any]] = []
    occurrences: list[dict[str, Any]] = []
    part_records: dict[str, dict[str, Any]] = {}
    part_fingerprints: dict[str, str] = {}
    occurrence_world: dict[str, tuple[tuple[float, ...], ...]] = {}

    def visit(
        node: cq.Assembly,
        *,
        path: tuple[str, ...],
        parent_assembly_id: str | None,
        parent_world: tuple[tuple[float, ...], ...] | None,
        root: bool,
    ) -> None:
        local = _location_matrix(node.loc)
        world = local if parent_world is None else matmul(parent_world, local)
        node_id = "root" if root else "__".join(path)
        if root or node.obj is None:
            if not root and not node.children:
                raise ValueError("CadQuery hierarchy contains an empty subassembly")
            if root and node.obj is not None:
                raise ValueError("CadQuery root must be a container, not a part occurrence")
            assemblies.append(
                {
                    "assembly_id": node_id,
                    "parent_assembly_id": parent_assembly_id,
                    "local_transform": serialize_transform(local, native_length_to_cm=_MM_TO_CM),
                    "world_transform": serialize_transform(world, native_length_to_cm=_MM_TO_CM),
                }
            )
            for index, child in enumerate(node.children):
                raw_name = child.name or f"node-{index + 1}"
                child_name = portable_id(raw_name, fallback=f"node-{index + 1}")
                visit(
                    child,
                    path=(*path, child_name),
                    parent_assembly_id=node_id,
                    parent_world=world,
                    root=False,
                )
            return
        if node.children:
            raise ValueError("CadQuery node cannot be both a part occurrence and a subassembly")
        shape = _shape(node.obj)
        if shape.isNull() or not shape.isValid():
            raise ValueError("CadQuery occurrence contains an invalid B-Rep")
        fingerprint = _brep_sha(shape)
        metadata = _metadata(node)
        requested_id = metadata.get("part_id")
        part_id = portable_id(
            requested_id,
            fallback="part-" + fingerprint[:16],
        )
        previous = part_fingerprints.get(part_id)
        if previous is not None and previous != fingerprint:
            raise ValueError("one CadQuery part_id refers to different B-Reps")
        asset_sha = metadata.get("asset_sha256")
        if asset_sha is not None:
            asset_sha = str(asset_sha)
            if asset_sha not in bound_assets:
                raise ValueError("CadQuery part metadata references an unavailable STEP asset")
        if track == "given-parts" and asset_sha is None:
            raise ValueError("Given-STEP CadQuery leaves require metadata asset_sha256 bindings")
        if part_id not in part_records:
            part_fingerprints[part_id] = fingerprint
            part_records[part_id] = {
                "shape": shape,
                "asset_sha256": asset_sha,
            }
        elif part_records[part_id]["asset_sha256"] != asset_sha:
            raise ValueError("repeated CadQuery part_id has inconsistent STEP asset metadata")
        occurrence_id = "__".join(path)
        occurrence_world[occurrence_id] = world
        occurrences.append(
            {
                "occurrence_id": occurrence_id,
                "part_id": part_id,
                "parent_assembly_id": str(parent_assembly_id),
                "local_transform": serialize_transform(local, native_length_to_cm=_MM_TO_CM),
                "world_transform": serialize_transform(world, native_length_to_cm=_MM_TO_CM),
            }
        )

    visit(
        assembly,
        path=(),
        parent_assembly_id=None,
        parent_world=None,
        root=True,
    )
    parts: list[dict[str, Any]] = []
    for part_id in sorted(part_records):
        record = part_records[part_id]
        geometry = parts_root / f"{part_id}.step"
        asset_sha = record["asset_sha256"]
        if asset_sha is None:
            cq.exporters.export(record["shape"], str(geometry), exportType="STEP")
        else:
            shutil.copyfile(bound_assets[asset_sha], geometry)
        if not geometry.is_file() or geometry.stat().st_size == 0:
            raise RuntimeError("CadQuery failed to export a STEP part definition")
        parts.append(
            {
                "part_id": part_id,
                "geometry_file": geometry.relative_to(target).as_posix(),
                "geometry_sha256": file_sha(geometry),
            }
        )
    if evaluation_profile == FULL_ASSEMBLY_GEOMETRY_PROFILE:
        joints: list[dict[str, Any]] = []
        grounded_occurrence_ids: list[str] = []
    else:
        joints, grounded_occurrence_ids = _structured_semantics(assembly, occurrence_world)
    return write_bundle(
        target,
        case_id=case_id,
        parts=parts,
        assemblies=assemblies,
        occurrences=occurrences,
        joints=joints,
        grounded_occurrence_ids=grounded_occurrence_ids,
    )


def main() -> int:
    request = json.load(sys.stdin)
    if (
        not isinstance(request, dict)
        or request.get("schema") != FULL_ASSEMBLY_ADAPTER_REQUEST_SCHEMA
    ):
        raise ValueError("unsupported Full-Assembly code-adapter request")
    if request.get("backend_id") != "cadquery":
        raise ValueError("CadQuery adapter received another backend id")
    module = _load(Path(request["candidate"]["path"]).resolve(strict=True))
    build = getattr(module, "build_assembly", None)
    if not callable(build):
        raise ValueError("CadQuery candidate must define build_assembly(task, assets)")
    assembly = build(request["task"], request["assets"])
    export_cadquery_full_assembly_case(
        assembly,
        request["output_directory"],
        case_id=str(request["case_id"]),
        track=str(request["task"]["track"]),
        assets=list(request["assets"]),
        evaluation_profile=str(request["evaluation_profile"]),
    )
    response = {
        "schema": FULL_ASSEMBLY_ADAPTER_RESPONSE_SCHEMA,
        "case_id": request["case_id"],
        "backend_id": "cadquery",
        "evaluation_profile": request["evaluation_profile"],
        "adapter_version": "1.1.0",
        "status": "ok",
        "diagnostics": [
            "CadQuery geometry/hierarchy is native; structured Joint semantics use "
            "the explicit mate-cad-cadquery-semantics-1.0 root-metadata protocol."
        ],
    }
    print("MATE_CAD_FULL_ASSEMBLY_RESPONSE=" + json.dumps(response, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CADQUERY_SEMANTICS_SCHEMA",
    "export_cadquery_full_assembly_case",
    "main",
]
