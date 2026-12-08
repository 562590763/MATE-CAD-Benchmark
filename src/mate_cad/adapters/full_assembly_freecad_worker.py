"""Standalone FreeCAD 1.0 reverse exporter for Full-Assembly candidate code.

This file runs inside FreeCAD's bundled Python and deliberately avoids imports
from the installed :mod:`mate_cad` package.  Only the adjacent pure-Python
``full_assembly_native_common`` module is imported.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import shutil
import sys
import traceback
from pathlib import Path

import FreeCAD as App

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_assembly_native_common as common  # noqa: E402

RESULT_SCHEMA = "mate-cad-full-assembly-freecad-adapter-result-1.0"
REQUEST_SCHEMA = "mate-cad-full-assembly-code-adapter-request-1.2"
MM_TO_CM = 0.1
JOINT_TYPES = {
    "Fixed": "fixed",
    "Revolute": "revolute",
    "Cylindrical": "cylindrical",
    "Slider": "prismatic",
    "Ball": "ball",
}


def _load(path):
    module_name = "mate_cad_freecad_candidate_" + hashlib.sha256(
        str(path).encode("utf-8")
    ).hexdigest()[:16]
    specification = importlib.util.spec_from_file_location(module_name, path)
    if specification is None or specification.loader is None:
        raise ValueError("cannot load FreeCAD candidate module")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _property(obj, name, default=None):
    return getattr(obj, name) if name in obj.PropertiesList else default


def _placement_matrix(placement):
    rotation = placement.Rotation
    axes = (
        rotation.multVec(App.Vector(1.0, 0.0, 0.0)),
        rotation.multVec(App.Vector(0.0, 1.0, 0.0)),
        rotation.multVec(App.Vector(0.0, 0.0, 1.0)),
    )
    base = placement.Base
    return (
        (float(axes[0].x), float(axes[1].x), float(axes[2].x), float(base.x)),
        (float(axes[0].y), float(axes[1].y), float(axes[2].y), float(base.y)),
        (float(axes[0].z), float(axes[1].z), float(axes[2].z), float(base.z)),
        (0.0, 0.0, 0.0, 1.0),
    )


def _children(container):
    values = (
        list(container.Group)
        if "Group" in container.PropertiesList
        else list(container.OutList)
    )
    unique = {obj.Name: obj for obj in values}
    return [unique[name] for name in sorted(unique)]


def _has_shape(obj):
    if "Shape" not in obj.PropertiesList:
        return False
    try:
        return not obj.Shape.isNull() and obj.Shape.isValid()
    except Exception:
        return False


def _is_assembly(obj):
    return obj.TypeId in {"Assembly::AssemblyObject", "App::Part"} and not _has_shape(obj)


def _is_helper(obj):
    if obj.TypeId in {"Assembly::JointGroup", "App::Origin", "App::DocumentObjectGroup"}:
        return True
    if "ObjectToGround" in obj.PropertiesList:
        return True
    if "JointType" in obj.PropertiesList and "Reference1" in obj.PropertiesList:
        return True
    return obj.Name.startswith(("Origin", "XY_Plane", "XZ_Plane", "YZ_Plane"))


def _root_from_result(result):
    if hasattr(result, "Document") and hasattr(result, "TypeId"):
        if not _is_assembly(result):
            raise TypeError(
                "FreeCAD build_assembly() root must be Assembly::AssemblyObject or App::Part"
            )
        return result
    if hasattr(result, "Objects"):
        candidates = [
            obj
            for obj in result.Objects
            if obj.TypeId in {"Assembly::AssemblyObject", "App::Part"}
            and not any(
                parent.TypeId in {"Assembly::AssemblyObject", "App::Part"}
                for parent, _subname in obj.Parents
            )
        ]
        if len(candidates) != 1:
            raise ValueError("FreeCAD document must contain exactly one top-level assembly root")
        return candidates[0]
    raise TypeError("FreeCAD build_assembly() must return an assembly root or App.Document")


def _linked_definition(obj):
    if obj.TypeId == "App::Link":
        linked = obj.LinkedObject
        if linked is None:
            raise ValueError("FreeCAD occurrence link has no LinkedObject")
        if linked.TypeId in {"Assembly::AssemblyObject", "App::Part"}:
            raise ValueError("linked subassembly instances are not supported by adapter 1.0")
        if not _has_shape(linked):
            if not _has_shape(obj):
                raise ValueError("FreeCAD occurrence link has no valid B-Rep")
            return obj, obj.Shape.copy()
        return linked, linked.Shape.copy()
    if not _has_shape(obj):
        raise ValueError("FreeCAD occurrence has no valid B-Rep")
    shape = obj.Shape.copy()
    shape.Placement = App.Placement()
    return obj, shape


def _reference_occurrence(reference, occurrence_by_name):
    if not reference or len(reference) != 2 or not reference[1]:
        raise ValueError("FreeCAD native joint has an empty reference")
    subpath = str(reference[1][0])
    names = [segment for segment in subpath.split(".") if segment]
    matches = [occurrence_by_name[name] for name in names if name in occurrence_by_name]
    if not matches:
        target = reference[0]
        if target is not None and target.Name in occurrence_by_name:
            matches.append(occurrence_by_name[target.Name])
    if not matches:
        raise ValueError("FreeCAD native joint reference does not resolve to an occurrence")
    return matches[-1], subpath


def _connector(placement, subpath):
    matrix = _placement_matrix(placement)
    match = re.search(r"(?:^|\.)(Face|Edge|Vertex)(\d+)(?:\.|$)", subpath)
    entity_type = "axis"
    entity_index = None
    if match:
        entity_type = match.group(1).lower()
        entity_index = int(match.group(2)) - 1
    return {
        "entity_type": entity_type,
        "entity_index": entity_index,
        "origin": [float(matrix[index][3]) * MM_TO_CM for index in range(3)],
        "axis": [float(matrix[index][2]) for index in range(3)],
        "reference_axis": [float(matrix[index][0]) for index in range(3)],
    }


def _quantity_value(value):
    return float(value.Value if hasattr(value, "Value") else value)


def _motion(joint, kind):
    limits = []
    if kind in {"prismatic", "cylindrical"} and bool(
        _property(joint, "EnableLengthMin", False)
    ) and bool(_property(joint, "EnableLengthMax", False)):
        limits.append(
            {
                "lower": _quantity_value(joint.LengthMin) * MM_TO_CM,
                "upper": _quantity_value(joint.LengthMax) * MM_TO_CM,
            }
        )
    if kind in {"revolute", "cylindrical"} and bool(
        _property(joint, "EnableAngleMin", False)
    ) and bool(_property(joint, "EnableAngleMax", False)):
        limits.append(
            {
                "lower": math.radians(_quantity_value(joint.AngleMin)),
                "upper": math.radians(_quantity_value(joint.AngleMax)),
            }
        )
    return {"coordinate_limits": limits}


def _write_parts(target, part_definitions, assets, track):
    parts_root = target / "parts"
    parts_root.mkdir()
    result = []
    for part_id in sorted(part_definitions):
        record = part_definitions[part_id]
        geometry = parts_root / (part_id + ".step")
        asset_sha = record["asset_sha256"]
        if asset_sha is not None:
            shutil.copyfile(assets[asset_sha], geometry)
        else:
            if track == "given-parts":
                raise ValueError(
                    "Given-STEP FreeCAD definitions require MateCADAssetSha256"
                )
            record["shape"].exportStep(str(geometry))
        if not geometry.is_file() or geometry.stat().st_size == 0:
            raise RuntimeError("FreeCAD failed to export a STEP part definition")
        result.append(
            {
                "part_id": part_id,
                "geometry_file": geometry.relative_to(target).as_posix(),
                "geometry_sha256": common.file_sha(geometry),
            }
        )
    return result


def _extract(root, request):
    target = Path(request["output_directory"]).resolve(strict=True)
    if any(target.iterdir()):
        raise ValueError("FreeCAD adapter output directory must be empty")
    assets = common.asset_table(request["assets"])
    track = str(request["task"]["track"])
    assemblies = []
    occurrences = []
    occurrence_objects = {}
    occurrence_by_name = {}
    part_definitions = {}
    definition_objects = {}

    def visit(container, path, parent_id, parent_world, is_root):
        local = _placement_matrix(container.Placement)
        world = local if parent_world is None else common.matmul(parent_world, local)
        assembly_id = "root" if is_root else "__".join(path)
        assemblies.append(
            {
                "assembly_id": assembly_id,
                "parent_assembly_id": parent_id,
                "local_transform": common.serialize_transform(
                    local, native_length_to_cm=MM_TO_CM
                ),
                "world_transform": common.serialize_transform(
                    world, native_length_to_cm=MM_TO_CM
                ),
            }
        )
        for index, child in enumerate(_children(container)):
            if _is_helper(child):
                continue
            raw_id = _property(child, "MateCADId", child.Label or child.Name)
            child_id = common.portable_id(raw_id, fallback="node-" + str(index + 1))
            child_path = (*path, child_id)
            if _is_assembly(child):
                visit(child, child_path, assembly_id, world, False)
                continue
            definition, shape = _linked_definition(child)
            requested_part_id = _property(
                child,
                "MateCADPartId",
                _property(definition, "MateCADPartId", None),
            )
            if requested_part_id is None:
                requested_part_id = _property(definition, "MateCADId", definition.Label)
            part_id = common.portable_id(
                requested_part_id,
                fallback="part-" + definition.Name,
            )
            asset_sha = _property(
                child,
                "MateCADAssetSha256",
                _property(definition, "MateCADAssetSha256", None),
            )
            if asset_sha is not None:
                asset_sha = str(asset_sha)
                if asset_sha not in assets:
                    raise ValueError(
                        "FreeCAD part metadata references an unavailable STEP asset"
                    )
            previous = definition_objects.get(part_id)
            if previous is not None and previous is not definition:
                try:
                    same = bool(part_definitions[part_id]["shape"].isSame(shape))
                except Exception:
                    same = False
                if not same:
                    raise ValueError("one FreeCAD part id refers to different B-Reps")
            if part_id not in part_definitions:
                definition_objects[part_id] = definition
                part_definitions[part_id] = {"shape": shape, "asset_sha256": asset_sha}
            elif part_definitions[part_id]["asset_sha256"] != asset_sha:
                raise ValueError("repeated FreeCAD part id has inconsistent STEP asset metadata")
            occurrence_id = "__".join(child_path)
            if occurrence_id in occurrence_objects:
                raise ValueError("FreeCAD assembly produces duplicate occurrence ids")
            child_local = _placement_matrix(child.Placement)
            child_world = common.matmul(world, child_local)
            occurrences.append(
                {
                    "occurrence_id": occurrence_id,
                    "part_id": part_id,
                    "parent_assembly_id": assembly_id,
                    "local_transform": common.serialize_transform(
                        child_local, native_length_to_cm=MM_TO_CM
                    ),
                    "world_transform": common.serialize_transform(
                        child_world, native_length_to_cm=MM_TO_CM
                    ),
                }
            )
            occurrence_objects[occurrence_id] = child
            if child.Name in occurrence_by_name:
                raise ValueError("FreeCAD document object names are not unique")
            occurrence_by_name[child.Name] = occurrence_id

    visit(root, (), None, None, True)
    joints = []
    grounded = set()
    for obj in root.Document.Objects:
        if "ObjectToGround" in obj.PropertiesList and obj.ObjectToGround is not None:
            target_object = obj.ObjectToGround
            occurrence_id = occurrence_by_name.get(target_object.Name)
            if occurrence_id is None:
                raise ValueError("FreeCAD grounded object is outside the exported assembly")
            grounded.add(occurrence_id)
    seen_joint_ids = set()
    for obj in root.Document.Objects:
        if not {"JointType", "Reference1", "Reference2"} <= set(obj.PropertiesList):
            continue
        native_type = str(obj.JointType)
        if native_type not in JOINT_TYPES:
            raise ValueError("unsupported FreeCAD native joint type: " + native_type)
        one, subpath_one = _reference_occurrence(obj.Reference1, occurrence_by_name)
        two, subpath_two = _reference_occurrence(obj.Reference2, occurrence_by_name)
        if one == two:
            raise ValueError("FreeCAD native joint connects one occurrence to itself")
        raw_joint_id = _property(obj, "MateCADId", obj.Label or obj.Name)
        joint_id = common.portable_id(raw_joint_id, fallback=obj.Name)
        if joint_id in seen_joint_ids:
            raise ValueError("FreeCAD native joint ids must be unique")
        seen_joint_ids.add(joint_id)
        kind = JOINT_TYPES[native_type]
        joints.append(
            {
                "joint_id": joint_id,
                "joint_type": kind,
                "occurrence_one": one,
                "occurrence_two": two,
                "connector_one": _connector(obj.Placement1, subpath_one),
                "connector_two": _connector(obj.Placement2, subpath_two),
                "motion": _motion(obj, kind),
            }
        )
    parts = _write_parts(target, part_definitions, assets, track)
    payload = common.write_bundle(
        target,
        case_id=str(request["case_id"]),
        parts=parts,
        assemblies=assemblies,
        occurrences=occurrences,
        joints=joints,
        grounded_occurrence_ids=sorted(grounded),
    )
    return payload, len(joints)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: full_assembly_freecad_worker.py REQUEST RESULT")
    request_path = Path(sys.argv[1]).resolve(strict=True)
    result_path = Path(sys.argv[2]).resolve()
    if result_path.exists():
        raise ValueError("refusing to overwrite FreeCAD adapter result")
    document = None
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        if request.get("schema") != REQUEST_SCHEMA or request.get("backend_id") != "freecad":
            raise ValueError("unsupported FreeCAD Full-Assembly request")
        module = _load(Path(request["candidate"]["path"]).resolve(strict=True))
        build = getattr(module, "build_assembly", None)
        if not callable(build):
            raise ValueError("FreeCAD candidate must define build_assembly(task, assets)")
        root = _root_from_result(build(request["task"], request["assets"]))
        document = root.Document
        document.recompute()
        payload, joint_count = _extract(root, request)
        body = {
            "schema": RESULT_SCHEMA,
            "case_id": str(request["case_id"]),
            "status": "ok",
            "assembly_sha256": payload["sha256"],
            "joint_count": joint_count,
            "diagnostics": [],
            "error": None,
        }
    except Exception as error:
        body = {
            "schema": RESULT_SCHEMA,
            "case_id": (
                str(request.get("case_id")) if isinstance(locals().get("request"), dict) else None
            ),
            "status": "error",
            "assembly_sha256": None,
            "joint_count": 0,
            "diagnostics": [],
            "error": f"{type(error).__name__}: {error}\n{traceback.format_exc()}",
        }
    finally:
        if document is not None:
            try:
                App.closeDocument(document.Name)
            except Exception:
                pass
    result_path.write_text(
        json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


main()
