"""Normalize one submitted assembly STEP into the geometry-only canonical bundle."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDF import TDF_Label, TDF_LabelSequence, TDF_Tool
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape, TopoDS_Solid
from OCP.XCAFDoc import XCAFDoc_DocumentTool

from ..full_assembly_evaluation import FULL_ASSEMBLY_GEOMETRY_PROFILE
from .full_assembly_native_common import (
    file_sha,
    identity_matrix,
    matmul,
    serialize_transform,
    write_bundle,
)

STEP_ARTIFACT_ADAPTER_VERSION = "1.0.0"
_MM_TO_CM = 0.1


@dataclass(frozen=True)
class StepArtifactNormalization:
    payload: dict[str, Any]
    free_shape_count: int
    part_count: int
    occurrence_count: int
    assembly_count: int
    ignored_empty_component_count: int
    product_structure_present: bool


def _label_entry(label: TDF_Label) -> str:
    value = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, value)
    return str(value.ToCString())


def _matrix(location: TopLoc_Location) -> tuple[tuple[float, ...], ...]:
    transform = location.Transformation()
    matrix = tuple(
        tuple(float(transform.Value(row, column)) for column in range(1, 5))
        for row in range(1, 4)
    ) + ((0.0, 0.0, 0.0, 1.0),)
    rotation = tuple(tuple(matrix[row][column] for column in range(3)) for row in range(3))
    norms = [
        math.sqrt(sum(rotation[row][column] ** 2 for row in range(3)))
        for column in range(3)
    ]
    dots = [
        sum(rotation[row][one] * rotation[row][two] for row in range(3))
        for one, two in ((0, 1), (0, 2), (1, 2))
    ]
    determinant = (
        rotation[0][0]
        * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1]
        * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2]
        * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
    )
    if (
        any(abs(value - 1.0) > 1e-8 for value in norms)
        or any(abs(value) > 1e-8 for value in dots)
        or abs(determinant - 1.0) > 1e-8
    ):
        raise ValueError("STEP occurrence contains a scaled, mirrored, or non-rigid placement")
    return matrix


def _solids(shape: TopoDS_Shape) -> tuple[TopoDS_Solid, ...]:
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    result: list[TopoDS_Solid] = []
    while explorer.More():
        result.append(TopoDS.Solid_s(explorer.Current()))
        explorer.Next()
    return tuple(result)


def _write_solid(shape: TopoDS_Solid, path: Path) -> None:
    local = TopoDS.Solid_s(shape.Located(TopLoc_Location()))
    writer = STEPControl_Writer()
    if writer.Transfer(local, STEPControl_AsIs) != IFSelect_RetDone:
        raise RuntimeError("OCCT could not transfer a STEP part definition")
    if (
        writer.Write(str(path)) != IFSelect_RetDone
        or not path.is_file()
        or path.stat().st_size == 0
    ):
        raise RuntimeError("OCCT could not write a STEP part definition")


def normalize_step_artifact(
    step_path: str | Path,
    output_directory: str | Path,
    *,
    case_id: str,
    evaluation_profile: str = FULL_ASSEMBLY_GEOMETRY_PROFILE,
) -> StepArtifactNormalization:
    """Read XDE product structure, explode material solids, and write a canonical bundle."""

    if evaluation_profile != FULL_ASSEMBLY_GEOMETRY_PROFILE:
        raise ValueError("STEP-only submissions support only the geometry-assembly profile")
    source = Path(step_path).expanduser().resolve(strict=True)
    if source.suffix.casefold() not in {".step", ".stp"} or not source.is_file():
        raise ValueError("STEP-only candidate must be one .step or .stp file")
    target = Path(output_directory).expanduser().resolve()
    if not target.is_dir() or any(target.iterdir()):
        raise ValueError("STEP artifact output directory must exist and be empty")

    document = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetProductMetaMode(True)
    if reader.ReadFile(str(source)) != IFSelect_RetDone or not reader.Transfer(document):
        raise ValueError("OCCT could not read the submitted STEP artifact")
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(document.Main())
    free = TDF_LabelSequence()
    shape_tool.GetFreeShapes(free)
    if free.Length() == 0:
        raise ValueError("submitted STEP artifact contains no free shape")

    parts_root = target / "parts"
    parts_root.mkdir()
    identity = identity_matrix()
    assemblies: list[dict[str, Any]] = [
        {
            "assembly_id": "root",
            "parent_assembly_id": None,
            "local_transform": serialize_transform(identity, native_length_to_cm=_MM_TO_CM),
            "world_transform": serialize_transform(identity, native_length_to_cm=_MM_TO_CM),
        }
    ]
    occurrences: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []
    part_by_definition: dict[tuple[str, int], str] = {}
    ignored_empty = 0
    product_structure_present = False

    def part_id_for(label: TDF_Label, solid_index: int, solid: TopoDS_Solid) -> str:
        key = (_label_entry(label), solid_index)
        existing = part_by_definition.get(key)
        if existing is not None:
            return existing
        part_id = f"part-{len(part_by_definition) + 1:05d}"
        geometry = parts_root / f"{part_id}.step"
        _write_solid(solid, geometry)
        parts.append(
            {
                "part_id": part_id,
                "geometry_file": geometry.relative_to(target).as_posix(),
                "geometry_sha256": file_sha(geometry),
            }
        )
        part_by_definition[key] = part_id
        return part_id

    def add_simple(
        definition: TDF_Label,
        *,
        parent_assembly_id: str,
        parent_world: tuple[tuple[float, ...], ...],
        component_local: tuple[tuple[float, ...], ...],
    ) -> None:
        nonlocal ignored_empty
        shape = shape_tool.GetShape_s(definition)
        material = _solids(shape)
        if not material:
            ignored_empty += 1
            return
        for solid_index, solid in enumerate(material, 1):
            internal = _matrix(solid.Location())
            local = matmul(component_local, internal)
            world = matmul(parent_world, local)
            part_id = part_id_for(definition, solid_index, solid)
            occurrence_id = f"occurrence-{len(occurrences) + 1:05d}"
            occurrences.append(
                {
                    "occurrence_id": occurrence_id,
                    "part_id": part_id,
                    "parent_assembly_id": parent_assembly_id,
                    "local_transform": serialize_transform(
                        local, native_length_to_cm=_MM_TO_CM
                    ),
                    "world_transform": serialize_transform(
                        world, native_length_to_cm=_MM_TO_CM
                    ),
                }
            )

    def referred(label: TDF_Label) -> TDF_Label:
        definition = TDF_Label()
        return definition if shape_tool.GetReferredShape_s(label, definition) else label

    def visit_assembly(
        definition: TDF_Label,
        *,
        assembly_id: str,
        world: tuple[tuple[float, ...], ...],
        active_definitions: frozenset[str] = frozenset(),
    ) -> None:
        nonlocal product_structure_present
        definition_entry = _label_entry(definition)
        if definition_entry in active_definitions:
            raise ValueError("STEP product structure contains an assembly cycle")
        active = active_definitions | {definition_entry}
        components = TDF_LabelSequence()
        if not shape_tool.GetComponents_s(definition, components, False):
            raise ValueError("XDE assembly label has no readable component sequence")
        product_structure_present = product_structure_present or components.Length() > 0
        for index in range(1, components.Length() + 1):
            component = components.Value(index)
            child_definition = referred(component)
            local = _matrix(shape_tool.GetLocation_s(component))
            child_world = matmul(world, local)
            if shape_tool.IsAssembly_s(child_definition):
                child_assembly_id = f"assembly-{len(assemblies):05d}"
                assemblies.append(
                    {
                        "assembly_id": child_assembly_id,
                        "parent_assembly_id": assembly_id,
                        "local_transform": serialize_transform(
                            local, native_length_to_cm=_MM_TO_CM
                        ),
                        "world_transform": serialize_transform(
                            child_world, native_length_to_cm=_MM_TO_CM
                        ),
                    }
                )
                visit_assembly(
                    child_definition,
                    assembly_id=child_assembly_id,
                    world=child_world,
                    active_definitions=active,
                )
            else:
                add_simple(
                    child_definition,
                    parent_assembly_id=assembly_id,
                    parent_world=world,
                    component_local=local,
                )

    for index in range(1, free.Length() + 1):
        top = free.Value(index)
        if shape_tool.IsAssembly_s(top):
            if free.Length() == 1:
                visit_assembly(top, assembly_id="root", world=identity)
            else:
                top_local = _matrix(shape_tool.GetLocation_s(top))
                top_id = f"assembly-{len(assemblies):05d}"
                assemblies.append(
                    {
                        "assembly_id": top_id,
                        "parent_assembly_id": "root",
                        "local_transform": serialize_transform(
                            top_local, native_length_to_cm=_MM_TO_CM
                        ),
                        "world_transform": serialize_transform(
                            top_local, native_length_to_cm=_MM_TO_CM
                        ),
                    }
                )
                visit_assembly(top, assembly_id=top_id, world=top_local)
        else:
            add_simple(
                top,
                parent_assembly_id="root",
                parent_world=identity,
                component_local=_matrix(shape_tool.GetLocation_s(top)),
            )
    if not parts or not occurrences:
        raise ValueError("submitted STEP artifact contains no material solid")

    assembly_by_id = {str(row["assembly_id"]): row for row in assemblies}
    retained_assembly_ids = {"root"}
    pending = {str(row["parent_assembly_id"]) for row in occurrences}
    while pending:
        assembly_id = pending.pop()
        if assembly_id in retained_assembly_ids:
            continue
        retained_assembly_ids.add(assembly_id)
        parent = assembly_by_id[assembly_id]["parent_assembly_id"]
        if parent is not None:
            pending.add(str(parent))
    retained_assemblies = [
        row for row in assemblies if str(row["assembly_id"]) in retained_assembly_ids
    ]
    ignored_empty += len(assemblies) - len(retained_assemblies)

    payload = write_bundle(
        target,
        case_id=case_id,
        parts=parts,
        assemblies=retained_assemblies,
        occurrences=occurrences,
        joints=[],
        grounded_occurrence_ids=[],
    )
    return StepArtifactNormalization(
        payload=payload,
        free_shape_count=free.Length(),
        part_count=len(parts),
        occurrence_count=len(occurrences),
        assembly_count=len(retained_assemblies),
        ignored_empty_component_count=ignored_empty,
        product_structure_present=product_structure_present,
    )


__all__ = [
    "STEP_ARTIFACT_ADAPTER_VERSION",
    "StepArtifactNormalization",
    "normalize_step_artifact",
]
