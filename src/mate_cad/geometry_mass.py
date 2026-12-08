"""Conservative checks for solids whose native mass properties are unusable."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.BRepGProp import BRepGProp
from OCP.gp import gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_COMPSOLID, TopAbs_SOLID
from OCP.TopoDS import TopoDS, TopoDS_Iterator

from .geometry_brep_voxel import brep_bounds


def solid_with_auxiliary_geometry(root: Any) -> Any | None:
    """Identify one material solid accompanied by non-material STEP entities."""
    if root.ShapeType() not in {TopAbs_COMPOUND, TopAbs_COMPSOLID}:
        return None
    solids = []
    auxiliary = False

    def visit(shape):
        nonlocal auxiliary
        kind = shape.ShapeType()
        if kind == TopAbs_SOLID:
            solids.append(TopoDS.Solid_s(shape))
        elif kind in {TopAbs_COMPOUND, TopAbs_COMPSOLID}:
            iterator = TopoDS_Iterator(shape)
            while iterator.More():
                visit(iterator.Value())
                iterator.Next()
        else:
            auxiliary = True

    visit(root)
    return solids[0] if auxiliary and len(solids) == 1 else None


def _mass_properties(properties: Any) -> tuple[float, np.ndarray, float]:
    mass = float(properties.Mass())
    center = np.asarray(properties.CentreOfMass().Coord(), dtype=float)
    inertia = properties.MatrixOfInertia()
    trace = sum(float(inertia.Value(i, i)) for i in (1, 2, 3))
    return mass, center, trace


def _outside(center: np.ndarray, bounds: np.ndarray, margin: float) -> bool:
    return bool(np.any(center < bounds[0] - margin) or np.any(center > bounds[1] + margin))


def recover_inertia_length(shape: Any) -> float | None:
    """Reintegrate the same central moment; require stable, physical estimates."""
    bounds = brep_bounds(shape)
    midpoint = gp_Pnt(*bounds.mean(axis=0))
    length = float(np.linalg.norm(bounds[1] - bounds[0]))
    if not math.isfinite(length) or length <= 0:
        return None
    previous = None
    for eps in (1e-5, 1e-7, 1e-9):
        properties = GProp_GProps(midpoint)
        error = BRepGProp.VolumeProperties_s(shape, properties, eps)
        mass, center, trace = _mass_properties(properties)
        squared = 6 * trace / mass if mass else float("nan")
        if (
            not 0 <= error <= 1e-3
            or not math.isfinite(mass)
            or not 0 < squared <= (3 * length) ** 2
            or not np.isfinite(center).all()
            or _outside(center, bounds, 1e-6 * length)
        ):
            continue
        result = math.sqrt(squared)
        if (
            previous
            and math.isclose(previous[0], mass, rel_tol=1e-4)
            and math.isclose(previous[1], result, rel_tol=1e-4)
        ):
            return result
        previous = mass, result
    return None


def has_inconsistent_material_boundary(shape: Any) -> bool:
    """Require independent evidence, not merely an error from CAD integration.

    A finite solid cannot have a centroid outside its own bounds and negative
    central inertia. Confirm both contradictions by integration over a closed,
    consistently oriented triangulation at two independently built precisions.
    """
    from vtkmodules.util.numpy_support import vtk_to_numpy

    from .geometry_voxel import _closed_surface

    bounds = brep_bounds(shape)
    middle = bounds.mean(axis=0)
    length = float(np.linalg.norm(bounds[1] - bounds[0]))
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    native_mass, native_center, native_trace = _mass_properties(props)
    if (
        not math.isfinite(native_mass)
        or not math.isfinite(length)
        or abs(native_mass) <= 1e-30
        or not np.isfinite(native_center).all()
        or not _outside(native_center, bounds, length * 1e-4)
        or not native_trace / native_mass < -1e-6 * length**2
    ):
        return False
    for mesh_scale in (length, 0.5 * length):
        # Copy without a mesh so the finer measurement cannot reuse the first mesh.
        copy = BRepBuilderAPI_Copy(shape, True, False).Shape()
        try:
            mesh = _closed_surface(copy, mesh_scale)
        except (RuntimeError, ValueError):
            return False
        ids = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        edges = np.column_stack((ids.ravel(), ids[:, [1, 2, 0]].ravel()))
        forward = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
        reverse = edges[:, ::-1]
        reverse = reverse[np.lexsort((reverse[:, 1], reverse[:, 0]))]
        if not np.array_equal(forward, reverse):
            return False
        triangles = vtk_to_numpy(mesh.GetPoints().GetData())[ids] - middle
        signed = (
            np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])) / 6
        )
        volume = float(signed.sum())
        if not math.isclose(volume, native_mass, rel_tol=0.02):
            return False
        summed = triangles.sum(axis=1)
        center = (signed @ summed) / (4 * volume)
        radial_moments = (triangles**2).sum(axis=(1, 2)) + (summed**2).sum(axis=1)
        variance_trace = float(signed @ radial_moments) / (20 * volume) - float(center @ center)
        if (
            not np.isfinite(center).all()
            or not _outside(center + middle, bounds, length * 1e-4)
            or not variance_trace < -1e-6 * length**2
        ):
            return False
    return True
