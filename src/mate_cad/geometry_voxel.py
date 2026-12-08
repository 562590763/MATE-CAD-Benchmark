"""Bounded, deterministic material IoU when the solid Boolean is unreliable."""

from __future__ import annotations

from typing import Any

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkCleanPolyData, vtkFeatureEdges
from vtkmodules.vtkImagingStencil import vtkImageStencilToImage, vtkPolyDataToImageStencil

VOXEL_GRID_RESOLUTION = 256


def _closed_surface(shape: Any, scale: float) -> vtkPolyData:
    mesher = BRepMesh_IncrementalMesh(shape, max(scale / 2560, 1e-7), False, 0.12, False)
    if not mesher.IsDone():
        raise ValueError("B-Rep could not be tessellated for voxel IoU")

    vertices, triangles = [], []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, location)
        if mesh is None:
            raise ValueError("B-Rep face has no tessellation for voxel IoU")
        transform = location.Transformation()
        offset = len(vertices) - 1
        vertices.extend(
            mesh.Node(i).Transformed(transform).Coord() for i in range(1, mesh.NbNodes() + 1)
        )
        for i in range(1, mesh.NbTriangles() + 1):
            a, b, c = mesh.Triangle(i).Get()
            if face.Orientation() == TopAbs_REVERSED:
                b, c = c, b
            triangles.append((offset + a, offset + b, offset + c))
        explorer.Next()

    if not triangles or not np.all(np.isfinite(vertices)):
        raise ValueError("B-Rep has no finite triangular surface for voxel IoU")
    points = vtkPoints()
    points.SetData(numpy_to_vtk(np.asarray(vertices, dtype=np.float64), deep=True))
    cells = vtkCellArray()
    offsets = np.arange(len(triangles) + 1, dtype=np.int64) * 3
    indices = np.asarray(triangles, dtype=np.int64).ravel()
    cells.SetData(
        numpy_to_vtkIdTypeArray(offsets, deep=True), numpy_to_vtkIdTypeArray(indices, deep=True)
    )
    surface = vtkPolyData()
    surface.SetPoints(points)
    surface.SetPolys(cells)

    clean = vtkCleanPolyData()
    clean.SetInputData(surface)
    clean.ToleranceIsAbsoluteOn()
    clean.SetAbsoluteTolerance(max(scale * 1e-9, 1e-10))
    clean.SetConvertPolysToLines(False)
    clean.SetConvertLinesToPoints(False)
    clean.Update()
    closed = clean.GetOutput()

    edges = vtkFeatureEdges()
    edges.SetInputData(closed)
    edges.BoundaryEdgesOn()
    edges.NonManifoldEdgesOn()
    edges.FeatureEdgesOff()
    edges.ManifoldEdgesOff()
    edges.Update()
    if closed.GetNumberOfPolys() == 0 or edges.GetOutput().GetNumberOfCells() != 0:
        raise ValueError("voxel IoU requires a closed, manifold tessellation")
    return closed


def _occupancy(
    surface: vtkPolyData, origin: np.ndarray, spacing: np.ndarray, *, resolution: int | None = None
) -> np.ndarray:
    if resolution is None:
        resolution = VOXEL_GRID_RESOLUTION
    stencil = vtkPolyDataToImageStencil()
    stencil.SetInputData(surface)
    stencil.SetOutputOrigin(*origin)
    stencil.SetOutputSpacing(*spacing)
    stencil.SetOutputWholeExtent(*((0, resolution - 1) * 3))
    stencil.SetEnableSMP(False)
    image = vtkImageStencilToImage()
    image.SetInputConnection(stencil.GetOutputPort())
    image.SetOutputScalarTypeToUnsignedChar()
    image.SetInsideValue(1)
    image.SetOutsideValue(0)
    image.Update()
    return vtk_to_numpy(image.GetOutput().GetPointData().GetScalars()).astype(bool)


def voxel_material_iou(target: Any, candidate: Any, *, scale: float) -> float:
    """Measure aligned material on one shared rectangular grid; never rescale either solid."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("voxel IoU requires a finite positive length scale")
    first, second = (_closed_surface(shape, scale) for shape in (target, candidate))
    left, right = (np.asarray(s.GetBounds()).reshape(3, 2) for s in (first, second))
    lower = np.minimum(left[:, 0], right[:, 0])
    upper = np.maximum(left[:, 1], right[:, 1])
    spacing = (upper - lower) / VOXEL_GRID_RESOLUTION
    if not np.all(np.isfinite(spacing)) or not np.all(spacing > 0):
        raise ValueError("voxel IoU requires a finite three-dimensional grid")
    origin = lower + spacing * 0.5
    first_mask, second_mask = (_occupancy(s, origin, spacing) for s in (first, second))
    first_count, second_count = np.count_nonzero(first_mask), np.count_nonzero(second_mask)
    if min(first_count, second_count) == 0:
        raise ValueError("shared voxel grid misses a solid")
    np.logical_and(first_mask, second_mask, out=first_mask)
    intersection = np.count_nonzero(first_mask)
    return float(intersection / (first_count + second_count - intersection))
