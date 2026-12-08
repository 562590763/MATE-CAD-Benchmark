"""Fixed-budget surface sampling and rigid ICP for CAD geometry evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

try:
    from scipy.spatial import cKDTree
except ImportError:  # The vectorized implementation uses the same exact distances.
    cKDTree = None

GEOMETRY_METRIC_VERSION = "mate-cad-geometry-2.2"
SURFACE_SAMPLE_SEED = 1729
ICP_ITERATIONS = 40
ICP_STARTS = 3


class TrimmedFaceSamplingError(ValueError):
    """The usual proposal budget could not collect its target oversampling pool."""


def _sample_trimmed_face(
    face: Any, count: int, rng: np.random.Generator, *, recover_trim_pool: bool = False
) -> np.ndarray:
    """Sample the original trimmed surface, weighted by its area element."""
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    if not np.isfinite((u0, u1, v0, v1)).all() or u1 <= u0 or v1 <= v0:
        raise ValueError("CAD face has invalid trimmed parameter bounds")
    surface = BRepAdaptor_Surface(face)
    point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    points, weights = [], []
    goal = max(512, 24 * count)
    for _ in range(32):
        for x, y in rng.random((max(1024, min(goal, 4096)), 2)):
            u, v = u0 + float(x) * (u1 - u0), v0 + float(y) * (v1 - v0)
            if BRepClass_FaceClassifier(face, gp_Pnt2d(u, v), 1e-9).State() != TopAbs_IN:
                continue
            surface.D1(u, v, point, du, dv)
            xyz = point.Coord()
            weight = du.Crossed(dv).Magnitude()
            if weight > 0 and np.isfinite(weight) and np.isfinite(xyz).all():
                points.append(xyz)
                weights.append(weight)
        if len(points) >= goal:
            probability = np.asarray(weights)
            return np.asarray(points)[
                rng.choice(len(points), count, p=probability / probability.sum())
            ]
    if recover_trim_pool and len(points) >= max(128, 24 * count):
        # Only on a failed measurement: tolerate the fixed 512-point floor for
        # small requests, but keep the same per-point oversampling criterion
        # after accounting for unequal weights. All points passed the trim test.
        probability = np.asarray(weights)
        probability /= probability.sum()
        concentration = float(probability @ probability)
        if 0 < concentration <= 1 / max(128, 24 * count):
            return np.asarray(points)[rng.choice(len(points), count, p=probability)]
    raise TrimmedFaceSamplingError("CAD face could not be sampled inside its trimming boundaries")


def surface_samples(
    shape: Any,
    count: int,
    *,
    length_scale: float,
    parametric_only: bool = False,
    mixed_sample_fallback: list[int] | None = None,
    recover_trim_pool: bool = False,
) -> np.ndarray:
    """Area-weighted samples of a deterministically tessellated B-Rep surface.

    Deflection scales with the normalized object, not its original unit.
    Each call owns its RNG; parallel scheduling cannot change the points.
    """
    if not parametric_only:
        mesher = BRepMesh_IncrementalMesh(shape, max(length_scale * 1e-3, 1e-7), False, 0.2, False)
        mesher.Perform()
    triangles, unmeshed = [], []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        location = TopLoc_Location()
        mesh = None if parametric_only else BRep_Tool.Triangulation_s(face, location)
        if mesh is None or mesh.NbTriangles() == 0:
            properties = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, properties)
            area = properties.Mass()
            if not np.isfinite(area) or area < 0:
                raise ValueError("CAD face has no reliable area for surface sampling")
            if area > 0:
                unmeshed.append((face, area))
            explorer.Next()
            continue
        transform = location.Transformation()
        vertices = np.asarray(
            [mesh.Node(i).Transformed(transform).Coord() for i in range(1, mesh.NbNodes() + 1)],
            dtype=float,
        )
        for i in range(1, mesh.NbTriangles() + 1):
            tri = mesh.Triangle(i)
            triangles.append(vertices[[tri.Value(j) - 1 for j in (1, 2, 3)]])
        explorer.Next()
    tri = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
    if not np.all(np.isfinite(tri)):
        raise ValueError("CAD surface contains nonfinite triangles")
    areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    valid = areas > 0
    tri, areas = tri[valid], areas[valid]
    weights = np.concatenate((areas * 0.5, [area for _, area in unmeshed])) if unmeshed else areas
    if not len(weights) or not np.isfinite(weights.sum()) or weights.sum() <= 0:
        raise ValueError("CAD surface has zero area")
    rng = np.random.default_rng(SURFACE_SAMPLE_SEED)
    selected = rng.choice(len(weights), count, p=weights / weights.sum())
    mesh_mask = selected < len(tri)
    chosen = tri[selected[mesh_mask]]
    if mixed_sample_fallback is not None and unmeshed:
        mixed_sample_fallback.append(len(unmeshed))
        u = np.sqrt(rng.random((len(chosen), 1)))
        v = rng.random((len(chosen), 1))
    else:
        uv = rng.random((len(chosen), 2))
        u = np.sqrt(uv[:, 0:1])
        v = uv[:, 1:2]
    samples = np.empty((count, 3), dtype=float)
    samples[mesh_mask] = (1 - u) * chosen[:, 0] + u * (1 - v) * chosen[:, 1] + u * v * chosen[:, 2]
    for index, (face, _) in enumerate(unmeshed, start=len(tri)):
        face_mask = selected == index
        if np.any(face_mask):
            samples[face_mask] = _sample_trimmed_face(
                face, int(face_mask.sum()), rng, recover_trim_pool=recover_trim_pool
            )
    return samples


def nearest(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest neighbors with deterministic first-index tie breaking."""
    if cKDTree is not None and len(target) >= 32:
        distances, neighbors = cKDTree(target).query(source, k=2, workers=1)
        indices = neighbors[:, 0].copy()
        possible_ties = distances[:, 1] <= distances[:, 0] * (1 + 1e-14) + 1e-15
        for row in np.flatnonzero(possible_ties):
            indices[row] = np.argmin(np.sum((source[row] - target) ** 2, axis=1))
        return np.sqrt(np.sum((source - target[indices]) ** 2, axis=1)), indices
    distances, indices = [], []
    for start in range(0, len(source), 128):
        squared = np.sum((source[start : start + 128, None] - target[None]) ** 2, axis=2)
        index = np.argmin(squared, axis=1)
        indices.append(index)
        distances.append(np.sqrt(squared[np.arange(len(index)), index]))
    return np.concatenate(distances), np.concatenate(indices)


def rigid_icp(
    source: np.ndarray,
    target: np.ndarray,
    initial: np.ndarray,
    *,
    length_scale: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Point-to-point ICP with fixed budget; never changes scale or recenters afterward."""
    matrix = initial.copy()
    previous = float("inf")
    converged = False
    for _iteration in range(ICP_ITERATIONS):
        moved = source @ matrix[:3, :3].T + matrix[:3, 3]
        distances, indices = nearest(moved, target)
        loss = float(np.mean(distances**2))
        if previous - loss <= length_scale**2 * 1e-12 and previous >= loss:
            converged = True
            break
        previous = loss
        matched = target[indices]
        center_one, center_two = moved.mean(axis=0), matched.mean(axis=0)
        u, _, vt = np.linalg.svd((moved - center_one).T @ (matched - center_two))
        correction = np.eye(3)
        correction[2, 2] = np.linalg.det(vt.T @ u.T)
        rotation = vt.T @ correction @ u.T
        step = np.eye(4)
        step[:3, :3] = rotation
        step[:3, 3] = center_two - rotation @ center_one
        matrix = step @ matrix
    return matrix, {"iterations": _iteration + 1, "converged": converged}
