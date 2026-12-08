"""Shared-grid occupancy on the original B-Rep when mesh rasterization fails."""

from __future__ import annotations

import math

import numpy as np

_BREP_VOLUME_ERROR_LIMIT = 0.035
_REFINED_GRID_RESOLUTIONS = (352, 384, 416)


class _OccupancyVolumeError(ValueError):
    """The sampled grid cannot reproduce the known material volume."""


def brep_bounds(shape):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    bounds = np.asarray(box.Get()).reshape(2, 3)
    if not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError("nonfinite solid bounds")
    return bounds


def _brep_occupancy(shape, bounds, origin, spacing, n, scale):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.IntCurveSurface import IntCurveSurface_Tangent
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_OUT, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    tolerance = max(scale * 1e-9, 1e-8)
    grid = [o + s * np.arange(n) for o, s in zip(origin, spacing, strict=True)]
    visible = [
        np.flatnonzero((values >= bounds[0, i] - tolerance) & (values <= bounds[1, i] + tolerance))
        for i, values in enumerate(grid)
    ]
    axis = max(range(3), key=lambda i: len(visible[i]))
    a, b = [i for i in range(3) if i != axis]
    mask = np.zeros((n, n, n), dtype=bool).transpose(axis, a, b)
    direction = gp_Dir(*(1.0 if i == axis else 0.0 for i in range(3)))
    start = float(bounds[0, axis] - 2 * spacing[axis])
    stop = float(bounds[1, axis] + 2 * spacing[axis] - start)
    intersector = IntCurvesFace_ShapeIntersector()
    intersector.Load(shape, tolerance)

    solids = []
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        solids.append(BRepClass3d_SolidClassifier(TopoDS.Solid_s(explorer.Current())))
        explorer.Next()
    if not solids:
        raise ValueError("no solid for direct occupancy")

    def classify(pos, coordinate):
        pos[axis] = coordinate
        states = []
        for classifier in solids:
            classifier.Perform(gp_Pnt(*pos), tolerance)
            states.append(classifier.State())
        if TopAbs_IN in states:
            return True
        # A boundary center has no interior material under the open-solid convention.
        if all(state in {TopAbs_OUT, TopAbs_ON} for state in states):
            return False
        return None

    xgrid = grid[axis] - start
    coords = [0.0] * 3
    for i in visible[a]:
        coords[a] = float(grid[a][i])
        for j in visible[b]:
            coords[axis] = start
            coords[b] = float(grid[b][j])
            intersector.Perform(gp_Lin(gp_Pnt(*coords), direction), 0.0, stop)
            if not intersector.IsDone():
                raise ValueError("an original-solid ray intersection did not finish")
            # Ignore tangencies for parity; duplicated or odd crossings still need classification.
            crossings = sorted(
                intersector.WParameter(k)
                for k in range(1, intersector.NbPnt() + 1)
                if intersector.Transition(k) != IntCurveSurface_Tangent
            )
            distinct = []
            for crossing in crossings:
                if 0 < crossing < stop and (
                    not distinct or crossing - distinct[-1] > tolerance * 4
                ):
                    distinct.append(crossing)
            if not distinct:
                continue
            parity = len(distinct) == len(crossings) and len(distinct) % 2 == 0 and len(solids) == 1
            if parity:
                pairs = zip(distinct[::2], distinct[1::2], strict=True)
            else:
                endpoints = [0.0, *distinct, stop]
                intervals = []
                for lo, hi in zip(endpoints[:-1], endpoints[1:], strict=True):
                    if not np.any((xgrid > lo) & (xgrid < hi)):
                        continue
                    inside = classify(coords, start + (lo + hi) * 0.5)
                    if inside is None:
                        inside = classify(coords, start + lo + (hi - lo) / 3)
                    if inside is None:
                        for k in np.flatnonzero((xgrid > lo) & (xgrid < hi)):
                            point_inside = classify(coords, float(grid[axis][k]))
                            if point_inside is None:
                                raise ValueError("ambiguous original-solid voxel center")
                            mask[k, i, j] = point_inside
                        continue
                    if inside:
                        intervals.append((lo, hi))
                pairs = intervals
            for lo, hi in pairs:
                mask[
                    np.searchsorted(xgrid, lo, side="right") : np.searchsorted(
                        xgrid, hi, side="left"
                    ),
                    i,
                    j,
                ] = True
    return mask.transpose(np.argsort((axis, a, b))).transpose(2, 1, 0).ravel()


def brep_ray_material_iou(target, candidate, *, scale, expected_volume, direct=False):
    from .geometry_voxel import VOXEL_GRID_RESOLUTION, _closed_surface

    shapes = (target, candidate)
    views, bounds = [], []
    for shape in shapes:
        view = None
        if not direct:
            try:
                view = _closed_surface(shape, scale)
            except (RuntimeError, ValueError):
                pass
        limit = (
            np.asarray(view.GetBounds()).reshape(3, 2).T if view is not None else brep_bounds(shape)
        )
        views.append(view)
        bounds.append(limit)
    lower = np.minimum(bounds[0][0], bounds[1][0])
    upper = np.maximum(bounds[0][1], bounds[1][1])
    volumes = tuple(abs(expected_volume(shape)) for shape in shapes)
    if any(not math.isfinite(volume) or volume <= 0 for volume in volumes):
        raise ValueError("cannot validate solid occupancy against B-Rep volume")

    def measure(resolution):
        return _ray_grid_iou(shapes, views, bounds, lower, upper, volumes, scale, resolution)

    try:
        return measure(VOXEL_GRID_RESOLUTION)
    except _OccupancyVolumeError as initial_error:
        # More cells only help under-resolution. Do not retry ray failures,
        # change registration, or relax the independent volume check.
        previous = None
        for resolution in _REFINED_GRID_RESOLUTIONS:
            try:
                iou = measure(resolution)
            except _OccupancyVolumeError:
                continue
            if previous is not None and abs(iou - previous) <= max(2e-5, 0.02 * iou):
                return iou
            previous = iou
        raise ValueError(
            f"{initial_error}; refined grids failed volume and convergence checks"
        ) from initial_error


def _ray_grid_iou(shapes, views, bounds, lower, upper, volumes, scale, n):
    from .geometry_voxel import _occupancy

    spacing = (upper - lower) / n
    if not np.isfinite(spacing).all() or not np.all(spacing > 0):
        raise ValueError("invalid shared occupancy grid")
    origin = lower + spacing * 0.5
    masks, counts = [], []
    for shape, view, limit, expected in zip(shapes, views, bounds, volumes, strict=True):
        if view is not None:
            mask = _occupancy(view, origin, spacing, resolution=n)
        else:
            mask = _brep_occupancy(shape, limit, origin, spacing, n, scale)
        count = int(np.count_nonzero(mask))
        if not count:
            raise _OccupancyVolumeError("shared voxel grid misses a material solid")
        rel_error = abs(count * float(spacing.prod()) - expected) / expected
        if view is None and rel_error > _BREP_VOLUME_ERROR_LIMIT:
            raise _OccupancyVolumeError(
                f"original-solid occupancy volume differs by {rel_error:.3%}"
            )
        masks.append(mask)
        counts.append(count)
    np.logical_and(masks[0], masks[1], out=masks[0])
    intersect = int(np.count_nonzero(masks[0]))
    return intersect / (sum(counts) - intersect)


def _make_brep_ray_sampler(shape, bounds, axis, scale):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.IntCurveSurface import IntCurveSurface_Tangent
    from OCP.TopAbs import TopAbs_IN, TopAbs_OUT, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    tolerance = max(scale * 1e-9, 1e-8)
    a, b = (i for i in range(3) if i != axis)
    start = float(bounds[0, axis] - 32 * tolerance)
    stop = float(bounds[1, axis] - start + 32 * tolerance)
    direction = gp_Dir(*(float(i == axis) for i in range(3)))
    intersector = IntCurvesFace_ShapeIntersector()
    intersector.Load(shape, tolerance)
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    if not explorer.More():
        raise ValueError("original B-Rep has no solid for ray integration")
    classifier = BRepClass3d_SolidClassifier(TopoDS.Solid_s(explorer.Current()))
    explorer.Next()
    if explorer.More():
        raise ValueError("ray integration requires a single material solid")

    def intervals(uv):
        point = [0.0] * 3
        point[axis] = start
        point[a], point[b] = map(float, uv)
        intersector.Perform(gp_Lin(gp_Pnt(*point), direction), 0.0, stop)
        if not intersector.IsDone():
            raise ValueError("an original-solid ray intersection did not finish")
        crossings = sorted(
            intersector.WParameter(index)
            for index in range(1, intersector.NbPnt() + 1)
            if intersector.Transition(index) != IntCurveSurface_Tangent
        )
        distinct = []
        for hit in crossings:
            if 0 < hit < stop and (not distinct or hit - distinct[-1] > 4 * tolerance):
                distinct.append(hit)
        if len(distinct) == len(crossings) and len(distinct) % 2 == 0:
            return [
                (start + lo, start + hi)
                for lo, hi in zip(distinct[::2], distinct[1::2], strict=True)
            ]
        endpoints = [0.0, *distinct, stop]
        spans = []
        for lo, hi in zip(endpoints[:-1], endpoints[1:], strict=True):
            point[axis] = start + (lo + hi) * 0.5
            classifier.Perform(gp_Pnt(*point), tolerance)
            if classifier.State() == TopAbs_IN:
                spans.append((start + lo, start + hi))
            elif classifier.State() != TopAbs_OUT:
                raise ValueError("ambiguous original-solid ray interval")
        return spans

    return intervals


def brep_ray_integral_iou(target, candidate, *, scale, expected_volume) -> float:
    """Integrate overlap of exact ray intervals without quantizing thin material.

    Sample the two solids on the same projected overlap window. Validate separate
    estimates of their full volumes against integrated B-Rep volumes, then use
    those B-Rep volumes in the IoU denominator. Require convergence at two levels.
    """
    from scipy.stats import qmc

    shapes = target, candidate
    bounds = tuple(brep_bounds(shape) for shape in shapes)
    volumes = np.asarray([expected_volume(shape) for shape in shapes], dtype=float)
    if not np.all(np.isfinite(volumes) & (volumes > 0)):
        raise ValueError("cannot validate ray integration against B-Rep volume")
    lower = np.maximum(bounds[0][0], bounds[1][0])
    upper = np.minimum(bounds[0][1], bounds[1][1])
    if np.any(upper <= lower):
        return 0.0  # Disjoint AABBs certify zero material intersection.
    axis = int(np.argmin(upper - lower))
    transverse = [i for i in range(3) if i != axis]
    first_ray, second_ray = (
        _make_brep_ray_sampler(shape, box, axis, scale)
        for shape, box in zip(shapes, bounds, strict=True)
    )
    projected = [box[:, transverse] for box in (*bounds, np.stack((lower, upper)))]
    extents = [box[1] - box[0] for box in projected]
    areas = np.array([extent.prod() for extent in extents])
    points = qmc.Sobol(2, scramble=True, seed=1729).random_base2(18)
    sums = np.zeros(3)
    previous = None
    offset = 0
    for exponent in range(14, 19):
        count = 2**exponent
        samples = points[offset:count]
        for index, ray in enumerate((first_ray, second_ray)):
            for uv in projected[index][0] + extents[index] * samples:
                sums[index] += sum(hi - lo for lo, hi in ray(uv))
        for uv in projected[2][0] + extents[2] * samples:
            first = first_ray(uv)
            if first:
                second = second_ray(uv)
                sums[2] += sum(
                    max(0.0, min(a_hi, b_hi) - max(a_lo, b_lo))
                    for a_lo, a_hi in first
                    for b_lo, b_hi in second
                )
        measured = sums * areas / count
        errors = np.abs(measured[:2] - volumes) / volumes
        intersection = measured[2]
        if (
            max(errors) <= _BREP_VOLUME_ERROR_LIMIT
            and 0 <= intersection <= min(volumes) * (1.0 + 1e-9)
        ):
            intersection = min(intersection, *volumes)
            iou = float(intersection / (sum(volumes) - intersection))
            if previous is not None and abs(iou - previous) <= max(2e-5, 0.02 * iou):
                return iou
            previous = iou
        else:
            previous = None
        offset = count
    raise ValueError("original-solid ray integral failed volume or convergence validation")
