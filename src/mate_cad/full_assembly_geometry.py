"""Rigid-gauge-invariant B-Rep pair measurements for generated Full-Assembly parts."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.gp import gp_Pnt, gp_Trsf
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_IN, TopAbs_SOLID, TopAbs_VERTEX
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from simplecadapi.inspect.brep import (
    compare_material_rdescriptor,
    inspect_step_rsummary,
    load_step_rshape,
)

from .execution.boundary_client import (
    BoundaryMeasurementError,
    BoundaryProcessError,
    measure,
    measure_fresh,
)
from .geometry_mass import (
    has_inconsistent_material_boundary,
    recover_inertia_length,
    solid_with_auxiliary_geometry,
)
from .geometry_registration import (
    GEOMETRY_METRIC_VERSION,
    ICP_STARTS,
    SURFACE_SAMPLE_SEED,
    nearest,
    rigid_icp,
    surface_samples,
)


def _mass_frame(shape: Any) -> tuple[np.ndarray, np.ndarray]:
    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, properties)
    center = np.asarray(properties.CentreOfMass().Coord(), dtype=float)
    matrix = properties.MatrixOfInertia()
    inertia = np.asarray(
        [[float(matrix.Value(row, column)) for column in range(1, 4)] for row in range(1, 4)]
    )
    eigenvalues, eigenvectors = np.linalg.eigh(inertia)
    order = np.argsort(eigenvalues)
    frame = eigenvectors[:, order]
    if np.linalg.det(frame) < 0:
        frame[:, 2] *= -1.0
    return center, frame


def _proper_signed_permutations() -> tuple[np.ndarray, ...]:
    result: list[np.ndarray] = []
    for permutation in itertools.permutations(range(3)):
        base = np.eye(3)[:, permutation]
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            matrix = base @ np.diag(signs)
            if np.linalg.det(matrix) > 0.5:
                result.append(matrix)
    return tuple(result)


_PROPER_AXIS_EQUIVALENTS = _proper_signed_permutations()


class UnsafeBoundaryDistanceError(RuntimeError):
    """An isolated OCCT boundary worker failed or crashed."""


class UnsafeMaterialIoUError(UnsafeBoundaryDistanceError):
    """The boundary was sampled, but no validated material IoU was measured."""


class InvalidCandidateMaterialBRep(ValueError):
    """Independent integrations establish a physically inconsistent candidate solid."""


def _shape_vertices_are_finite(shape: Any) -> bool:
    """Reject degenerate vertices before unsafe boundary-distance calls."""

    explorer = TopExp_Explorer(shape, TopAbs_VERTEX)
    vertex_count = 0
    while explorer.More():
        vertex_count += 1
        try:
            point = BRep_Tool.Pnt_s(TopoDS.Vertex_s(explorer.Current()))
            if not all(math.isfinite(float(value)) for value in point.Coord()):
                return False
        except Exception:
            return False
        explorer.Next()
    return vertex_count > 0


def _transform(shape: Any, rotation: np.ndarray, translation: np.ndarray) -> Any:
    trsf = gp_Trsf()
    trsf.SetValues(
        float(rotation[0, 0]),
        float(rotation[0, 1]),
        float(rotation[0, 2]),
        float(translation[0]),
        float(rotation[1, 0]),
        float(rotation[1, 1]),
        float(rotation[1, 2]),
        float(translation[1]),
        float(rotation[2, 0]),
        float(rotation[2, 1]),
        float(rotation[2, 2]),
        float(translation[2]),
    )
    operation = BRepBuilderAPI_Transform(shape, trsf, True)
    operation.Build()
    if not operation.IsDone():
        raise RuntimeError("OCCT rigid registration transform failed")
    return operation.Shape()


def _uniform_scale(shape: Any, factor: float) -> Any:
    transform = gp_Trsf()
    transform.SetScale(gp_Pnt(0.0, 0.0, 0.0), factor)
    operation = BRepBuilderAPI_Transform(shape, transform, True)
    operation.Build()
    if not operation.IsDone():
        raise RuntimeError("OCCT uniform scale transform failed")
    return operation.Shape()


def _mass_registration_matrices(target: Any, candidate: Any) -> tuple[np.ndarray, ...]:
    """Use the released mass frame for both exact and accelerated distances."""

    target_center, target_frame = _mass_frame(target)
    candidate_center, candidate_frame = _mass_frame(candidate)
    matrices = []
    for equivalent in _PROPER_AXIS_EQUIVALENTS:
        rotation = target_frame @ equivalent @ candidate_frame.T
        translation = target_center - rotation @ candidate_center
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = translation
        matrices.append(matrix)
    return tuple(matrices)


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _sampled_bidirectional_statistics(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    """Deterministic symmetric CD/HD statistics for bounded surface samples."""

    if left.ndim != 2 or right.ndim != 2 or left.shape[1:] != (3,) or right.shape[1:] != (3,):
        raise ValueError("surface samples must be non-empty Nx3 arrays")
    if len(left) == 0 or len(right) == 0:
        raise ValueError("surface samples must not be empty")
    left_to_right = nearest(left, right)[0]
    right_to_left = nearest(right, left)[0]
    return {
        "hausdorff": max(float(np.max(left_to_right)), float(np.max(right_to_left))),
        "chamfer": 0.5 * (float(np.mean(left_to_right)) + float(np.mean(right_to_left))),
        "hd95": max(
            float(np.percentile(left_to_right, 95)),
            float(np.percentile(right_to_left, 95)),
        ),
    }


def _shape_volume(shape: Any) -> float:
    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, properties)
    return abs(float(properties.Mass()))


def _inertia_length_scale(shape: Any) -> float:
    """Rotation-invariant extent: sqrt(6 trace(I_com) / mass).

    Uniform density cancels. This equals the diagonal for a solid box and
    scales linearly under uniform scaling, without choosing coordinate axes.
    It normalizes distances only; it never rescales an individual part.
    """
    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, properties)
    mass = float(properties.Mass())
    inertia = properties.MatrixOfInertia()
    squared = (
        6.0 * sum(float(inertia.Value(i, i)) for i in (1, 2, 3)) / mass
        if mass != 0.0
        else float("nan")
    )
    if not math.isfinite(squared) or squared <= 0.0:
        raise UnsafeBoundaryDistanceError("OCCT could not compute a finite inertia length scale")
    return math.sqrt(squared)


def _load_scoring_shape(path: Path) -> Any:
    shape = load_step_rshape(path)
    solid = solid_with_auxiliary_geometry(shape)
    if solid is not None:
        try:
            _inertia_length_scale(shape)
        except UnsafeBoundaryDistanceError:
            # The material summary already excludes auxiliary, non-solid entities.
            return solid
    return shape


def _scoring_length(shape: Any, path: Path, *, candidate: bool) -> float:
    try:
        return _inertia_length_scale(shape)
    except UnsafeBoundaryDistanceError:
        recovered = recover_inertia_length(shape)
        if recovered is not None:
            return recovered
        if candidate and has_inconsistent_material_boundary(shape):
            raise InvalidCandidateMaterialBRep(f"Inconsistent material boundary: {path}") from None
        raise UnsafeBoundaryDistanceError(
            f"OCCT could not compute a finite inertia length scale: {path}"
        ) from None


def _common_interior_point(target: Any, candidate: Any, *, scale: float) -> bool:
    """Disprove a Boolean zero only with a point strictly inside both material solids."""
    lower, upper, classifiers = [], [], []
    for shape in (target, candidate):
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, box, False, False)
        if box.IsVoid():
            return False
        xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
        lower.append((xmin, ymin, zmin))
        upper.append((xmax, ymax, zmax))
        solids = TopExp_Explorer(shape, TopAbs_SOLID)
        if not solids.More():
            return False
        classifiers.append(BRepClass3d_SolidClassifier(TopoDS.Solid_s(solids.Current())))
    origin = np.max(lower, axis=0)
    span = np.min(upper, axis=0) - origin
    tolerance = max(scale * 1e-7, 1e-9)
    if np.any(span <= 2 * tolerance):
        return False
    for fraction in itertools.product((0.5, 0.25, 0.75), repeat=3):
        point = gp_Pnt(*(origin + span * fraction))
        for classifier in classifiers:
            classifier.Perform(point, tolerance)
            if classifier.State() != TopAbs_IN:
                break
        else:
            return True
    return False


def _aligned_material_iou(target: Any, candidate: Any, *, scale: float) -> tuple[float, bool]:
    """Return a trustworthy solid Boolean IoU, or raise so the caller can fall back."""

    attempts = (None, max(scale * 1e-7, 1e-9))
    disproved_zero: bool | None = None
    for tolerance in attempts:
        try:
            descriptor = compare_material_rdescriptor(
                target,
                candidate,
                boolean_tolerance=tolerance,
                include_components=False,
            )
            if descriptor.get("boolean_result_valid") is not True:
                continue
            target_volume = _shape_volume(target)
            candidate_volume = _shape_volume(candidate)
            missing_volume = float(descriptor["missing_material"]["volume"])
            if not all(math.isfinite(v) for v in (target_volume, candidate_volume, missing_volume)):
                continue
            epsilon = max(target_volume, candidate_volume) * 1e-9
            if (
                min(target_volume, candidate_volume) <= 0.0
                or missing_volume < -epsilon
                or missing_volume > target_volume + epsilon
            ):
                continue
            common_volume = max(target_volume - missing_volume, 0.0)
            if common_volume > min(target_volume, candidate_volume) + epsilon:
                continue
            if common_volume == 0.0:
                if disproved_zero is None:
                    disproved_zero = _common_interior_point(target, candidate, scale=scale)
                if disproved_zero:
                    continue
            union_volume = target_volume + candidate_volume - common_volume
            if union_volume <= 0.0:
                continue
            return max(0.0, min(1.0, common_volume / union_volume)), True
        except Exception:
            continue
    reason = "; zero contradicted by a common interior point" if disproved_zero else ""
    raise UnsafeBoundaryDistanceError(
        f"OCCT solid IoU failed after both Boolean tolerance attempts{reason}"
    )


def checked_common_volume(
    target: Any, candidate: Any, scale: float
) -> tuple[float, float, float] | None:
    """Return checked intersection and operand volumes from a non-destructive Boolean."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopTools import TopTools_ListOfShape

    left, right = _shape_volume(target), _shape_volume(candidate)
    if not all(math.isfinite(v) and v > 0 for v in (left, right)):
        return None
    for tolerance in (0.0, max(scale * 1e-7, 1e-9)):
        operation = BRepAlgoAPI_Common()
        operands, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
        operands.Append(target)
        tools.Append(candidate)
        operation.SetArguments(operands)
        operation.SetTools(tools)
        operation.SetNonDestructive(True)
        if tolerance:
            operation.SetFuzzyValue(tolerance)
        operation.Build()
        if not operation.IsDone():
            continue
        common = operation.Shape()
        if common.IsNull() or not BRepCheck_Analyzer(common).IsValid():
            continue
        volume = _shape_volume(common)
        if (
            not math.isfinite(volume)
            or not 0 <= volume <= min(left, right) + max(left, right) * 1e-9
        ):
            continue
        if volume == 0 and _common_interior_point(target, candidate, scale=scale):
            continue
        return min(volume, left, right), left, right
    return None


def _direct_common_iou(target: Any, candidate: Any, scale: float) -> float | None:
    common = checked_common_volume(target, candidate, scale)
    if common is None:
        return None
    volume, left, right = common
    return volume / (left + right - volume)


def _ray_iou(
    target: Any, candidate: Any, scale: float, *, direct: bool = False
) -> tuple[float, str]:
    from .geometry_brep_voxel import brep_ray_material_iou

    value = brep_ray_material_iou(
        target, candidate, scale=scale, expected_volume=_shape_volume, direct=direct
    )
    return value, "shared-voxel-grid-brep-rays"


def _material_iou_measurement(target: Any, candidate: Any, *, scale: float) -> tuple[float, str]:
    try:
        iou, valid = _aligned_material_iou(target, candidate, scale=scale)
        if not valid:
            raise UnsafeBoundaryDistanceError("OCCT returned an uncomputed solid IoU")
        return iou, "solid-boolean"
    except UnsafeBoundaryDistanceError as boolean_error:
        # Do not import or initialize the rasterizer on successful Boolean paths.
        from .geometry_voxel import voxel_material_iou

        try:
            return voxel_material_iou(target, candidate, scale=scale), "shared-voxel-grid"
        except (RuntimeError, ValueError) as voxel_error:
            try:
                common = _direct_common_iou(target, candidate, scale)
            except (RuntimeError, ValueError):
                common = None
            if common is not None:
                return common, "solid-boolean-direct-common"
            try:
                return _ray_iou(target, candidate, scale)
            except (RuntimeError, ValueError) as ray_error:
                raise UnsafeMaterialIoUError(
                    f"{boolean_error}; mesh voxel grid: {voxel_error}; B-Rep ray grid: {ray_error}"
                ) from ray_error


def _serialized_transform(matrix: np.ndarray) -> list[list[float]]:
    return [[float(value) for value in row] for row in matrix]


def _unsafe_boundary_registration_metrics(
    target_path: str | Path,
    candidate_path: str | Path,
    *,
    max_surface_samples: int,
    candidate_uniform_scale: float,
    strict_invariants: bool,
    normalization_scale: float,
    sampled_landmarks: bool,
    direct: bool = False,
    voxel_only: bool = False,
    alternate_mixed_samples: bool = False,
    interval_iou: bool = False,
    recover_trim_pool: bool = False,
) -> dict[str, Any]:
    """Fixed sampling, multi-start rigid ICP, and Boolean-first material IoU."""
    del sampled_landmarks  # Retained for the versioned worker argument boundary.
    target_shape = _load_scoring_shape(target_path)
    candidate_shape = _load_scoring_shape(candidate_path)
    if abs(candidate_uniform_scale - 1.0) > 1e-12:
        candidate_shape = _uniform_scale(candidate_shape, candidate_uniform_scale)
    direct_iou, direct_valid = 0.0, False
    if strict_invariants and not (direct or voxel_only or alternate_mixed_samples):
        try:
            direct_iou, direct_valid = _aligned_material_iou(
                target_shape, candidate_shape, scale=normalization_scale
            )
        except UnsafeBoundaryDistanceError:
            pass  # An unsuccessful shortcut cannot veto normal registration.
    directly_equivalent = direct_valid and direct_iou >= 1 - 1e-9
    diagnostics = []
    if directly_equivalent:
        best_matrix = np.eye(4)
        material_iou, iou_method = direct_iou, "solid-boolean"
        statistics = {"chamfer": 0.0, "hd95": 0.0, "hausdorff": 0.0}
        matrices = [best_matrix]
        sample_count = 0
    else:
        sample_count = max_surface_samples
        sampled_unmeshed: list[int] = []
        sampling: dict[str, Any] = {"parametric_only": True} if direct else {}
        if alternate_mixed_samples:
            sampling["mixed_sample_fallback"] = sampled_unmeshed
        if recover_trim_pool:
            sampling["recover_trim_pool"] = True
        target_points = surface_samples(
            target_shape, sample_count, length_scale=normalization_scale, **sampling
        )
        candidate_points = surface_samples(
            candidate_shape, sample_count, length_scale=normalization_scale, **sampling
        )
        if alternate_mixed_samples and not sampled_unmeshed:
            raise UnsafeBoundaryDistanceError("Neither surface needs the mixed sampler")
        matrices = [np.eye(4), *_mass_registration_matrices(target_shape, candidate_shape)]
        # Rank fixed initializations at bounded resolution, then refine the best three.
        stride = max(1, (sample_count + 255) // 256)
        target_small, candidate_small = target_points[::stride], candidate_points[::stride]
        ranked = sorted(
            enumerate(matrices),
            key=lambda item: (
                _sampled_bidirectional_statistics(
                    target_small, _transform_points(candidate_small, item[1])
                )["chamfer"],
                item[0],
            ),
        )
        baseline = ranked[0][1]
        for index, initial in ranked[:ICP_STARTS]:
            refined, diagnostic = rigid_icp(
                candidate_small,
                target_small,
                initial,
                length_scale=normalization_scale,
            )
            matrices.append(refined)
            diagnostics.append({"initialization": index, **diagnostic})
        ranked_final = sorted(
            matrices,
            key=lambda matrix: _sampled_bidirectional_statistics(
                target_points, _transform_points(candidate_points, matrix)
            )["chamfer"],
        )
        # Preserve the unrefined candidate: finite sampling must not displace an
        # exact rigid match. IoU selects between a fixed two-candidate budget.
        measured = []
        final = ranked_final[0]
        alignments = (baseline,) if np.array_equal(baseline, final) else (baseline, final)
        for matrix in alignments:
            aligned = _transform(candidate_shape, matrix[:3, :3], matrix[:3, 3])
            if interval_iou:
                from .geometry_brep_voxel import brep_ray_integral_iou

                iou = brep_ray_integral_iou(
                    target_shape,
                    aligned,
                    scale=normalization_scale,
                    expected_volume=_shape_volume,
                )
                method = "brep-ray-interval-integral"
            elif direct or voxel_only:
                try:
                    iou, method = _ray_iou(target_shape, aligned, normalization_scale, direct=True)
                except (RuntimeError, ValueError) as error:
                    raise UnsafeMaterialIoUError(str(error)) from error
            else:
                iou, method = _material_iou_measurement(
                    target_shape, aligned, scale=normalization_scale
                )
            measured.append((iou, method, matrix))
        material_iou, iou_method, best_matrix = max(
            measured, key=lambda row: (row[0], row[1].startswith("solid-boolean"))
        )
        statistics = _sampled_bidirectional_statistics(
            target_points,
            _transform_points(candidate_points, best_matrix),
        )
        # Boolean-certified equal solids have zero surface error; independent
        # finite surface samples alone would have a nonzero self-distance.
        if iou_method.startswith("solid-boolean") and material_iou >= 1 - 1e-9:
            statistics = {"chamfer": 0.0, "hd95": 0.0, "hausdorff": 0.0}
    return {
        "best_distance": statistics["hausdorff"],
        "chamfer_distance": statistics["chamfer"],
        "hd95_distance": statistics["hd95"],
        "material_iou": material_iou,
        "material_iou_valid": True,
        "material_iou_method": iou_method,
        "directly_equivalent": directly_equivalent,
        "surface_distance_max_samples": sample_count,
        "surface_distance_backend": (
            "seeded-parametric-surface-point-cloud-icp"
            if direct
            else "seeded-mixed-surface-point-cloud-icp"
            if alternate_mixed_samples
            else "seeded-surface-point-cloud-icp"
        ),
        "geometry_metric_version": GEOMETRY_METRIC_VERSION,
        "sampling_seed": SURFACE_SAMPLE_SEED,
        "icp_diagnostics": diagnostics,
        "rigid_registration_candidates": len(matrices),
        "candidate_to_target_transforms_kernel_units": [_serialized_transform(best_matrix)],
    }


def _isolated_boundary_registration_metrics(
    target_path: Path,
    candidate_path: Path,
    *,
    max_surface_samples: int,
    candidate_uniform_scale: float,
    strict_invariants: bool,
    normalization_scale: float,
    sampled_landmarks: bool,
    timeout_seconds: float = 900.0,
) -> dict[str, Any]:
    request = {
        "target_path": str(target_path),
        "candidate_path": str(candidate_path),
        "max_surface_samples": max_surface_samples,
        "candidate_uniform_scale": candidate_uniform_scale,
        "normalization_scale": normalization_scale,
        "strict_invariants": strict_invariants,
        "sampled_landmarks": sampled_landmarks,
    }

    def trim_pool(error, *, direct: bool, interval_iou: bool = False):
        try:
            return measure_fresh(
                {
                    **request,
                    "direct": direct,
                    "interval_iou": interval_iou,
                    "recover_trim_pool": True,
                },
                timeout=min(240.0, timeout_seconds),
            )
        except BoundaryMeasurementError as retry_error:
            if retry_error.stage == "material-iou" and not interval_iou:
                return trim_pool(retry_error, direct=True, interval_iou=True)
            raise UnsafeBoundaryDistanceError(
                f"{error}; bounded trim sampling retry: {retry_error}"
            ) from retry_error
        except BoundaryProcessError as retry_error:
            raise UnsafeBoundaryDistanceError(
                f"{error}; bounded trim sampling retry: {retry_error}"
            ) from retry_error

    def ray_integral(error):
        try:
            return measure_fresh(
                {**request, "direct": True, "interval_iou": True},
                timeout=min(240.0, timeout_seconds),
            )
        except (BoundaryProcessError, BoundaryMeasurementError) as interval_error:
            if (
                isinstance(interval_error, BoundaryMeasurementError)
                and interval_error.stage == "surface-trim"
            ):
                return trim_pool(error, direct=True, interval_iou=True)
            raise UnsafeBoundaryDistanceError(
                f"{error}; B-Rep ray integral: {interval_error}"
            ) from interval_error

    try:
        return measure(request, timeout=min(120.0, timeout_seconds))
    except BoundaryProcessError as native_error:
        try:
            # A second deterministic sequence is useful only for mixed mesh/B-Rep sampling.
            return measure(
                {**request, "alternate_mixed_samples": True}, timeout=min(90.0, timeout_seconds)
            )
        except (BoundaryProcessError, BoundaryMeasurementError):
            pass
        try:
            return measure({**request, "voxel_only": True}, timeout=min(240.0, timeout_seconds))
        except (BoundaryProcessError, BoundaryMeasurementError) as voxel_error:
            try:
                return measure({**request, "direct": True}, timeout=min(420.0, timeout_seconds))
            except (BoundaryProcessError, BoundaryMeasurementError) as direct_error:
                error = UnsafeBoundaryDistanceError(
                    f"{target_path.name} vs {candidate_path.name}: {native_error}; "
                    f"voxel retry: {voxel_error}; direct B-Rep retry: {direct_error}"
                )
                if any(
                    isinstance(failure, BoundaryMeasurementError)
                    and failure.stage == "material-iou"
                    for failure in (voxel_error, direct_error)
                ):
                    return ray_integral(error)
                if (
                    isinstance(direct_error, BoundaryMeasurementError)
                    and direct_error.stage == "surface-trim"
                ):
                    return trim_pool(error, direct=True)
                raise error from direct_error
    except BoundaryMeasurementError as error:
        failure = UnsafeBoundaryDistanceError(
            f"{target_path.name} vs {candidate_path.name}: {error}"
        )
        if error.stage == "material-iou":
            return ray_integral(failure)
        if error.stage == "surface-trim":
            return trim_pool(failure, direct=False)
        raise failure from error


def _relative_error(left: float, right: float) -> float:
    return abs(left - right) / max(abs(left), abs(right), 1e-12)


def _bounds(summary: Mapping[str, Any]) -> tuple[list[float], list[float], float]:
    box = summary.get("bounding_box")
    if not isinstance(box, Mapping):
        raise ValueError("STEP summary has no bounding box")
    minimum, maximum = box.get("min"), box.get("max")
    if not isinstance(minimum, list) or not isinstance(maximum, list):
        raise ValueError("STEP summary bounding box is invalid")
    return (
        [float(value) for value in minimum],
        [float(value) for value in maximum],
        float(box.get("diagonal", 0.0)),
    )


def gauge_invariant_brep_pair_metrics(
    target_path: str | Path,
    candidate_path: str | Path,
    *,
    max_surface_samples: int = 600,
    candidate_uniform_scale: float = 1.0,
) -> dict[str, Any]:
    """Compare B-Reps after one organizer-supplied global scale and rigid registration."""

    uniform_scale = float(candidate_uniform_scale)
    if max_surface_samples < 3:
        raise ValueError("max_surface_samples must be at least three")
    if not math.isfinite(uniform_scale) or uniform_scale <= 0.0:
        raise ValueError("candidate_uniform_scale must be finite and positive")

    target_path = Path(target_path).expanduser().resolve(strict=True)
    candidate_path = Path(candidate_path).expanduser().resolve(strict=True)
    target_summary = inspect_step_rsummary(target_path)
    candidate_summary = inspect_step_rsummary(candidate_path)
    valid = (
        candidate_summary.get("valid") is True and candidate_summary.get("material_body_count") == 1
    )
    if target_summary.get("valid") is not True or target_summary.get("material_body_count") != 1:
        raise ValueError("target STEP is not one valid material B-Rep")
    if not valid:
        return {
            "geometry_measurement_performed": True,
            "valid_brep": False,
            "material_iou_valid": False,
            "material_iou": 0.0,
            "topology_match": False,
            "volume_relative_error": 1e30,
            "area_relative_error": 1e30,
            "bounds_relative_error": 1e30,
            "chamfer_distance_normalized": 1e30,
            "hd95_distance_normalized": 1e30,
            "surface_distance_normalized": 1e30,
            "rigid_registration_candidates": 0,
            "candidate_uniform_scale": uniform_scale,
            "candidate_to_target_transforms_kernel_units": [],
        }
    candidate_shape = _load_scoring_shape(candidate_path)
    if abs(uniform_scale - 1.0) > 1e-12:
        candidate_shape = _uniform_scale(candidate_shape, uniform_scale)
    target_min, target_max, _ = _bounds(target_summary)
    candidate_min, candidate_max, _ = _bounds(candidate_summary)
    target_lengths = sorted(target_max[index] - target_min[index] for index in range(3))
    candidate_lengths = sorted(
        (candidate_max[index] - candidate_min[index]) * uniform_scale for index in range(3)
    )
    scale = max(
        _scoring_length(_load_scoring_shape(target_path), target_path, candidate=False),
        _scoring_length(candidate_shape, candidate_path, candidate=True),
    )
    bounds_error = max(
        abs(left - right) / scale
        for left, right in zip(target_lengths, candidate_lengths, strict=True)
    )
    topology_fields = ("material_body_count", "face_count", "edge_count", "vertex_count")
    topology_match = all(
        target_summary.get(field) == candidate_summary.get(field) for field in topology_fields
    )
    volume_error = _relative_error(
        float(target_summary["volume"]),
        float(candidate_summary["volume"]) * uniform_scale**3,
    )
    area_error = _relative_error(
        float(target_summary["surface_area"]),
        float(candidate_summary["surface_area"]) * uniform_scale**2,
    )
    strict_invariants = all(
        (
            topology_match,
            volume_error <= 1e-6,
            area_error <= 1e-6,
            bounds_error <= 1e-6,
        )
    )
    if not _shape_vertices_are_finite(candidate_shape):
        return {
            "geometry_measurement_performed": True,
            "valid_brep": False,
            "material_iou_valid": False,
            "material_iou": 0.0,
            "topology_match": topology_match,
            "volume_relative_error": volume_error,
            "area_relative_error": area_error,
            "bounds_relative_error": bounds_error,
            "chamfer_distance_normalized": 1e30,
            "hd95_distance_normalized": 1e30,
            "surface_distance_normalized": 1e30,
            "surface_distance_method": "not evaluated: candidate has degenerate vertices",
            "surface_distance_max_samples": 0,
            "rigid_registration_candidates": 0,
            "registration_length_unit": "millimeter",
            "candidate_uniform_scale": uniform_scale,
            "candidate_to_target_transforms_kernel_units": [],
        }
    # An unresolved timeout or worker crash remains an infrastructure error.
    boundary = _isolated_boundary_registration_metrics(
        target_path,
        candidate_path,
        max_surface_samples=max_surface_samples,
        candidate_uniform_scale=uniform_scale,
        strict_invariants=strict_invariants,
        normalization_scale=scale,
        sampled_landmarks=False,
        timeout_seconds=900.0,
    )
    if boundary.get("material_iou_valid") is not True:
        raise UnsafeBoundaryDistanceError("OCCT returned an uncomputed solid IoU")
    best_distance = float(boundary["best_distance"])
    directly_equivalent = bool(boundary["directly_equivalent"])
    direct_samples = int(boundary["surface_distance_max_samples"])
    distance_backend = str(boundary["surface_distance_backend"])
    distance_method = (
        "Boolean-certified coordinate-aligned STEP round-trip equivalence"
        if directly_equivalent
        else "fixed-seed area-weighted surface sampling; principal-inertia starts and rigid ICP"
    )
    return {
        "geometry_measurement_performed": True,
        "valid_brep": True,
        "material_iou_valid": bool(boundary["material_iou_valid"]),
        "material_iou": float(boundary["material_iou"]),
        "material_iou_method": str(boundary["material_iou_method"]),
        "topology_match": topology_match,
        "volume_relative_error": volume_error,
        "area_relative_error": area_error,
        "bounds_relative_error": bounds_error,
        "chamfer_distance_normalized": float(boundary["chamfer_distance"]) / scale,
        "hd95_distance_normalized": float(boundary["hd95_distance"]) / scale,
        "surface_distance_normalized": best_distance / scale,
        "surface_distance_method": distance_method,
        "surface_distance_backend": distance_backend,
        "geometry_metric_version": GEOMETRY_METRIC_VERSION,
        "distance_normalization": "max-central-inertia-length",
        "distance_normalization_scale": scale,
        "sampling_seed": SURFACE_SAMPLE_SEED,
        "icp_diagnostics": boundary["icp_diagnostics"],
        "surface_distance_max_samples": direct_samples,
        "rigid_registration_candidates": int(boundary["rigid_registration_candidates"]),
        "registration_length_unit": "millimeter",
        "candidate_uniform_scale": uniform_scale,
        "candidate_to_target_transforms_kernel_units": boundary[
            "candidate_to_target_transforms_kernel_units"
        ],
    }
