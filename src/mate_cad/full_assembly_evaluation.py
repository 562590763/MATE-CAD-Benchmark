"""Deterministic scoring core for real full-assembly (Full-Assembly) submissions.

The module deliberately separates three trust domains:

* a model submission describes generated B-Rep files and an assembly program;
* private ground truth describes the reference assembly;
* organizer evidence contains CAD-kernel, solver, collision, and trajectory
  measurements bound to the exact submission and ground-truth hashes.

Nothing in the adapter-derived ``assembly.json`` can self-attest physical validity.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

FULL_ASSEMBLY_SUBMISSION_SCHEMA = "mate-cad-full-assembly-assembly-submission-1.1"
FULL_ASSEMBLY_EVIDENCE_SCHEMA = "mate-cad-full-assembly-organizer-evidence-1.3"
FULL_ASSEMBLY_SCORE_SCHEMA = "mate-cad-full-assembly-score-1.6"
FULL_ASSEMBLY_AGGREGATE_SCORE_SCHEMA = "mate-cad-full-assembly-aggregate-score-1.4"
FULL_ASSEMBLY_GEOMETRY_PROFILE = "geometry-assembly"
FULL_ASSEMBLY_STRUCTURED_PROFILE = "structured-full-assembly"
FULL_ASSEMBLY_EVALUATION_PROFILES = frozenset(
    {FULL_ASSEMBLY_GEOMETRY_PROFILE, FULL_ASSEMBLY_STRUCTURED_PROFILE}
)
FULL_ASSEMBLY_QUALITY_SCORE_VERSION = "mate-cad-aqs-reference-volume-and-length-joint-frames"
FULL_ASSEMBLY_GEOMETRY_QUALITY_VERSION = "mate-cad-aqs-reference-volume-and-length"
FULL_ASSEMBLY_QUALITY_DIMENSIONS = (
    "geometry",
    "relation",
    "pose",
    "physical",
    "kinematic",
)
FULL_ASSEMBLY_GEOMETRY_AQS_DIMENSIONS = (
    "geometry",
    "pose",
    "physical",
)
FULL_ASSEMBLY_STRUCTURED_AQS_DIMENSIONS = (
    "geometry",
    "relation",
    "pose",
    "physical",
    "kinematic",
)
FULL_ASSEMBLY_LEGACY_AQS_1_3_DIMENSIONS = (
    "geometry_inventory",
    "hierarchy",
    "relation",
    "pose",
    "collision",
    "physical",
    "kinematic",
)
FULL_ASSEMBLY_DIFFICULTIES = ("small", "medium", "complex")


def full_assembly_quality_version(evaluation_profile: str) -> str:
    if evaluation_profile == FULL_ASSEMBLY_GEOMETRY_PROFILE:
        return FULL_ASSEMBLY_GEOMETRY_QUALITY_VERSION
    if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE:
        return FULL_ASSEMBLY_QUALITY_SCORE_VERSION
    raise ValueError("unknown Full-Assembly evaluation profile")


@dataclass(frozen=True)
class FullAssemblyScoreConfig:
    pose_rotation_degrees: float = 5.0
    pose_translation_normalized: float = 0.01
    axis_rotation_degrees: float = 5.0
    axis_line_distance_normalized: float = 0.01
    geometry_surface_distance_normalized: float = 0.01
    geometry_chamfer_distance_normalized: float = 0.01
    geometry_material_iou: float = 0.95
    constraint_residual_normalized: float = 1e-5
    unintended_penetration_normalized_volume: float = 1e-6
    trajectory_pose_error_normalized: float = 0.01
    loop_closure_error_normalized: float = 1e-5
    quality_floor: float = 0.05

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.quality_floor >= 1.0:
            raise ValueError("quality_floor must be less than one")
        if self.geometry_material_iou > 1.0:
            raise ValueError("geometry_material_iou must not exceed one")


@dataclass(frozen=True)
class FullAssemblyCaseScore:
    schema: str
    case_id: str
    track: str
    evaluation_profile: str
    quality_score_version: str
    submission_sha256: str | None
    attempt_receipt_sha256: str | None
    failure_code: str | None
    failure_owner: str | None
    ground_truth_sha256: str
    protocol_pass: bool
    geometry_inventory_pass: bool
    hierarchy_pass: bool
    collision_pass: bool
    relation_pass: bool
    pose_pass: bool
    physical_pass: bool
    kinematic_pass: bool
    geometry_asr_pass: bool
    strict_asr_pass: bool
    profile_asr_pass: bool
    geometry_aqs: float
    structured_aqs: float | None
    profile_aqs: float
    quality_dimensions: Mapping[str, float | None]
    metrics: Mapping[str, Any]
    occurrence_assignment: Mapping[str, str]
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assembly_generation_succeeded(
    score: FullAssemblyCaseScore | Mapping[str, Any],
) -> bool:
    """Recognize a nonempty, readable, valid final assembly, not GT agreement.

    Existing case measurements are sufficient; no CAD replay is needed.
    Public and Pairwise scores wrap the same underlying assembly score.
    """

    payload = score.to_dict() if isinstance(score, FullAssemblyCaseScore) else score
    for key in ("case_score", "full_assembly_score"):
        if payload.get("failure_code") is not None:
            return False
        if key in payload:
            nested = payload[key]
            if not isinstance(nested, Mapping):
                return False
            payload = nested
    metrics = payload.get("metrics")
    if (
        payload.get("schema") != FULL_ASSEMBLY_SCORE_SCHEMA
        or payload.get("failure_code") is not None
        or payload.get("protocol_pass") is not True
        or not isinstance(metrics, Mapping)
        or metrics.get("all_predicted_parts_valid_brep") is not True
    ):
        return False
    return all(
        isinstance(metrics.get(name), int)
        and not isinstance(metrics[name], bool)
        and metrics[name] > 0
        for name in ("predicted_occurrence_count", "predicted_unique_part_count")
    )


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


def _valid_sha(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _safe_relative(value: Any, *, name: str) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or (path.parts and ":" in path.parts[0]):
        raise ValueError(f"{name} must stay inside the case directory")
    if path.as_posix() != value or "\\" in value:
        raise ValueError(f"{name} must use canonical POSIX separators")
    return path


def _finite(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _nonnegative(value: Any, *, name: str) -> float:
    result = _finite(value, name=name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _bounded_quality(value: Any, *, name: str) -> float:
    result = _finite(value, name=name)
    if result < 0.0 or result > 1.0:
        raise ValueError(f"{name} must be between zero and one")
    return result


def _error_quality(error: Any, tolerance: float, *, name: str) -> float:
    """Map a non-negative error to [0, 1], with quality 0.5 at the strict tolerance."""

    normalized_error = _nonnegative(error, name=name)
    if normalized_error == 0.0:
        return 1.0
    if tolerance == 0.0:
        return 0.0
    return 1.0 / (1.0 + normalized_error / tolerance)


def _quality_component_mean(values: Sequence[float], *, floor: float) -> float:
    """Combine required checks inside one quality dimension.

    Dimension internals remain deliberately bottleneck-sensitive: a relation,
    physical, or kinematic dimension should expose a missing required check
    rather than compensate for it with unrelated successes.
    """

    if not values:
        raise ValueError("at least one quality component is required")
    bounded = [
        _bounded_quality(value, name=f"quality component {index}")
        for index, value in enumerate(values)
    ]
    shifted = [floor + (1.0 - floor) * value for value in bounded]
    harmonic = len(shifted) / sum(1.0 / value for value in shifted)
    return max(0.0, min(1.0, (harmonic - floor) / (1.0 - floor)))


def _legacy_aggregate_aqs(values: Sequence[float], *, floor: float) -> float:
    """Retain the AQS 1.3 shifted geometric mean as a diagnostic."""

    if not values:
        raise ValueError("at least one quality dimension is required")
    bounded = [
        _bounded_quality(value, name=f"quality dimension {index}")
        for index, value in enumerate(values)
    ]
    shifted = [floor + (1.0 - floor) * value for value in bounded]
    geometric = math.prod(shifted) ** (1.0 / len(shifted))
    return max(0.0, min(1.0, (geometric - floor) / (1.0 - floor)))


def _aggregate_aqs(values: Sequence[float], *, floor: float) -> float:
    """Return the transparent equal-weight mean of independent GRPFK terms."""

    del floor  # The argument remains only to keep call sites/config stable.
    if not values:
        raise ValueError("at least one quality dimension is required")
    bounded = [
        _bounded_quality(value, name=f"quality dimension {index}")
        for index, value in enumerate(values)
    ]
    return sum(bounded) / len(bounded)


def _vector(value: Any, size: int, *, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{name} must contain {size} numbers")
    return tuple(_finite(item, name=f"{name}[{index}]") for index, item in enumerate(value))


def _transform(value: Any, *, name: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    origin = _vector(value.get("origin"), 3, name=f"{name}.origin")
    axes = tuple(
        _vector(value.get(field), 3, name=f"{name}.{field}")
        for field in ("x_axis", "y_axis", "z_axis")
    )
    for axis in axes:
        if abs(math.sqrt(sum(item * item for item in axis)) - 1.0) > 1e-6:
            raise ValueError(f"{name} axes must be unit length")
    if any(
        abs(sum(axes[i][k] * axes[j][k] for k in range(3))) > 1e-6
        for i, j in ((0, 1), (0, 2), (1, 2))
    ):
        raise ValueError(f"{name} axes must be orthogonal")
    cross = (
        axes[0][1] * axes[1][2] - axes[0][2] * axes[1][1],
        axes[0][2] * axes[1][0] - axes[0][0] * axes[1][2],
        axes[0][0] * axes[1][1] - axes[0][1] * axes[1][0],
    )
    if sum(cross[index] * axes[2][index] for index in range(3)) < 1.0 - 1e-6:
        raise ValueError(f"{name} must be right-handed")
    return (
        (axes[0][0], axes[1][0], axes[2][0], origin[0]),
        (axes[0][1], axes[1][1], axes[2][1], origin[1]),
        (axes[0][2], axes[1][2], axes[2][2], origin[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


def _scaled_transform(
    value: Any, uniform_scale: float, *, name: str
) -> tuple[tuple[float, ...], ...]:
    """Parse a rigid transform and scale only its length-valued translation."""

    result = [list(row) for row in _transform(value, name=name)]
    for row in range(3):
        result[row][3] *= uniform_scale
    return tuple(tuple(row) for row in result)


def _matmul(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(sum(left[row][k] * right[k][column] for k in range(4)) for column in range(4))
        for row in range(4)
    )


def _inverse_rigid(value: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    rotation_t = tuple(tuple(value[column][row] for column in range(3)) for row in range(3))
    origin = tuple(value[row][3] for row in range(3))
    translated = tuple(-sum(rotation_t[row][k] * origin[k] for k in range(3)) for row in range(3))
    return tuple(
        tuple(rotation_t[row][column] for column in range(3)) + (translated[row],)
        for row in range(3)
    ) + ((0.0, 0.0, 0.0, 1.0),)


def _relative_transform(
    one: Sequence[Sequence[float]], two: Sequence[Sequence[float]]
) -> tuple[tuple[float, ...], ...]:
    return _matmul(_inverse_rigid(one), two)


def _matrix_close(
    one: Sequence[Sequence[float]],
    two: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-7,
) -> bool:
    return all(
        abs(float(one[row][column]) - float(two[row][column])) <= tolerance
        for row in range(4)
        for column in range(4)
    )


def _identity_transform() -> dict[str, list[float]]:
    return {
        "origin": [0.0, 0.0, 0.0],
        "x_axis": [1.0, 0.0, 0.0],
        "y_axis": [0.0, 1.0, 0.0],
        "z_axis": [0.0, 0.0, 1.0],
    }


def _serialize_transform(value: Sequence[Sequence[float]]) -> dict[str, list[float]]:
    return {
        "origin": [float(value[index][3]) for index in range(3)],
        "x_axis": [float(value[index][0]) for index in range(3)],
        "y_axis": [float(value[index][1]) for index in range(3)],
        "z_axis": [float(value[index][2]) for index in range(3)],
    }


def _rotation_error_degrees(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> float:
    relative = tuple(
        tuple(sum(left[k][row] * right[k][column] for k in range(3)) for column in range(3))
        for row in range(3)
    )
    cosine = max(-1.0, min(1.0, (sum(relative[index][index] for index in range(3)) - 1.0) / 2.0))
    return math.degrees(math.acos(cosine))


def _translation_error(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]], scale: float
) -> float:
    return math.sqrt(sum((left[index][3] - right[index][3]) ** 2 for index in range(3))) / scale


def _angle_degrees(one: Sequence[float], two: Sequence[float], *, sign_invariant: bool) -> float:
    dot = sum(left * right for left, right in zip(one, two, strict=True))
    if sign_invariant:
        dot = abs(dot)
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def _identifier_array(
    rows: Any, field: str, *, name: str
) -> tuple[list[Mapping[str, Any]], set[str]]:
    if not isinstance(rows, list):
        raise ValueError(f"{name} must be an array")
    identifiers: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"{name} entries must be objects")
        value = row.get(field)
        if not isinstance(value, str) or not value or value in identifiers:
            raise ValueError(f"{name} has an invalid or duplicate {field}")
        identifiers.add(value)
    return rows, identifiers


def validate_full_assembly_submission_payload(
    payload: Mapping[str, Any], *, expected_case_id: str | None = None
) -> dict[str, Any]:
    """Validate the backend-neutral assembly program without trusting geometry."""

    if payload.get("schema") != FULL_ASSEMBLY_SUBMISSION_SCHEMA:
        raise ValueError("unsupported Full-Assembly submission schema")
    allowed_top_level = {
        "schema",
        "case_id",
        "units",
        "parts",
        "assemblies",
        "occurrences",
        "joints",
        "grounded_occurrence_ids",
        "replay_file",
        "sha256",
    }
    if set(payload) != allowed_top_level:
        raise ValueError("Full-Assembly submission contains missing or unknown top-level fields")
    case_id = payload.get("case_id")
    if (
        not isinstance(case_id, str)
        or not case_id
        or (expected_case_id and case_id != expected_case_id)
    ):
        raise ValueError("Full-Assembly submission case_id mismatch")
    units = payload.get("units")
    if units != {"angle": "radian", "length": "centimeter"}:
        raise ValueError("Full-Assembly submission must use canonical centimeter/radian units")
    parts, part_ids = _identifier_array(payload.get("parts"), "part_id", name="parts")
    assemblies, assembly_ids = _identifier_array(
        payload.get("assemblies"), "assembly_id", name="assemblies"
    )
    occurrences, occurrence_ids = _identifier_array(
        payload.get("occurrences"), "occurrence_id", name="occurrences"
    )
    joints, joint_ids = _identifier_array(payload.get("joints"), "joint_id", name="joints")
    if not part_ids or not assembly_ids or len(occurrence_ids) < 2:
        raise ValueError(
            "Full-Assembly submission must contain parts, a root assembly, "
            "and at least two occurrences"
        )
    geometry_files: set[str] = set()
    for part in parts:
        if set(part) != {"part_id", "geometry_file", "geometry_sha256"}:
            raise ValueError("Full-Assembly part contains missing or unknown fields")
        relative = _safe_relative(part.get("geometry_file"), name="part geometry_file")
        if relative.suffix.casefold() not in {".step", ".stp"}:
            raise ValueError("primary Full-Assembly geometry must be STEP")
        if relative.as_posix() in geometry_files or not _valid_sha(part.get("geometry_sha256")):
            raise ValueError("part geometry paths/hashes must be unique and valid")
        geometry_files.add(relative.as_posix())
    assembly_parents: dict[str, str | None] = {}
    assembly_local: dict[str, tuple[tuple[float, ...], ...]] = {}
    assembly_world: dict[str, tuple[tuple[float, ...], ...]] = {}
    roots: list[str] = []
    for assembly in assemblies:
        if set(assembly) != {
            "assembly_id",
            "parent_assembly_id",
            "local_transform",
            "world_transform",
        }:
            raise ValueError("Full-Assembly assembly node contains missing or unknown fields")
        assembly_id = str(assembly["assembly_id"])
        parent = assembly.get("parent_assembly_id")
        if parent is not None and parent not in assembly_ids:
            raise ValueError("assembly parent does not resolve")
        if parent == assembly_id:
            raise ValueError("assembly cannot parent itself")
        if parent is None:
            roots.append(assembly_id)
        assembly_parents[assembly_id] = parent
        assembly_local[assembly_id] = _transform(
            assembly.get("local_transform"),
            name=f"assemblies.{assembly_id}.local_transform",
        )
        assembly_world[assembly_id] = _transform(
            assembly.get("world_transform"),
            name=f"assemblies.{assembly_id}.world_transform",
        )
    if len(roots) != 1:
        raise ValueError("Full-Assembly assembly hierarchy must contain exactly one root")
    for start in assembly_ids:
        seen: set[str] = set()
        cursor: str | None = start
        while cursor is not None:
            if cursor in seen:
                raise ValueError("assembly hierarchy is cyclic")
            seen.add(cursor)
            cursor = assembly_parents[cursor]
        parent = assembly_parents[start]
        expected = (
            assembly_local[start]
            if parent is None
            else _matmul(assembly_world[parent], assembly_local[start])
        )
        if not _matrix_close(expected, assembly_world[start]):
            raise ValueError("assembly local/world transforms are inconsistent")

    for occurrence in occurrences:
        if set(occurrence) != {
            "occurrence_id",
            "part_id",
            "parent_assembly_id",
            "local_transform",
            "world_transform",
        }:
            raise ValueError("Full-Assembly occurrence contains missing or unknown fields")
        occurrence_id = str(occurrence["occurrence_id"])
        if occurrence.get("part_id") not in part_ids:
            raise ValueError("occurrence references an unknown part")
        parent = occurrence.get("parent_assembly_id")
        if parent not in assembly_ids:
            raise ValueError("occurrence parent assembly does not resolve")
        local = _transform(
            occurrence.get("local_transform"),
            name=f"occurrences.{occurrence_id}.local_transform",
        )
        world = _transform(
            occurrence.get("world_transform"), name=f"occurrences.{occurrence_id}.world_transform"
        )
        if not _matrix_close(_matmul(assembly_world[str(parent)], local), world):
            raise ValueError("occurrence local/world transforms are inconsistent")
    _assembly_descendants(assemblies, occurrences)
    valid_joint_types = {
        "fixed",
        "revolute",
        "prismatic",
        "cylindrical",
        "pin_slot",
        "planar",
        "ball",
    }
    for joint in joints:
        if set(joint) - {
            "joint_id",
            "joint_type",
            "occurrence_one",
            "occurrence_two",
            "connector_one",
            "connector_two",
            "motion",
        }:
            raise ValueError("Full-Assembly joint contains unknown fields")
        if not {
            "joint_id",
            "joint_type",
            "occurrence_one",
            "occurrence_two",
            "connector_one",
            "connector_two",
        } <= set(joint):
            raise ValueError("Full-Assembly joint is missing required fields")
        one, two = joint.get("occurrence_one"), joint.get("occurrence_two")
        if one not in occurrence_ids or two not in occurrence_ids or one == two:
            raise ValueError("joint endpoints must resolve to two occurrences")
        if joint.get("joint_type") not in valid_joint_types:
            raise ValueError("unsupported joint type")
        for field in ("connector_one", "connector_two"):
            connector = joint.get(field)
            if connector is not None:
                _validate_connector(connector, name=f"joints.{joint['joint_id']}.{field}")
    grounded = payload.get("grounded_occurrence_ids")
    if not isinstance(grounded, list) or len(grounded) != len(set(grounded)):
        raise ValueError("grounded_occurrence_ids must be unique")
    if any(item not in occurrence_ids for item in grounded):
        raise ValueError("grounded occurrence does not resolve")
    replay = _safe_relative(payload.get("replay_file"), name="replay_file")
    if replay.suffix.casefold() != ".py":
        raise ValueError("replay_file must be Python source")
    unhashed = dict(payload)
    expected_hash = unhashed.pop("sha256", None)
    if not _valid_sha(expected_hash) or _sha(unhashed) != expected_hash:
        raise ValueError("Full-Assembly submission embedded hash mismatch")
    return dict(payload)


def _validate_connector(value: Any, *, name: str) -> None:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object or null")
    if value.get("entity_type") not in {"face", "edge", "vertex", "axis", "plane", "point"}:
        raise ValueError(f"{name}.entity_type is invalid")
    if "entity_index" in value and value["entity_index"] is not None:
        index = value["entity_index"]
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"{name}.entity_index must be non-negative")
    if value.get("axis") is not None:
        axis = _vector(value["axis"], 3, name=f"{name}.axis")
        if abs(math.sqrt(sum(item * item for item in axis)) - 1.0) > 1e-6:
            raise ValueError(f"{name}.axis must be unit length")
    if value.get("origin") is not None:
        _vector(value["origin"], 3, name=f"{name}.origin")
    if value.get("reference_axis") is not None:
        reference = _vector(value["reference_axis"], 3, name=f"{name}.reference_axis")
        if abs(math.sqrt(sum(item * item for item in reference)) - 1.0) > 1e-6:
            raise ValueError(f"{name}.reference_axis must be unit length")


def validate_full_assembly_case_submission(
    case_dir: str | Path,
    *,
    expected_case_id: str,
    track: str,
    evaluation_profile: str = FULL_ASSEMBLY_STRUCTURED_PROFILE,
    supplied_geometry_hashes: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate files, content binding, and optional Given-STEP byte preservation."""

    if track not in {"full-assembly", "given-parts"}:
        raise ValueError("unknown Full-Assembly track")
    if evaluation_profile not in FULL_ASSEMBLY_EVALUATION_PROFILES:
        raise ValueError("unknown Full-Assembly evaluation profile")
    root = Path(case_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Full-Assembly case submission must be a directory")
    assembly_path = root / "assembly.json"
    try:
        payload = json.loads(assembly_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read assembly.json: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("assembly.json must contain an object")
    validated = validate_full_assembly_submission_payload(
        payload, expected_case_id=expected_case_id
    )
    expected_files = {"assembly.json", str(validated["replay_file"])}
    observed_hashes: list[str] = []
    hash_by_part: dict[str, str] = {}
    for part in validated["parts"]:
        relative = _safe_relative(part["geometry_file"], name="part geometry_file")
        geometry_path = root.joinpath(*relative.parts).resolve(strict=True)
        try:
            geometry_path.relative_to(root)
        except ValueError as error:
            raise ValueError("geometry path escapes submission") from error
        if not geometry_path.is_file():
            raise ValueError("part geometry path is not a file")
        digest = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
        if digest != part["geometry_sha256"]:
            raise ValueError("part geometry SHA-256 mismatch")
        observed_hashes.append(digest)
        hash_by_part[str(part["part_id"])] = digest
        expected_files.add(relative.as_posix())
    replay_path = root.joinpath(*_safe_relative(validated["replay_file"], name="replay_file").parts)
    if not replay_path.is_file():
        raise ValueError("replay file is missing")
    actual_files = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if actual_files != expected_files:
        raise ValueError("Full-Assembly case submission contains missing or untracked files")
    supplied_in_order = [str(value).casefold() for value in supplied_geometry_hashes]
    if any(not _valid_sha(value) for value in supplied_in_order):
        raise ValueError("supplied STEP geometry hash is not a SHA-256 digest")
    supplied = sorted(supplied_in_order)
    output_occurrences = sorted(
        (
            {
                "occurrence_id": str(occurrence["occurrence_id"]),
                "part_id": str(occurrence["part_id"]),
                "geometry_sha256": hash_by_part[str(occurrence["part_id"])],
            }
            for occurrence in validated["occurrences"]
        ),
        key=lambda item: item["occurrence_id"],
    )
    occurrence_hashes = sorted(item["geometry_sha256"] for item in output_occurrences)
    given_parts_provenance: dict[str, Any] | None = None
    if track == "given-parts":
        if not supplied_in_order:
            raise ValueError("Given-STEP validation requires supplied STEP occurrences")
        if occurrence_hashes != supplied:
            raise ValueError("Given-STEP submission did not preserve the supplied STEP bytes")
        output_by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
        for occurrence in output_occurrences:
            output_by_hash[occurrence["geometry_sha256"]].append(occurrence)
        consumed_by_hash: Counter[str] = Counter()
        bindings: list[dict[str, str]] = []
        for index, digest in enumerate(supplied_in_order, 1):
            offset = consumed_by_hash[digest]
            output = output_by_hash[digest][offset]
            consumed_by_hash[digest] += 1
            bindings.append(
                {
                    "asset_role": f"input-{index:05d}",
                    "asset_sha256": digest,
                    "output_occurrence_id": output["occurrence_id"],
                    "output_part_id": output["part_id"],
                }
            )
        given_parts_provenance = {
            "method": "exact-step-byte-occurrence-multiset",
            "verified": True,
            "supplied_occurrence_count": len(supplied_in_order),
            "output_occurrence_count": len(output_occurrences),
            "bindings": bindings,
        }
    return {
        "case_id": expected_case_id,
        "track": track,
        "evaluation_profile": evaluation_profile,
        "part_count": len(validated["parts"]),
        "occurrence_count": len(validated["occurrences"]),
        "joint_count": len(validated["joints"]),
        "submission_sha256": validated["sha256"],
        "geometry_hashes": sorted(observed_hashes),
        "occurrence_geometry_hashes": occurrence_hashes,
        "given_parts_provenance": given_parts_provenance,
    }


def _evidence(
    payload: Mapping[str, Any],
    submission: Mapping[str, Any],
    truth: Mapping[str, Any],
    *,
    track: str,
    evaluation_profile: str,
) -> dict[str, Any]:
    if payload.get("schema") != FULL_ASSEMBLY_EVIDENCE_SCHEMA:
        raise ValueError("unsupported organizer evidence schema")
    for field, expected in (
        ("case_id", submission.get("case_id")),
        ("submission_sha256", submission.get("sha256")),
        ("ground_truth_sha256", truth.get("sha256")),
    ):
        if payload.get(field) != expected:
            raise ValueError(f"organizer evidence {field} binding mismatch")
    observed_profile = payload.get("evaluation_profile", FULL_ASSEMBLY_STRUCTURED_PROFILE)
    if observed_profile != evaluation_profile:
        raise ValueError("organizer evidence evaluation-profile binding mismatch")
    scale_alignment = payload.get("scale_alignment")
    if not isinstance(scale_alignment, Mapping):
        raise ValueError("organizer evidence scale_alignment must be an object")
    scale_policy = scale_alignment.get("policy")
    uniform_scale = _finite(
        scale_alignment.get("candidate_to_truth"), name="candidate-to-truth scale"
    )
    if uniform_scale <= 0.0:
        raise ValueError("candidate-to-truth scale must be positive")
    allowed_policies = (
        {"identity-given-step"}
        if track == "given-parts"
        else {"uniform-global-material-volume", "identity-unavailable"}
    )
    if scale_policy not in allowed_policies:
        raise ValueError("organizer evidence scale policy does not match the task")
    if track == "given-parts" and abs(uniform_scale - 1.0) > 1e-12:
        raise ValueError("Given-STEP evidence must preserve the supplied global scale")
    unhashed = dict(payload)
    expected_hash = unhashed.pop("sha256", None)
    if not _valid_sha(expected_hash) or _sha(unhashed) != expected_hash:
        raise ValueError("organizer evidence embedded hash mismatch")
    return dict(payload)


def _hungarian(cost: Sequence[Sequence[float]]) -> list[int]:
    """Return row-to-column minimum-cost assignment; deterministic O(n^3)."""

    rows = len(cost)
    columns = len(cost[0]) if rows else 0
    size = max(rows, columns)
    if size == 0:
        return []
    finite = [value for row in cost for value in row if math.isfinite(value)]
    pad = max(finite, default=1.0) + 1_000_000.0
    matrix = [
        [float(cost[i][j]) if i < rows and j < columns else pad for j in range(size)]
        for i in range(size)
    ]
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        p[0] = i
        minimum = [math.inf] * (size + 1)
        used = [False] * (size + 1)
        column0 = 0
        while True:
            used[column0] = True
            row0 = p[column0]
            delta = math.inf
            column1 = 0
            for column in range(1, size + 1):
                if used[column]:
                    continue
                current = matrix[row0 - 1][column - 1] - u[row0] - v[column]
                if current < minimum[column]:
                    minimum[column] = current
                    way[column] = column0
                if minimum[column] < delta:
                    delta = minimum[column]
                    column1 = column
            for column in range(size + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    minimum[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break
    result = [-1] * rows
    for column in range(1, size + 1):
        if 0 < p[column] <= rows and column <= columns:
            result[p[column] - 1] = column - 1
    return result


def _f1(true_positive: int, predicted: int, truth: int) -> tuple[float, float, float]:
    precision = true_positive / predicted if predicted else (1.0 if truth == 0 else 0.0)
    recall = true_positive / truth if truth else (1.0 if predicted == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def canonical_truth_structure(truth: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Map Fusion component occurrences to an explicit assembly/part tree.

    A single-body leaf component is represented directly as a part occurrence.
    Components containing children or multiple bodies become assembly nodes, so
    subassemblies and multi-body components are preserved without inventing a
    part-to-part parent relationship.
    """

    source_nodes = {
        str(row["occurrence_id"]): row
        for row in truth.get("occurrences", [])
        if isinstance(row, Mapping)
    }
    parent_by_source = {
        str(edge["child"]): str(edge["parent"])
        for edge in truth.get("hierarchy_edges", [])
        if isinstance(edge, Mapping)
    }
    children_by_source: dict[str, list[str]] = defaultdict(list)
    for child, parent in parent_by_source.items():
        children_by_source[parent].append(child)
    instances_by_source: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for instance in truth.get("instances", []):
        if isinstance(instance, Mapping):
            instances_by_source[str(instance["occurrence_id"])].append(instance)
    containers = {
        source_id
        for source_id in source_nodes
        if children_by_source.get(source_id) or len(instances_by_source.get(source_id, ())) != 1
    }
    identity = _identity_transform()
    assemblies: list[dict[str, Any]] = [
        {
            "assembly_id": "root",
            "parent_assembly_id": None,
            "local_transform": identity,
            "world_transform": identity,
        }
    ]
    for source_id, node in source_nodes.items():
        if source_id not in containers:
            continue
        parent = parent_by_source.get(source_id, "root")
        if parent != "root" and parent not in containers:
            raise ValueError("truth assembly hierarchy has a non-container parent")
        assemblies.append(
            {
                "assembly_id": source_id,
                "parent_assembly_id": parent,
                "local_transform": node["local_transform"],
                "world_transform": node["world_transform"],
            }
        )
    assembly_world = {
        str(row["assembly_id"]): _transform(
            row["world_transform"], name=f"truth assemblies.{row['assembly_id']}"
        )
        for row in assemblies
    }
    occurrences: list[dict[str, Any]] = []
    for instance in truth.get("instances", []):
        if not isinstance(instance, Mapping):
            continue
        source_id = str(instance["occurrence_id"])
        if source_id == "root" or source_id in containers:
            parent_assembly = source_id
        else:
            parent_assembly = parent_by_source.get(source_id, "root")
        parent_world = assembly_world[parent_assembly]
        world = _transform(
            instance["world_transform"], name=f"truth instances.{instance['instance_id']}"
        )
        local = _matmul(_inverse_rigid(parent_world), world)
        occurrences.append(
            {
                "occurrence_id": str(instance["instance_id"]),
                "part_id": str(instance["part_id"]),
                "parent_assembly_id": parent_assembly,
                "local_transform": _serialize_transform(local),
                "world_transform": instance["world_transform"],
                "grounded": bool(instance.get("grounded", False)),
            }
        )
    return {"assemblies": assemblies, "occurrences": occurrences}


def _assembly_descendants(
    assemblies: Sequence[Mapping[str, Any]], occurrences: Sequence[Mapping[str, Any]]
) -> tuple[str, dict[str, frozenset[str]], dict[str, tuple[int, ...]]]:
    parents = {str(row["assembly_id"]): row.get("parent_assembly_id") for row in assemblies}
    roots = [assembly_id for assembly_id, parent in parents.items() if parent is None]
    if len(roots) != 1:
        raise ValueError("assembly hierarchy must contain exactly one root")
    assembly_children: dict[str, list[str]] = defaultdict(list)
    direct_occurrences: dict[str, list[str]] = defaultdict(list)
    for assembly_id, parent in parents.items():
        if parent is not None:
            assembly_children[str(parent)].append(assembly_id)
    for occurrence in occurrences:
        direct_occurrences[str(occurrence["parent_assembly_id"])].append(
            str(occurrence["occurrence_id"])
        )
    descendants: dict[str, frozenset[str]] = {}

    def visit(assembly_id: str) -> frozenset[str]:
        if assembly_id in descendants:
            return descendants[assembly_id]
        values = set(direct_occurrences[assembly_id])
        for child in assembly_children[assembly_id]:
            values.update(visit(child))
        descendants[assembly_id] = frozenset(values)
        return descendants[assembly_id]

    visit(roots[0])
    if set(descendants) != set(parents):
        raise ValueError("assembly hierarchy is disconnected")
    ancestry_sizes: dict[str, list[int]] = defaultdict(list)
    for assembly_id, members in descendants.items():
        if assembly_id == roots[0]:
            continue
        for occurrence_id in members:
            ancestry_sizes[occurrence_id].append(len(members))
    return (
        roots[0],
        descendants,
        {key: tuple(sorted(value)) for key, value in ancestry_sizes.items()},
    )


def _node_signatures(
    occurrence_ids: Sequence[str],
    joints: Sequence[Mapping[str, Any]],
    _ancestry_sizes: Mapping[str, tuple[int, ...]],
) -> dict[str, tuple[Any, ...]]:
    joint_types: dict[str, list[str]] = defaultdict(list)
    for joint in joints:
        kind = str(joint.get("joint_type", joint.get("motion", {}).get("joint_type", "")))
        joint_types[str(joint.get("occurrence_one", joint.get("instance_one")))].append(kind)
        joint_types[str(joint.get("occurrence_two", joint.get("instance_two")))].append(kind)
    return {
        occurrence_id: (tuple(sorted(joint_types[occurrence_id])),)
        for occurrence_id in occurrence_ids
    }


def _geometry_pair_table(evidence: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    rows = evidence.get("geometry_pairs")
    if not isinstance(rows, list):
        raise ValueError("organizer evidence geometry_pairs must be an array")
    result: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("geometry pair evidence must be an object")
        key = (str(row.get("predicted_part_id", "")), str(row.get("truth_part_id", "")))
        if not all(key) or key in result:
            raise ValueError("geometry pair evidence keys must be unique")
        for field in (
            "geometry_measurement_performed",
            "valid_brep",
            "material_iou_valid",
            "exact_sha256",
            "topology_match",
        ):
            if not isinstance(row.get(field), bool):
                raise ValueError(f"geometry pair {field} must be boolean")
        for field in (
            "volume_relative_error",
            "area_relative_error",
            "bounds_relative_error",
            "material_iou",
            "chamfer_distance_normalized",
            "hd95_distance_normalized",
            "surface_distance_normalized",
        ):
            _nonnegative(row.get(field), name=field)
        if float(row["material_iou"]) > 1.0:
            raise ValueError("geometry pair material_iou must not exceed one")
        result[key] = row
    return result


def _geometry_pair_pass(
    row: Mapping[str, Any], config: FullAssemblyScoreConfig, *, exact: bool
) -> bool:
    if row.get("valid_brep") is not True or row.get("material_iou_valid") is not True:
        return False
    if exact:
        return row.get("exact_sha256") is True
    return (
        _nonnegative(row.get("material_iou"), name="material_iou") >= config.geometry_material_iou
        and _nonnegative(
            row.get("chamfer_distance_normalized"),
            name="chamfer_distance_normalized",
        )
        <= config.geometry_chamfer_distance_normalized
        and _nonnegative(
            row.get("surface_distance_normalized"),
            name="surface_distance_normalized",
        )
        <= config.geometry_surface_distance_normalized
    )


def _geometry_pair_matchable(row: Mapping[str, Any]) -> bool:
    """Accept measurable pairs for correspondence even when their strict geometry fails."""

    if row.get("valid_brep") is not True or row.get("material_iou_valid") is not True:
        return False
    for field in (
        "volume_relative_error",
        "area_relative_error",
        "bounds_relative_error",
        "material_iou",
        "chamfer_distance_normalized",
        "hd95_distance_normalized",
        "surface_distance_normalized",
    ):
        _nonnegative(row.get(field), name=field)
    return True


def _geometry_pair_quality(row: Mapping[str, Any], config: FullAssemblyScoreConfig) -> float:
    if not _geometry_pair_matchable(row):
        return 0.0
    return _bounded_quality(row.get("material_iou"), name="material_iou")


def _volume_weighted_part_iou(
    matched_iou: Mapping[str, float],
    assignment: Mapping[str, str],
    predicted_by_id: Mapping[str, Mapping[str, Any]],
    truth_by_id: Mapping[str, Mapping[str, Any]],
    part_volumes: Any,
    uniform_scale: float,
) -> float:
    if not isinstance(part_volumes, Mapping):
        raise ValueError("organizer evidence must provide per-part material volumes")

    def occurrences(side, rows, *, allow_invalid=False):
        volumes = part_volumes.get(side)
        if not isinstance(volumes, Mapping):
            raise ValueError(f"organizer evidence {side} material volumes must be an object")
        result = {}
        for occurrence_id, occurrence in rows.items():
            part_id = str(occurrence["part_id"])
            if part_id not in volumes:
                raise ValueError(f"organizer evidence lacks {side} volume for {part_id}")
            volume = volumes[part_id]
            if volume is None and allow_invalid:
                result[occurrence_id] = None
                continue
            volume = _nonnegative(volume, name=f"{side} part material volume")
            if volume == 0.0:
                raise ValueError(f"{side} part material volume must be positive")
            result[occurrence_id] = volume
        return result

    reference = occurrences("truth", truth_by_id)
    predicted = occurrences("predicted", predicted_by_id, allow_invalid=True)
    extras = [volume for key, volume in predicted.items() if key not in assignment]
    if any(volume is None for volume in extras):
        # Matched parts use reference volumes; only extras need a generated volume.
        return 0.0
    total = math.fsum(reference.values())
    if total <= 0.0:
        return 0.0 if predicted else 1.0
    overlap = math.fsum(
        reference[truth_id] / total * matched_iou[key] for key, truth_id in assignment.items()
    )
    scaled_extra = math.fsum(extras) * uniform_scale**3 / total
    # The exact value is bounded by one; the normalized weights can round above it.
    return min(1.0, overlap / (1.0 + scaled_extra))


def _joint_type(joint: Mapping[str, Any]) -> str:
    if "joint_type" in joint:
        return str(joint["joint_type"])
    motion = joint.get("motion")
    return str(motion.get("joint_type", "")) if isinstance(motion, Mapping) else ""


def _source_limit(motion: Mapping[str, Any], prefix: str) -> tuple[float, float] | None:
    value = motion.get(f"{prefix}_limits")
    if not isinstance(value, Mapping):
        return None
    if (
        value.get("is_minimum_value_enabled") is not True
        or value.get("is_maximum_value_enabled") is not True
    ):
        return None
    lower, upper = value.get("minimum_value"), value.get("maximum_value")
    if not isinstance(lower, (int, float)) or not isinstance(upper, (int, float)):
        return None
    return float(lower), float(upper)


def _truth_limits(joint: Mapping[str, Any]) -> tuple[tuple[float, float], ...] | None:
    motion = joint.get("motion")
    if not isinstance(motion, Mapping):
        return None
    prefixes = {
        "fixed": (),
        "revolute": ("rotation",),
        "prismatic": ("slide",),
        "cylindrical": ("slide", "rotation"),
        "pin_slot": ("slide", "rotation"),
        "planar": ("primary_slide", "secondary_slide", "rotation"),
        "ball": ("roll", "pitch", "yaw"),
    }.get(_joint_type(joint))
    if prefixes is None or not prefixes:
        return ()
    result = tuple(_source_limit(motion, prefix) for prefix in prefixes)
    return tuple(value for value in result if value is not None) if all(result) else None


def _predicted_limits(joint: Mapping[str, Any]) -> tuple[tuple[float, float], ...] | None:
    motion = joint.get("motion")
    if not isinstance(motion, Mapping):
        return None
    raw = motion.get("coordinate_limits")
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError("predicted motion coordinate_limits must be an array")
    result = []
    for value in raw:
        if not isinstance(value, Mapping):
            raise ValueError("predicted coordinate limit must be an object")
        lower = _finite(value.get("lower"), name="predicted coordinate lower limit")
        upper = _finite(value.get("upper"), name="predicted coordinate upper limit")
        if lower > upper:
            raise ValueError("predicted coordinate limit is reversed")
        result.append((lower, upper))
    return tuple(result)


def _scale_predicted_limits(
    joint: Mapping[str, Any],
    limits: tuple[tuple[float, float], ...] | None,
    uniform_scale: float,
) -> tuple[tuple[float, float], ...] | None:
    """Scale translational DOF limits while leaving angular limits unchanged."""

    if limits is None or uniform_scale == 1.0:
        return limits
    linear_indices = {
        "prismatic": frozenset({0}),
        "cylindrical": frozenset({0}),
        "pin_slot": frozenset({0}),
        "planar": frozenset({0, 1}),
    }.get(_joint_type(joint), frozenset())
    return tuple(
        (
            (lower * uniform_scale, upper * uniform_scale)
            if index in linear_indices
            else (lower, upper)
        )
        for index, (lower, upper) in enumerate(limits)
    )


def _connector_metrics(
    predicted: Any, truth: Any, scale: float, *, exact_entity: bool
) -> tuple[bool, float | None, float | None]:
    if truth is None:
        return predicted is None, None, None
    if predicted is None or not isinstance(predicted, Mapping) or not isinstance(truth, Mapping):
        return False, None, None
    if "entity_one" in truth or "entity_two" in truth:
        entity = truth.get("entity_one") or truth.get("entity_two")
        if not isinstance(entity, Mapping):
            return predicted is None, None, None
        truth = {
            "entity_type": entity.get("entity_type"),
            "entity_index": entity.get("index"),
            "axis": truth.get("primary_axis_vector"),
            "origin": truth.get("origin", entity.get("point_on_entity")),
            "equivalent_entities": truth.get("equivalent_entities"),
        }
    accepted = truth.get("equivalent_entities")
    if not isinstance(accepted, list):
        accepted = [
            {
                "entity_type": truth.get("entity_type"),
                "entity_index": truth.get("entity_index", truth.get("index")),
            }
        ]

    def normalized_entity_type(value: Any) -> str:
        return str(value or "").casefold().removeprefix("brep")

    if exact_entity:
        entity_key = (
            normalized_entity_type(predicted.get("entity_type")),
            predicted.get("entity_index"),
        )
        entity_match = any(
            entity_key
            == (
                normalized_entity_type(item.get("entity_type")),
                item.get("entity_index", item.get("index")),
            )
            for item in accepted
            if isinstance(item, Mapping)
        )
    else:
        # Generated B-Reps do not have stable face/edge numbering.  The entity
        # family plus the world-space locus below is the deterministic
        # correspondence; GivenParts retains exact index matching.
        entity_match = any(
            normalized_entity_type(predicted.get("entity_type"))
            == normalized_entity_type(item.get("entity_type"))
            for item in accepted
            if isinstance(item, Mapping)
        )
    angle = None
    distance = None
    if predicted.get("axis") is not None and truth.get("axis") is not None:
        angle = _angle_degrees(
            _vector(predicted["axis"], 3, name="predicted connector axis"),
            _vector(truth["axis"], 3, name="truth connector axis"),
            sign_invariant=True,
        )
    if predicted.get("origin") is not None and truth.get("origin") is not None:
        one = _vector(predicted["origin"], 3, name="predicted connector origin")
        two = _vector(truth["origin"], 3, name="truth connector origin")
        distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(one, two, strict=True))) / scale
    return entity_match, angle, distance


def _symmetry_matrices(pair: Mapping[str, Any]) -> tuple[tuple[tuple[float, ...], ...], ...]:
    identity = (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )
    raw = pair.get("truth_rotation_symmetries", [])
    if not isinstance(raw, list):
        raise ValueError("truth_rotation_symmetries must be an array")
    result = [identity]
    for symmetry_index, symmetry in enumerate(raw):
        if not isinstance(symmetry, list) or len(symmetry) != 3:
            raise ValueError("each truth rotation symmetry must be a 3x3 matrix")
        rows = tuple(
            _vector(row, 3, name=f"truth_rotation_symmetries[{symmetry_index}]") for row in symmetry
        )
        for row in rows:
            if abs(math.sqrt(sum(value * value for value in row)) - 1.0) > 1e-6:
                raise ValueError("truth rotation symmetry rows must be unit length")
        if any(
            abs(sum(rows[i][k] * rows[j][k] for k in range(3))) > 1e-6
            for i, j in ((0, 1), (0, 2), (1, 2))
        ):
            raise ValueError("truth rotation symmetry must be orthogonal")
        determinant = (
            rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
            - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
            + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0])
        )
        if abs(determinant - 1.0) > 1e-6:
            raise ValueError("truth rotation symmetry must be right-handed")
        matrix = tuple(tuple(row) + (0.0,) for row in rows) + ((0.0, 0.0, 0.0, 1.0),)
        if matrix not in result:
            result.append(matrix)
    return tuple(result)


def _matrix_transform(value: Any, *, name: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{name} must be a 4x4 matrix")
    rows = tuple(_vector(row, 4, name=f"{name}[{index}]") for index, row in enumerate(value))
    if any(abs(rows[3][index] - expected) > 1e-8 for index, expected in enumerate((0, 0, 0, 1))):
        raise ValueError(f"{name} must be a rigid homogeneous transform")
    serialized = {
        "origin": [rows[index][3] for index in range(3)],
        "x_axis": [rows[index][0] for index in range(3)],
        "y_axis": [rows[index][1] for index in range(3)],
        "z_axis": [rows[index][2] for index in range(3)],
    }
    return _transform(serialized, name=name)


def _pair_gauge_matrices(
    pair: Mapping[str, Any],
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    raw = pair.get("candidate_to_truth_transforms")
    registrations = (
        tuple(
            _matrix_transform(value, name=f"candidate_to_truth_transforms[{index}]")
            for index, value in enumerate(raw)
        )
        if isinstance(raw, list) and raw
        else (_symmetry_matrices({})[0],)
    )
    result = []
    for symmetry in _symmetry_matrices(pair):
        for registration in registrations:
            combined = _matmul(symmetry, registration)
            if combined not in result:
                result.append(combined)
    return tuple(result)


def _connector_to_world(
    connector: Any,
    world: Sequence[Sequence[float]],
    *,
    local_length_scale: float = 1.0,
) -> Any:
    if not isinstance(connector, Mapping):
        return connector
    result = dict(connector)
    if connector.get("origin") is not None:
        origin = _vector(connector["origin"], 3, name="connector origin")
        result["origin"] = [
            sum(world[row][column] * origin[column] * local_length_scale for column in range(3))
            + world[row][3]
            for row in range(3)
        ]
    for field in ("axis", "reference_axis"):
        if connector.get(field) is not None:
            axis = _vector(connector[field], 3, name=f"connector {field}")
            result[field] = [
                sum(world[row][column] * axis[column] for column in range(3)) for row in range(3)
            ]
    return result


def _dot(one: Sequence[float], two: Sequence[float]) -> float:
    return sum(left * right for left, right in zip(one, two, strict=True))


def _cross(one: Sequence[float], two: Sequence[float]) -> tuple[float, float, float]:
    return (
        one[1] * two[2] - one[2] * two[1],
        one[2] * two[0] - one[0] * two[2],
        one[0] * two[1] - one[1] * two[0],
    )


def _unit(value: Sequence[float], *, name: str) -> tuple[float, ...]:
    length = math.sqrt(_dot(value, value))
    if length <= 1e-12:
        raise ValueError(f"{name} must be non-zero")
    return tuple(component / length for component in value)


def _motion_basis(
    kind: str,
    connector: Mapping[str, Any],
    assembly_diagonal: float,
) -> tuple[tuple[float, ...], ...]:
    """Return an orthonormal 6-D instantaneous-motion basis for one joint frame.

    Translation occupies the first three coordinates and rotation the last
    three.  Rotational twists include the axis locus, so two parallel but
    displaced revolute axes are not treated as the same motion.
    """

    origin = tuple(
        value / assembly_diagonal
        for value in _vector(connector.get("origin", [0.0, 0.0, 0.0]), 3, name="connector origin")
    )
    z_axis = _unit(
        _vector(connector.get("axis", [0.0, 0.0, 1.0]), 3, name="connector axis"),
        name="connector axis",
    )
    raw_reference = connector.get("reference_axis")
    if raw_reference is None:
        raw_reference = [1.0, 0.0, 0.0] if abs(z_axis[0]) < 0.9 else [0.0, 1.0, 0.0]
    reference = _vector(raw_reference, 3, name="connector reference axis")
    projected = tuple(
        reference[index] - _dot(reference, z_axis) * z_axis[index] for index in range(3)
    )
    if math.sqrt(_dot(projected, projected)) <= 1e-12:
        fallback = (1.0, 0.0, 0.0) if abs(z_axis[0]) < 0.9 else (0.0, 1.0, 0.0)
        projected = tuple(
            fallback[index] - _dot(fallback, z_axis) * z_axis[index] for index in range(3)
        )
    x_axis = _unit(projected, name="connector transverse reference axis")
    y_axis = _unit(_cross(z_axis, x_axis), name="connector transverse axis")

    def translation(direction: Sequence[float]) -> tuple[float, ...]:
        return tuple(direction) + (0.0, 0.0, 0.0)

    def rotation(direction: Sequence[float]) -> tuple[float, ...]:
        linear = _cross(origin, direction)
        return tuple(linear) + tuple(direction)

    raw_bases = {
        "fixed": (),
        "revolute": (rotation(z_axis),),
        "prismatic": (translation(z_axis),),
        "cylindrical": (translation(z_axis), rotation(z_axis)),
        "pin_slot": (translation(x_axis), rotation(z_axis)),
        "planar": (translation(x_axis), translation(y_axis), rotation(z_axis)),
        "ball": (rotation(x_axis), rotation(y_axis), rotation(z_axis)),
    }.get(kind)
    if raw_bases is None:
        raw_bases = tuple(
            tuple(1.0 if index == coordinate else 0.0 for index in range(6))
            for coordinate in range(6)
        )

    orthonormal: list[tuple[float, ...]] = []
    for raw in raw_bases:
        vector = [float(value) for value in raw]
        for basis in orthonormal:
            coefficient = _dot(vector, basis)
            vector = [value - coefficient * basis[index] for index, value in enumerate(vector)]
        length = math.sqrt(_dot(vector, vector))
        if length > 1e-10:
            orthonormal.append(tuple(value / length for value in vector))
    return tuple(orthonormal)


def _motion_subspace_error(
    predicted: Sequence[Sequence[float]],
    truth: Sequence[Sequence[float]],
) -> float:
    """Normalized Frobenius distance between two motion-space projectors."""

    rank_sum = len(predicted) + len(truth)
    if rank_sum == 0:
        return 0.0
    overlap = sum(_dot(one, two) ** 2 for one in predicted for two in truth)
    distance_squared = max(0.0, rank_sum - 2.0 * overlap)
    return min(1.0, math.sqrt(distance_squared / rank_sum))


def _coordinate_kinds(kind: str) -> tuple[str, ...]:
    return {
        "fixed": (),
        "revolute": ("angular",),
        "prismatic": ("linear",),
        "cylindrical": ("linear", "angular"),
        "pin_slot": ("linear", "angular"),
        "planar": ("linear", "linear", "angular"),
        "ball": ("angular", "angular", "angular"),
    }.get(kind, ("linear", "linear", "linear", "angular", "angular", "angular"))


def _continuous_joint_limit_error(
    predicted: Mapping[str, Any],
    truth: Mapping[str, Any],
    *,
    uniform_scale: float,
    assembly_diagonal: float,
    same_direction: bool,
) -> float | None:
    truth_ranges = _truth_limits(truth)
    if truth_ranges is None or not truth_ranges:
        return None
    predicted_ranges = _scale_predicted_limits(
        predicted, _predicted_limits(predicted), uniform_scale
    )
    if predicted_ranges is None or len(predicted_ranges) != len(truth_ranges):
        return 1.0
    if not same_direction:
        predicted_ranges = tuple((-upper, -lower) for lower, upper in predicted_ranges)
    kinds = _coordinate_kinds(_joint_type(truth))
    errors = []
    for index, (predicted_range, truth_range) in enumerate(
        zip(predicted_ranges, truth_ranges, strict=True)
    ):
        natural_scale = assembly_diagonal if kinds[index] == "linear" else math.pi
        errors.extend(
            min(1.0, abs(predicted_value - truth_value) / natural_scale)
            for predicted_value, truth_value in zip(predicted_range, truth_range, strict=True)
        )
    return math.sqrt(sum(error * error for error in errors) / len(errors)) if errors else 0.0


def _registered_motion_error(
    predicted_joint: Mapping[str, Any],
    truth_joint: Mapping[str, Any],
    truth_constraint_joint: Mapping[str, Any],
    *,
    assignment: Mapping[str, str],
    predicted_by_id: Mapping[str, Mapping[str, Any]],
    truth_by_id: Mapping[str, Mapping[str, Any]],
    assigned_pairs: Mapping[str, Mapping[str, Any]],
    uniform_scale: float,
    assembly_diagonal: float,
) -> float:
    side_errors: list[float] = []
    for side in ("one", "two"):
        predicted_occurrence_id = str(predicted_joint[f"occurrence_{side}"])
        truth_occurrence_id = assignment[predicted_occurrence_id]
        truth_side = "one" if truth_occurrence_id == str(truth_joint["instance_one"]) else "two"
        predicted_connector = predicted_joint.get(f"connector_{side}")
        # As-built joints can share one frame. Fixed joints need no motion axis.
        truth_connector = (
            truth_constraint_joint.get(f"connector_{truth_side}")
            if isinstance(truth_joint.get(f"side_{truth_side}"), Mapping)
            or isinstance(truth_joint.get("joint_geometry"), Mapping)
            else None
        )
        if not isinstance(truth_connector, Mapping) and (
            not isinstance(predicted_connector, Mapping) or _joint_type(truth_joint) == "fixed"
        ):
            side_errors.append(
                _motion_subspace_error(
                    _motion_basis(_joint_type(predicted_joint), {}, assembly_diagonal),
                    _motion_basis(_joint_type(truth_joint), {}, assembly_diagonal),
                )
            )
            continue
        if not isinstance(predicted_connector, Mapping) or not isinstance(truth_connector, Mapping):
            side_errors.append(1.0)
            continue
        predicted_part = str(predicted_by_id[predicted_occurrence_id]["part_id"])
        truth_part = str(truth_by_id[truth_occurrence_id]["part_id"])
        pair = assigned_pairs[predicted_occurrence_id]
        if (
            str(pair["predicted_part_id"]) != predicted_part
            or str(pair["truth_part_id"]) != truth_part
        ):
            raise ValueError("assigned geometry pair does not bind the joint occurrence")
        truth_basis = _motion_basis(_joint_type(truth_joint), truth_connector, assembly_diagonal)
        candidates = []
        for gauge in _pair_gauge_matrices(pair):
            registered = _connector_to_world(
                predicted_connector,
                gauge,
                local_length_scale=uniform_scale,
            )
            candidates.append(
                _motion_subspace_error(
                    _motion_basis(_joint_type(predicted_joint), registered, assembly_diagonal),
                    truth_basis,
                )
            )
        side_errors.append(min(candidates, default=1.0))
    return (
        math.sqrt(sum(error * error for error in side_errors) / len(side_errors))
        if side_errors
        else 1.0
    )


def _continuous_kinematic_quality(
    predicted_joints: Sequence[Mapping[str, Any]],
    truth_joints: Sequence[Mapping[str, Any]],
    truth_constraint_joints: Mapping[str, Mapping[str, Any]],
    *,
    assignment: Mapping[str, str],
    predicted_by_id: Mapping[str, Mapping[str, Any]],
    truth_by_id: Mapping[str, Mapping[str, Any]],
    assigned_pairs: Mapping[str, Mapping[str, Any]],
    uniform_scale: float,
    assembly_diagonal: float,
) -> tuple[float, int]:
    """Compare motion subspaces and finite ranges on relation-matched joints.

    Missing and extra edges are intentionally owned by R. K measures how well
    the joints whose endpoints correspond reproduce the GT configuration-space
    directions and limits.
    """

    if not predicted_joints and not truth_joints:
        return 1.0, 0
    if not predicted_joints or not truth_joints:
        return 0.0, 0
    similarities: list[list[float]] = []
    valid: list[list[bool]] = []
    for predicted in predicted_joints:
        predicted_row: list[float] = []
        valid_row: list[bool] = []
        mapped_one = assignment.get(str(predicted["occurrence_one"]))
        mapped_two = assignment.get(str(predicted["occurrence_two"]))
        for reference in truth_joints:
            same_endpoints = {mapped_one, mapped_two} == {
                str(reference["instance_one"]),
                str(reference["instance_two"]),
            }
            valid_row.append(same_endpoints)
            if not same_endpoints:
                predicted_row.append(0.0)
                continue
            same_direction = mapped_one == str(reference["instance_one"])
            motion_error = _registered_motion_error(
                predicted,
                reference,
                truth_constraint_joints[str(reference["joint_id"])],
                assignment=assignment,
                predicted_by_id=predicted_by_id,
                truth_by_id=truth_by_id,
                assigned_pairs=assigned_pairs,
                uniform_scale=uniform_scale,
                assembly_diagonal=assembly_diagonal,
            )
            limit_error = _continuous_joint_limit_error(
                predicted,
                reference,
                uniform_scale=uniform_scale,
                assembly_diagonal=assembly_diagonal,
                same_direction=same_direction,
            )
            total_error = (
                motion_error
                if limit_error is None
                else math.sqrt((motion_error * motion_error + limit_error * limit_error) / 2.0)
            )
            predicted_row.append(max(0.0, 1.0 - total_error))
        similarities.append(predicted_row)
        valid.append(valid_row)
    costs = [
        [1.0 - value if valid[row][column] else 1_000_000.0 for column, value in enumerate(values)]
        for row, values in enumerate(similarities)
    ]
    matches = _hungarian(costs)
    matched = [
        similarities[row][column]
        for row, column in enumerate(matches)
        if 0 <= column < len(truth_joints) and valid[row][column]
    ]
    return (sum(matched) / len(matched), len(matched)) if matched else (0.0, 0)


def _continuous_pose_quality(
    *,
    assignment: Mapping[str, str],
    predicted_by_id: Mapping[str, Mapping[str, Any]],
    truth_by_id: Mapping[str, Mapping[str, Any]],
    predicted_transforms: Mapping[str, Sequence[Sequence[float]]],
    truth_transforms: Mapping[str, Sequence[Sequence[float]]],
    assigned_pairs: Mapping[str, Mapping[str, Any]],
    assembly_diagonal: float,
) -> tuple[float, int]:
    """Mean normalized relative SE(3) similarity over all matched part pairs."""

    inverse_assignment = {truth_id: predicted_id for predicted_id, truth_id in assignment.items()}
    matched_truth_ids = sorted(inverse_assignment)
    if len(truth_by_id) > 1 and len(matched_truth_ids) < 2:
        return 0.0, 0
    scores = []
    for index, truth_one in enumerate(matched_truth_ids):
        for truth_two in matched_truth_ids[index + 1 :]:
            predicted_one = inverse_assignment[truth_one]
            predicted_two = inverse_assignment[truth_two]
            predicted_relative = _relative_transform(
                predicted_transforms[predicted_one], predicted_transforms[predicted_two]
            )
            truth_relative = _relative_transform(
                truth_transforms[truth_one], truth_transforms[truth_two]
            )
            candidates = []
            for symmetry_one in _pair_gauge_matrices(assigned_pairs[predicted_one]):
                for symmetry_two in _pair_gauge_matrices(assigned_pairs[predicted_two]):
                    equivalent_truth = _matmul(
                        _inverse_rigid(symmetry_one),
                        _matmul(truth_relative, symmetry_two),
                    )
                    rotation = min(
                        1.0,
                        _rotation_error_degrees(predicted_relative, equivalent_truth) / 180.0,
                    )
                    translation = min(
                        1.0,
                        _translation_error(predicted_relative, equivalent_truth, assembly_diagonal),
                    )
                    normalized_se3 = math.sqrt(
                        (rotation * rotation + translation * translation) / 2.0
                    )
                    candidates.append(max(0.0, 1.0 - normalized_se3))
            scores.append(max(candidates))
    return (sum(scores) / len(scores), len(scores)) if scores else (1.0, 0)


def _penetration_material_fraction(evidence: Mapping[str, Any]) -> float:
    """Normalize total excess overlap by predicted material volume when available."""

    candidates: list[float] = []
    backend = evidence.get("backend_report")
    scale_alignment = evidence.get("scale_alignment")
    if isinstance(backend, Mapping) and isinstance(scale_alignment, Mapping):
        collision = backend.get("collision")
        material_volume = scale_alignment.get("candidate_material_volume_kernel_units")
        if isinstance(collision, Mapping) and isinstance(material_volume, (int, float)):
            pairs = collision.get("pairs")
            diagonal = collision.get("assembly_diagonal_kernel_units")
            if isinstance(pairs, list) and isinstance(diagonal, (int, float)):
                diagonal_cubed = float(diagonal) ** 3
                excess = sum(
                    max(
                        0.0,
                        _nonnegative(pair.get("intersection_volume"), name="intersection volume")
                        - _nonnegative(
                            pair.get("allowed_normalized_volume"),
                            name="allowed penetration",
                        )
                        * diagonal_cubed,
                    )
                    for pair in pairs
                    if isinstance(pair, Mapping)
                )
                candidates.append(min(1.0, excess / max(float(material_volume), 1e-12)))
    physical = evidence.get("physical")
    if not isinstance(physical, Mapping):
        return max(candidates, default=1.0)
    # Older/synthetic evidence may only contain D^3-normalized overlap.
    candidates.append(
        min(
            1.0,
            _nonnegative(
                physical.get("unintended_penetration_normalized_volume"),
                name="penetration volume",
            ),
        )
    )
    return max(candidates)


def _trajectory_penetration_material_fraction(evidence: Mapping[str, Any]) -> float:
    backend = evidence.get("backend_report")
    scale_alignment = evidence.get("scale_alignment")
    if not isinstance(backend, Mapping) or not isinstance(scale_alignment, Mapping):
        return 0.0
    collision = backend.get("collision")
    states = backend.get("trajectory_states")
    material_volume = scale_alignment.get("candidate_material_volume_kernel_units")
    if (
        not isinstance(collision, Mapping)
        or not isinstance(states, list)
        or not isinstance(material_volume, (int, float))
    ):
        return 0.0
    diagonal = _nonnegative(
        collision.get("assembly_diagonal_kernel_units"), name="assembly diagonal"
    )
    ratio = diagonal**3 / max(float(material_volume), 1e-12)
    return min(
        1.0,
        max(
            (
                _nonnegative(
                    state.get("maximum_excess_normalized_volume", 0.0),
                    name="trajectory penetration",
                )
                * ratio
                for state in states
                if isinstance(state, Mapping)
            ),
            default=0.0,
        ),
    )


def _internal_dof_counts(
    evidence: Mapping[str, Any], *, predicted_grounded: bool, expected_grounded: bool
) -> tuple[int, int] | None:
    """Remove the six common rigid-body modes from each ungrounded assembly."""
    physical = evidence.get("physical")
    if not isinstance(physical, Mapping):
        return None
    predicted = physical.get("predicted_nominal_dof")
    expected = physical.get("expected_dof")
    backend_report = evidence.get("backend_report")
    if isinstance(backend_report, Mapping):
        if predicted is None:
            predicted = backend_report.get("predicted_nominal_dof")
        if expected is None:
            expected = backend_report.get("expected_dof")
    if type(predicted) is not int or type(expected) is not int:
        return None
    predicted -= 0 if predicted_grounded else 6
    expected -= 0 if expected_grounded else 6
    if predicted < 0 or expected < 0:
        return None
    return predicted, expected


def _continuous_dof_error(counts: tuple[int, int] | None, physical: Mapping[str, Any]) -> float:
    if counts is not None:
        predicted, expected = counts
        return abs(predicted - expected) / max(1, predicted, expected)
    return 0.0 if physical.get("dof_match") is True else 1.0


def _continuous_physical_quality(
    evidence: Mapping[str, Any], *, include_constraints: bool, dof_counts: tuple[int, int] | None
) -> tuple[float, float, float | None, float | None]:
    """Return F and independent penetration, residual, and internal-DOF errors."""

    physical = evidence.get("physical")
    if not isinstance(physical, Mapping) or physical.get("organizer_measured") is not True:
        return (
            0.0,
            1.0,
            1.0 if include_constraints else None,
            (1.0 if include_constraints else None),
        )
    penetration = max(
        _penetration_material_fraction(evidence),
        _trajectory_penetration_material_fraction(evidence) if include_constraints else 0.0,
    )
    penetration_quality = 1.0 - penetration
    if not include_constraints:
        return penetration_quality, penetration, None, None
    residual_values = [
        _nonnegative(
            physical.get("constraint_residual_normalized"),
            name="constraint residual",
        )
    ]
    kinematic = evidence.get("kinematic")
    if isinstance(kinematic, Mapping) and kinematic.get("applicable") is True:
        residual_values.append(
            _nonnegative(
                kinematic.get("loop_closure_error_normalized", 0.0),
                name="trajectory constraint residual",
            )
        )
    residual = min(1.0, max(residual_values))
    dof_error = _continuous_dof_error(dof_counts, physical)
    total_violation = min(
        1.0,
        math.sqrt(penetration * penetration + residual * residual + dof_error * dof_error),
    )
    return 1.0 - total_violation, penetration, residual, dof_error


def _continuous_trajectory_quality(
    trajectory_metrics: Mapping[str, Any] | None,
) -> float:
    if (
        trajectory_metrics is None
        or trajectory_metrics.get("trajectory_state_coverage_pass") is not True
    ):
        return 0.0
    rotation = min(
        1.0,
        _nonnegative(
            trajectory_metrics.get("trajectory_pose_rotation_degrees"),
            name="trajectory pose rotation error",
        )
        / 180.0,
    )
    translation = min(
        1.0,
        _nonnegative(
            trajectory_metrics.get("trajectory_pose_error_normalized"),
            name="trajectory pose translation error",
        ),
    )
    return max(
        0.0,
        1.0 - math.sqrt((rotation * rotation + translation * translation) / 2.0),
    )


def _physical_pass(
    evidence: Mapping[str, Any],
    config: FullAssemblyScoreConfig,
    *,
    dof_counts: tuple[int, int] | None,
) -> tuple[bool, dict[str, Any]]:
    physical = evidence.get("physical")
    if not isinstance(physical, Mapping) or physical.get("organizer_measured") is not True:
        return False, {"available": False}
    residual = _nonnegative(
        physical.get("constraint_residual_normalized"), name="constraint residual"
    )
    penetration = _nonnegative(
        physical.get("unintended_penetration_normalized_volume"), name="penetration volume"
    )
    dof_match = (
        dof_counts[0] == dof_counts[1]
        if dof_counts is not None
        else (
            physical.get("dof_match") is True
            and physical.get("overconstrained") is False
            and physical.get("underconstrained") is False
        )
    )
    passed = (
        physical.get("constraint_solved") is True
        and residual <= config.constraint_residual_normalized
        and dof_match
        and penetration <= config.unintended_penetration_normalized_volume
        and physical.get("initial_contact_policy_pass") is True
    )
    return passed, {
        "available": True,
        "constraint_residual_normalized": residual,
        "unintended_penetration_normalized_volume": penetration,
        "predicted_internal_dof": dof_counts[0] if dof_counts is not None else None,
        "expected_internal_dof": dof_counts[1] if dof_counts is not None else None,
    }


def _collision_pass(
    evidence: Mapping[str, Any], config: FullAssemblyScoreConfig
) -> tuple[bool, dict[str, Any]]:
    """Check geometry-only interference without requiring joint/DOF support."""

    physical = evidence.get("physical")
    if not isinstance(physical, Mapping) or physical.get("organizer_measured") is not True:
        return False, {"available": False}
    penetration = _nonnegative(
        physical.get("unintended_penetration_normalized_volume"),
        name="penetration volume",
    )
    passed = (
        penetration <= config.unintended_penetration_normalized_volume
        and physical.get("initial_contact_policy_pass") is True
    )
    return passed, {
        "available": True,
        "unintended_penetration_normalized_volume": penetration,
        "initial_contact_policy_pass": physical.get("initial_contact_policy_pass") is True,
    }


def _collision_quality(evidence: Mapping[str, Any], config: FullAssemblyScoreConfig) -> float:
    physical = evidence.get("physical")
    if not isinstance(physical, Mapping) or physical.get("organizer_measured") is not True:
        return 0.0
    return _quality_component_mean(
        [
            _error_quality(
                physical.get("unintended_penetration_normalized_volume"),
                config.unintended_penetration_normalized_volume,
                name="penetration volume",
            ),
            float(physical.get("initial_contact_policy_pass") is True),
        ],
        floor=config.quality_floor,
    )


def _physical_quality(evidence: Mapping[str, Any], config: FullAssemblyScoreConfig) -> float:
    physical = evidence.get("physical")
    if not isinstance(physical, Mapping) or physical.get("organizer_measured") is not True:
        return 0.0
    # Strict physical validity remains non-compensatory in _physical_pass.
    # For the continuous AQS dimension, use a human-scale residual reference
    # instead of the numerical solver tolerance and avoid repeating the same
    # inconsistency as three near-binary components (solved/over/under).  Pose
    # and relation dimensions already expose the concrete translational and
    # angular errors; this term should communicate severity, not duplicate ASR.
    residual_quality_scale = max(
        config.pose_translation_normalized,
        math.radians(config.axis_rotation_degrees),
    )
    return _quality_component_mean(
        [
            _error_quality(
                physical.get("constraint_residual_normalized"),
                residual_quality_scale,
                name="constraint residual",
            ),
            float(physical.get("dof_match") is True),
            _error_quality(
                physical.get("unintended_penetration_normalized_volume"),
                config.unintended_penetration_normalized_volume,
                name="penetration volume",
            ),
            float(physical.get("initial_contact_policy_pass") is True),
        ],
        floor=config.quality_floor,
    )


def _trajectory_state_table(value: Any, *, name: str) -> dict[tuple[str, int], Mapping[str, Any]]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    result: dict[tuple[str, int], Mapping[str, Any]] = {}
    for row in value:
        if not isinstance(row, Mapping):
            raise ValueError(f"{name} state must be an object")
        joint_id = row.get("joint_id")
        step = row.get("step")
        transforms = row.get("occurrence_world_transforms")
        if (
            not isinstance(joint_id, str)
            or not joint_id
            or isinstance(step, bool)
            or not isinstance(step, int)
            or step < 0
            or not isinstance(transforms, Mapping)
        ):
            raise ValueError(f"{name} state binding is invalid")
        key = (joint_id, step)
        if key in result:
            raise ValueError(f"{name} contains duplicate joint/step states")
        if row.get("solved") is not True:
            raise ValueError(f"{name} contains an unsolved trajectory state")
        result[key] = row
    return result


def _trajectory_pose_metrics(
    kinematic: Mapping[str, Any],
    *,
    config: FullAssemblyScoreConfig,
    assignment: Mapping[str, str],
    predicted_occurrences: Sequence[Mapping[str, Any]],
    truth_occurrences: Sequence[Mapping[str, Any]],
    geometry_pairs: Mapping[tuple[str, str], Mapping[str, Any]],
    matched_joint_pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    truth_joints: Sequence[Mapping[str, Any]],
    scale: float,
    candidate_uniform_scale: float,
) -> dict[str, Any]:
    candidate_states = _trajectory_state_table(
        kinematic.get("candidate_trajectory_states"), name="candidate trajectory"
    )
    truth_states = _trajectory_state_table(
        kinematic.get("truth_trajectory_states"), name="truth trajectory"
    )
    step_count = kinematic.get("trajectory_step_count")
    if isinstance(step_count, bool) or not isinstance(step_count, int) or step_count < 2:
        raise ValueError("trajectory_step_count must be at least two")
    movable_truth_ids = {
        str(joint["joint_id"]) for joint in truth_joints if _joint_type(joint) != "fixed"
    }
    matched_movable = [
        (predicted, reference)
        for predicted, reference in matched_joint_pairs
        if _joint_type(reference) != "fixed"
    ]
    expected_truth_keys = {
        (joint_id, step) for joint_id in movable_truth_ids for step in range(step_count)
    }
    expected_candidate_keys = {
        (str(predicted["joint_id"]), step)
        for predicted, _reference in matched_movable
        for step in range(step_count)
    }
    coverage_pass = (
        len(matched_movable) == len(movable_truth_ids)
        and set(truth_states) == expected_truth_keys
        and set(candidate_states) == expected_candidate_keys
    )
    inverse_assignment = {truth_id: predicted_id for predicted_id, truth_id in assignment.items()}
    predicted_by_occurrence = {str(row["occurrence_id"]): row for row in predicted_occurrences}
    truth_by_occurrence = {str(row["occurrence_id"]): row for row in truth_occurrences}
    grounded_truth = [
        truth_id
        for truth_id in sorted(truth_by_occurrence)
        if truth_by_occurrence[truth_id].get("grounded") is True
    ]
    truth_anchor = (grounded_truth or sorted(truth_by_occurrence))[0]
    predicted_anchor = inverse_assignment.get(truth_anchor)
    rotations: list[float] = []
    translations: list[float] = []
    if coverage_pass and predicted_anchor is not None:
        for predicted_joint, truth_joint in matched_movable:
            mapped_one = assignment.get(str(predicted_joint["occurrence_one"]))
            mapped_two = assignment.get(str(predicted_joint["occurrence_two"]))
            reversed_direction = mapped_one == str(
                truth_joint["instance_two"]
            ) and mapped_two == str(truth_joint["instance_one"])
            for step in range(step_count):
                predicted_step = step_count - 1 - step if reversed_direction else step
                predicted_state = candidate_states[
                    (str(predicted_joint["joint_id"]), predicted_step)
                ]
                truth_state = truth_states[(str(truth_joint["joint_id"]), step)]
                predicted_transforms = predicted_state["occurrence_world_transforms"]
                truth_transforms = truth_state["occurrence_world_transforms"]
                if set(predicted_transforms) != set(predicted_by_occurrence) or set(
                    truth_transforms
                ) != set(truth_by_occurrence):
                    coverage_pass = False
                    break
                for truth_other in sorted(truth_by_occurrence):
                    if truth_other == truth_anchor:
                        continue
                    predicted_other = inverse_assignment.get(truth_other)
                    if predicted_other is None:
                        coverage_pass = False
                        break
                    predicted_relative = _relative_transform(
                        _scaled_transform(
                            predicted_transforms[predicted_anchor],
                            candidate_uniform_scale,
                            name="candidate trajectory anchor transform",
                        ),
                        _scaled_transform(
                            predicted_transforms[predicted_other],
                            candidate_uniform_scale,
                            name="candidate trajectory occurrence transform",
                        ),
                    )
                    truth_relative = _relative_transform(
                        _transform(
                            truth_transforms[truth_anchor],
                            name="truth trajectory anchor transform",
                        ),
                        _transform(
                            truth_transforms[truth_other],
                            name="truth trajectory occurrence transform",
                        ),
                    )
                    anchor_pair = geometry_pairs[
                        (
                            str(predicted_by_occurrence[predicted_anchor]["part_id"]),
                            str(truth_by_occurrence[truth_anchor]["part_id"]),
                        )
                    ]
                    other_pair = geometry_pairs[
                        (
                            str(predicted_by_occurrence[predicted_other]["part_id"]),
                            str(truth_by_occurrence[truth_other]["part_id"]),
                        )
                    ]
                    equivalents: list[tuple[float, float, float]] = []
                    for anchor_gauge in _pair_gauge_matrices(anchor_pair):
                        for other_gauge in _pair_gauge_matrices(other_pair):
                            equivalent_truth = _matmul(
                                _inverse_rigid(anchor_gauge),
                                _matmul(truth_relative, other_gauge),
                            )
                            rotation = _rotation_error_degrees(predicted_relative, equivalent_truth)
                            translation = _translation_error(
                                predicted_relative, equivalent_truth, scale
                            )
                            equivalents.append(
                                (
                                    max(
                                        rotation / max(config.pose_rotation_degrees, 1e-12),
                                        translation
                                        / max(
                                            config.trajectory_pose_error_normalized,
                                            1e-12,
                                        ),
                                    ),
                                    rotation,
                                    translation,
                                )
                            )
                    _normalized, rotation, translation = min(equivalents)
                    rotations.append(rotation)
                    translations.append(translation)
                if not coverage_pass:
                    break
            if not coverage_pass:
                break
    else:
        coverage_pass = False
    return {
        "trajectory_state_coverage_pass": coverage_pass,
        "trajectory_comparison_count": len(rotations),
        "trajectory_pose_rotation_degrees": max(rotations, default=1e30),
        "trajectory_pose_error_normalized": max(translations, default=1e30),
    }


def _kinematic_pass(
    evidence: Mapping[str, Any],
    config: FullAssemblyScoreConfig,
    *,
    trajectory_metrics: Mapping[str, Any] | None,
) -> tuple[bool, dict[str, Any]]:
    kinematic = evidence.get("kinematic")
    if not isinstance(kinematic, Mapping) or kinematic.get("organizer_measured") is not True:
        return False, {"available": False}
    if kinematic.get("applicable") is False:
        return True, {"available": True, "applicable": False}
    if trajectory_metrics is None:
        return False, {"available": False, "reason": "missing GT trajectory comparison"}
    trajectory = _finite(
        trajectory_metrics.get("trajectory_pose_error_normalized"),
        name="trajectory pose error",
    )
    trajectory_rotation = _finite(
        trajectory_metrics.get("trajectory_pose_rotation_degrees"),
        name="trajectory pose rotation error",
    )
    closure = _finite(kinematic.get("loop_closure_error_normalized"), name="loop closure error")
    passed = (
        kinematic.get("applicable") is True
        and kinematic.get("joint_limits_pass") is True
        and kinematic.get("motion_range_pass") is True
        and kinematic.get("collision_free_trajectory") is True
        and kinematic.get("topology_stable") is True
        and trajectory_metrics.get("trajectory_state_coverage_pass") is True
        and trajectory_rotation <= config.pose_rotation_degrees
        and trajectory <= config.trajectory_pose_error_normalized
        and closure <= config.loop_closure_error_normalized
    )
    return passed, {
        "available": True,
        "applicable": True,
        **dict(trajectory_metrics),
        "trajectory_pose_error_normalized": trajectory,
        "trajectory_pose_rotation_degrees": trajectory_rotation,
        "loop_closure_error_normalized": closure,
    }


def _kinematic_quality(
    evidence: Mapping[str, Any],
    config: FullAssemblyScoreConfig,
    *,
    trajectory_metrics: Mapping[str, Any] | None,
    joint_limit_quality: float,
) -> float:
    kinematic = evidence.get("kinematic")
    if not isinstance(kinematic, Mapping) or kinematic.get("organizer_measured") is not True:
        return 0.0
    if kinematic.get("applicable") is False:
        return joint_limit_quality
    if kinematic.get("applicable") is not True or trajectory_metrics is None:
        return 0.0
    return _quality_component_mean(
        [
            float(kinematic.get("joint_limits_pass") is True),
            joint_limit_quality,
            float(kinematic.get("motion_range_pass") is True),
            float(kinematic.get("collision_free_trajectory") is True),
            float(kinematic.get("topology_stable") is True),
            float(trajectory_metrics.get("trajectory_state_coverage_pass") is True),
            _error_quality(
                trajectory_metrics.get("trajectory_pose_rotation_degrees"),
                config.pose_rotation_degrees,
                name="trajectory pose rotation error",
            ),
            _error_quality(
                trajectory_metrics.get("trajectory_pose_error_normalized"),
                config.trajectory_pose_error_normalized,
                name="trajectory pose error",
            ),
            _error_quality(
                kinematic.get("loop_closure_error_normalized"),
                config.loop_closure_error_normalized,
                name="loop closure error",
            ),
        ],
        floor=config.quality_floor,
    )


def score_full_assembly_case(
    submission: Mapping[str, Any],
    truth: Mapping[str, Any],
    organizer_evidence: Mapping[str, Any],
    *,
    track: str,
    evaluation_profile: str = FULL_ASSEMBLY_STRUCTURED_PROFILE,
    attempt_receipt_sha256: str | None = None,
    config: FullAssemblyScoreConfig | None = None,
    _legacy_part_volumes: Mapping[str, Mapping[str, float | None]] | None = None,
    _legacy_reference_diagonal: float | None = None,
) -> FullAssemblyCaseScore:
    """Score one case as a metric vector and a strict, non-compensatory ASR bit."""

    config = config or FullAssemblyScoreConfig()
    if track not in {"full-assembly", "given-parts"}:
        raise ValueError("unknown Full-Assembly track")
    if evaluation_profile not in FULL_ASSEMBLY_EVALUATION_PROFILES:
        raise ValueError("unknown Full-Assembly evaluation profile")
    if attempt_receipt_sha256 is not None and not _valid_sha(attempt_receipt_sha256):
        raise ValueError("attempt receipt SHA-256 is invalid")
    validated = validate_full_assembly_submission_payload(
        submission, expected_case_id=str(truth.get("case_id", ""))
    )
    evidence = _evidence(
        organizer_evidence,
        validated,
        truth,
        track=track,
        evaluation_profile=evaluation_profile,
    )
    candidate_uniform_scale = _finite(
        evidence["scale_alignment"]["candidate_to_truth"],
        name="candidate-to-truth scale",
    )
    predicted_occurrences = validated["occurrences"]
    truth_structure = canonical_truth_structure(truth)
    truth_occurrences = truth_structure["occurrences"]
    predicted_by_id = {str(row["occurrence_id"]): row for row in predicted_occurrences}
    truth_by_id = {str(row["occurrence_id"]): row for row in truth_occurrences}
    predicted_parts = {str(row["part_id"]): row for row in validated["parts"]}
    truth_parts = {str(row["part_id"]): row for row in truth.get("parts", [])}
    pair_table = _geometry_pair_table(evidence)
    scale = _nonnegative(
        evidence.get("reference_assembly_diagonal", _legacy_reference_diagonal),
        name="reference_assembly_diagonal",
    )
    if scale == 0.0:
        raise ValueError("reference_assembly_diagonal must be positive")
    predicted_root, predicted_descendants, predicted_ancestry = _assembly_descendants(
        validated["assemblies"], predicted_occurrences
    )
    truth_root, truth_descendants, truth_ancestry = _assembly_descendants(
        truth_structure["assemblies"], truth_occurrences
    )
    predicted_signatures = _node_signatures(
        [str(row["occurrence_id"]) for row in predicted_occurrences],
        validated["joints"],
        predicted_ancestry,
    )
    truth_signatures = _node_signatures(
        [str(row["occurrence_id"]) for row in truth_occurrences],
        truth.get("joints", []),
        truth_ancestry,
    )
    exact = track == "given-parts"
    cost: list[list[float]] = []
    for predicted in predicted_occurrences:
        row_cost = []
        for reference in truth_occurrences:
            pair = pair_table.get((str(predicted["part_id"]), str(reference["part_id"])))
            if pair is None or not _geometry_pair_matchable(pair):
                row_cost.append(1_000_000.0)
                continue
            # Maximize part-shape agreement. Graph and pose information only
            # break 1e-6 IoU ties such as repeated fasteners; they cannot
            # compensate for a geometrically worse correspondence.
            geometry_cost = (
                (0.0 if pair["exact_sha256"] is True else 1.0)
                if exact
                else 1.0 - round(float(pair["material_iou"]), 6)
            )
            signature_tiebreak = (
                0.0
                if predicted_signatures[str(predicted["occurrence_id"])]
                == truth_signatures[str(reference["occurrence_id"])]
                else 1e-7
            )
            predicted_transform = _scaled_transform(
                predicted["world_transform"],
                candidate_uniform_scale,
                name="predicted matching transform",
            )
            reference_transform = _transform(
                reference["world_transform"], name="truth matching transform"
            )
            equivalent_reference_transforms = (
                _matmul(reference_transform, gauge) for gauge in _pair_gauge_matrices(pair)
            )
            pose_tiebreak = (
                min(
                    min(
                        _translation_error(predicted_transform, equivalent, scale)
                        + _rotation_error_degrees(predicted_transform, equivalent) / 180.0
                        for equivalent in equivalent_reference_transforms
                    ),
                    1000.0,
                )
                * 1e-10
            )
            row_cost.append(geometry_cost + signature_tiebreak + pose_tiebreak)
        cost.append(row_cost)
    assignment_columns = _hungarian(cost)
    assignment = {
        str(predicted_occurrences[row]["occurrence_id"]): str(
            truth_occurrences[column]["occurrence_id"]
        )
        for row, column in enumerate(assignment_columns)
        if column >= 0 and cost[row][column] < 1_000_000.0
    }
    inverse_assignment = {truth_id: predicted_id for predicted_id, truth_id in assignment.items()}
    assigned_pairs = {
        predicted_id: pair_table[
            (
                str(predicted_by_id[predicted_id]["part_id"]),
                str(truth_by_id[truth_id]["part_id"]),
            )
        ]
        for predicted_id, truth_id in assignment.items()
    }
    strict_geometry_pairs_pass = all(
        _geometry_pair_pass(pair, config, exact=exact) for pair in assigned_pairs.values()
    )
    predicted_part_targets: dict[str, set[str]] = defaultdict(set)
    truth_part_sources: dict[str, set[str]] = defaultdict(set)
    for predicted_id, truth_id in assignment.items():
        predicted_part_id = str(predicted_by_id[predicted_id]["part_id"])
        truth_part_id = str(truth_by_id[truth_id]["part_id"])
        predicted_part_targets[predicted_part_id].add(truth_part_id)
        truth_part_sources[truth_part_id].add(predicted_part_id)
    part_definition_bijection_pass = all(
        len(values) == 1 for values in predicted_part_targets.values()
    ) and all(len(values) == 1 for values in truth_part_sources.values())
    inventory_pass = (
        len(predicted_occurrences) == len(truth_occurrences)
        and len(predicted_parts) == len(truth_parts)
        and len(assignment) == len(truth_occurrences)
        and strict_geometry_pairs_pass
        and part_definition_bijection_pass
        and (track != "given-parts" or evidence.get("given_parts_input_preservation_pass") is True)
    )
    part_map = {
        predicted_part_id: next(iter(truth_part_ids))
        for predicted_part_id, truth_part_ids in predicted_part_targets.items()
        if len(truth_part_ids) == 1
    }
    predicted_bom = Counter(
        part_map.get(str(row["part_id"]), "<unmatched>") for row in predicted_occurrences
    )
    truth_bom = Counter(str(row["part_id"]) for row in truth_occurrences)
    bom_tp = sum(min(predicted_bom[key], truth_bom[key]) for key in truth_bom)
    bom_precision, bom_recall, bom_f1 = _f1(
        bom_tp, sum(predicted_bom.values()), sum(truth_bom.values())
    )
    matched_iou = {
        key: _geometry_pair_quality(pair, config) for key, pair in assigned_pairs.items()
    }
    assigned_iou_sum = sum(matched_iou.values())
    matched_part_iou_mean = assigned_iou_sum / len(assigned_pairs) if assigned_pairs else 0.0
    # Keep the historical equal-weight term only in the legacy diagnostic.
    legacy_geometry_inventory_quality = (
        assigned_iou_sum / max(len(predicted_occurrences), len(truth_occurrences))
        if predicted_occurrences or truth_occurrences
        else 1.0
    )
    geometry_inventory_quality = _volume_weighted_part_iou(
        matched_iou,
        assignment,
        predicted_by_id,
        truth_by_id,
        evidence["scale_alignment"].get("part_material_volumes", _legacy_part_volumes),
        candidate_uniform_scale,
    )
    occurrence_coverage = (
        len(assignment) / max(len(predicted_occurrences), len(truth_occurrences))
        if predicted_occurrences or truth_occurrences
        else 1.0
    )
    topology_match_rate = (
        sum(pair.get("topology_match") is True for pair in assigned_pairs.values())
        / len(truth_occurrences)
        if truth_occurrences
        else 1.0
    )
    assigned_chamfer = [
        float(pair["chamfer_distance_normalized"]) for pair in assigned_pairs.values()
    ]
    assigned_hd95 = [float(pair["hd95_distance_normalized"]) for pair in assigned_pairs.values()]
    assigned_hausdorff = [
        float(pair["surface_distance_normalized"]) for pair in assigned_pairs.values()
    ]
    measured_predicted_part_ids = {
        predicted_part_id
        for (predicted_part_id, _), row in pair_table.items()
        if row["geometry_measurement_performed"] is True
    }
    valid_predicted_part_ids = {
        predicted_part_id
        for (predicted_part_id, _), row in pair_table.items()
        if row["geometry_measurement_performed"] is True and row["valid_brep"] is True
    }
    if set(predicted_parts) - measured_predicted_part_ids:
        raise ValueError("geometry evidence did not measure every predicted part definition")
    valid_brep_part_fraction = (
        len(valid_predicted_part_ids) / len(predicted_parts) if predicted_parts else 0.0
    )

    predicted_transforms = {
        str(row["occurrence_id"]): _scaled_transform(
            row["world_transform"],
            candidate_uniform_scale,
            name="predicted transform",
        )
        for row in predicted_occurrences
    }
    truth_transforms = {
        str(row["occurrence_id"]): _transform(row["world_transform"], name="truth transform")
        for row in truth_occurrences
    }
    # Fusion joint sides retain topology references, but their two source
    # origins can be separated by the joint's native offset/rest state.  The
    # canonical submission instead uses one common world constraint frame.
    # Compare entity identity against the source sides and frame geometry
    # against the certified oracle representation so a valid GT-equivalent
    # program can score itself exactly.
    from .full_assembly_oracle import build_full_assembly_oracle_program

    truth_constraint_joints = {
        str(row["joint_id"]): row
        for row in build_full_assembly_oracle_program(truth)["program"]["joints"]
    }

    truth_joint_by_edge: dict[frozenset[str], list[Mapping[str, Any]]] = defaultdict(list)
    for joint in truth.get("joints", []):
        truth_joint_by_edge[
            frozenset((str(joint["instance_one"]), str(joint["instance_two"])))
        ].append(joint)
    matched_edges = 0
    type_matches = 0
    connector_matches = 0
    connector_total = 0
    axis_angles: list[float] = []
    axis_distances: list[float] = []
    limit_errors: list[float] = []
    limit_applicable_count = 0
    limit_pass_count = 0
    used_truth_joints: set[str] = set()
    matched_joint_pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for joint in validated["joints"]:
        mapped_one = assignment.get(str(joint["occurrence_one"]))
        mapped_two = assignment.get(str(joint["occurrence_two"]))
        candidates = (
            truth_joint_by_edge.get(frozenset((mapped_one, mapped_two)), [])
            if mapped_one and mapped_two
            else []
        )
        truth_joint = next(
            (item for item in candidates if str(item["joint_id"]) not in used_truth_joints), None
        )
        if truth_joint is None:
            continue
        used_truth_joints.add(str(truth_joint["joint_id"]))
        matched_joint_pairs.append((joint, truth_joint))
        matched_edges += 1
        type_matches += _joint_type(joint) == _joint_type(truth_joint)
        same_direction = mapped_one == str(truth_joint["instance_one"])
        truth_limits = _truth_limits(truth_joint)
        if truth_limits is not None and truth_limits:
            limit_applicable_count += 1
            predicted_limits = _predicted_limits(joint)
            predicted_limits = _scale_predicted_limits(
                joint, predicted_limits, candidate_uniform_scale
            )
            if predicted_limits is not None and len(predicted_limits) == len(truth_limits):
                if not same_direction:
                    predicted_limits = tuple((-upper, -lower) for lower, upper in predicted_limits)
                errors = [
                    abs(predicted_value - truth_value)
                    / max(abs(truth_lower), abs(truth_upper), abs(truth_upper - truth_lower), 1.0)
                    for predicted_pair, truth_pair in zip(
                        predicted_limits, truth_limits, strict=True
                    )
                    for predicted_value, truth_value, truth_lower, truth_upper in (
                        (predicted_pair[0], truth_pair[0], truth_pair[0], truth_pair[1]),
                        (predicted_pair[1], truth_pair[1], truth_pair[0], truth_pair[1]),
                    )
                ]
                limit_errors.extend(errors)
                if max(errors, default=0.0) <= 0.01:
                    limit_pass_count += 1
            else:
                limit_errors.append(1.0)
        for predicted_field, truth_field in (
            ("connector_one", "side_one"),
            ("connector_two", "side_two"),
        ):
            if not same_direction:
                truth_field = "side_two" if truth_field == "side_one" else "side_one"
            if truth_joint.get(truth_field) is None:
                continue
            occurrence_field = (
                "occurrence_one" if predicted_field == "connector_one" else "occurrence_two"
            )
            predicted_occurrence_id = str(joint[occurrence_field])
            predicted_connector_candidates = [
                _connector_to_world(
                    joint.get(predicted_field),
                    gauge,
                    local_length_scale=candidate_uniform_scale,
                )
                for gauge in _pair_gauge_matrices(assigned_pairs[predicted_occurrence_id])
            ]
            truth_connector = truth_joint.get(truth_field)
            truth_connector_candidates = [truth_connector]
            oracle_joint = truth_constraint_joints.get(str(truth_joint["joint_id"]))
            if isinstance(truth_connector, Mapping) and isinstance(oracle_joint, Mapping):
                oracle_field = "connector_one" if truth_field == "side_one" else "connector_two"
                oracle_occurrence_field = (
                    "occurrence_one" if truth_field == "side_one" else "occurrence_two"
                )
                oracle_occurrence = str(oracle_joint[oracle_occurrence_field])
                oracle_world = _connector_to_world(
                    oracle_joint.get(oracle_field), truth_transforms[oracle_occurrence]
                )
                entity = truth_connector.get("entity_one") or truth_connector.get("entity_two")
                if isinstance(entity, Mapping) and isinstance(oracle_world, Mapping):
                    truth_connector_candidates.append(
                        {
                            "entity_type": entity.get("entity_type"),
                            "entity_index": entity.get("index"),
                            "axis": oracle_world.get("axis"),
                            "origin": oracle_world.get("origin"),
                            "equivalent_entities": truth_connector.get("equivalent_entities"),
                        }
                    )
            truth_occurrence_field = "instance_one" if truth_field == "side_one" else "instance_two"
            truth_occurrence_id = str(truth_joint[truth_occurrence_field])
            truth_to_local = _inverse_rigid(truth_transforms[truth_occurrence_id])
            truth_connector_candidates = [
                _connector_to_world(candidate, truth_to_local)
                for candidate in truth_connector_candidates
            ]
            connector_observations = [
                _connector_metrics(
                    predicted_candidate,
                    truth_candidate,
                    scale,
                    exact_entity=exact,
                )
                for predicted_candidate in predicted_connector_candidates
                for truth_candidate in truth_connector_candidates
            ]
            match, angle, distance = min(
                connector_observations,
                key=lambda observation: (
                    not observation[0],
                    float("inf") if observation[1] is None else observation[1],
                    float("inf") if observation[2] is None else observation[2],
                ),
            )
            connector_total += 1
            connector_matches += match
            if angle is not None:
                axis_angles.append(angle)
            if distance is not None:
                axis_distances.append(distance)
    graph_precision, graph_recall, graph_f1 = _f1(
        matched_edges, len(validated["joints"]), len(truth.get("joints", []))
    )
    type_accuracy = (
        type_matches / matched_edges if matched_edges else (1.0 if not truth.get("joints") else 0.0)
    )
    connector_accuracy = connector_matches / connector_total if connector_total else 1.0
    joint_limit_accuracy = (
        limit_pass_count / limit_applicable_count if limit_applicable_count else 1.0
    )
    joint_limit_quality = (
        sum(
            _error_quality(value, 0.01, name="joint limit relative error") for value in limit_errors
        )
        / len(limit_errors)
        if limit_errors
        else 1.0
    )
    predicted_grounded = {
        assignment[occurrence_id]
        for occurrence_id in validated["grounded_occurrence_ids"]
        if occurrence_id in assignment
    }
    truth_grounded = {
        str(row["occurrence_id"]) for row in truth_occurrences if row.get("grounded") is True
    }
    grounding_precision, grounding_recall, grounding_f1 = _f1(
        len(predicted_grounded & truth_grounded),
        len(predicted_grounded),
        len(truth_grounded),
    )

    predicted_hierarchy = Counter(
        frozenset(
            assignment.get(occurrence_id, f"<unmatched:{occurrence_id}>")
            for occurrence_id in members
        )
        for assembly_id, members in predicted_descendants.items()
        if assembly_id != predicted_root and members
    )
    truth_hierarchy = Counter(
        members
        for assembly_id, members in truth_descendants.items()
        if assembly_id != truth_root and members
    )
    hierarchy_tp = sum(
        min(count, truth_hierarchy.get(cluster, 0))
        for cluster, count in predicted_hierarchy.items()
    )
    hierarchy_precision, hierarchy_recall, hierarchy_f1 = _f1(
        hierarchy_tp,
        sum(predicted_hierarchy.values()),
        sum(truth_hierarchy.values()),
    )

    pose_rotations: list[float] = []
    pose_translations: list[float] = []
    pose_edges = {frozenset(edge) for edge in truth_joint_by_edge}
    if len(truth_occurrences) > 1:
        anchor = str(truth_occurrences[0]["occurrence_id"])
        pose_edges.update(
            frozenset((anchor, str(row["occurrence_id"]))) for row in truth_occurrences[1:]
        )
    expected_pose_comparison_count = sum(len(edge) == 2 for edge in pose_edges)
    for edge in pose_edges:
        if len(edge) != 2:
            continue
        truth_one, truth_two = sorted(edge)
        predicted_one, predicted_two = (
            inverse_assignment.get(truth_one),
            inverse_assignment.get(truth_two),
        )
        if predicted_one is None or predicted_two is None:
            continue
        predicted_relative = _relative_transform(
            predicted_transforms[predicted_one], predicted_transforms[predicted_two]
        )
        truth_relative = _relative_transform(
            truth_transforms[truth_one], truth_transforms[truth_two]
        )
        pair_one = pair_table[
            (
                str(predicted_by_id[predicted_one]["part_id"]),
                str(truth_by_id[truth_one]["part_id"]),
            )
        ]
        pair_two = pair_table[
            (
                str(predicted_by_id[predicted_two]["part_id"]),
                str(truth_by_id[truth_two]["part_id"]),
            )
        ]
        equivalents: list[tuple[float, float, float]] = []
        for symmetry_one in _pair_gauge_matrices(pair_one):
            for symmetry_two in _pair_gauge_matrices(pair_two):
                equivalent_truth = _matmul(
                    _inverse_rigid(symmetry_one),
                    _matmul(truth_relative, symmetry_two),
                )
                rotation = _rotation_error_degrees(predicted_relative, equivalent_truth)
                translation = _translation_error(predicted_relative, equivalent_truth, scale)
                normalized_failure = max(
                    rotation / max(config.pose_rotation_degrees, 1e-12),
                    translation / max(config.pose_translation_normalized, 1e-12),
                )
                equivalents.append((normalized_failure, rotation, translation))
        _, best_rotation, best_translation = min(equivalents)
        pose_rotations.append(best_rotation)
        pose_translations.append(best_translation)
    max_rotation = max(pose_rotations) if pose_rotations else None
    max_translation = max(pose_translations) if pose_translations else None
    pose_comparison_coverage = (
        len(pose_rotations) / expected_pose_comparison_count
        if expected_pose_comparison_count
        else 1.0
    )
    pose_rotation_quality = (
        sum(
            _error_quality(value, config.pose_rotation_degrees, name="pose rotation error")
            for value in pose_rotations
        )
        / expected_pose_comparison_count
        if expected_pose_comparison_count
        else 1.0
    )
    pose_translation_quality = (
        sum(
            _error_quality(
                value,
                config.pose_translation_normalized,
                name="pose translation error",
            )
            for value in pose_translations
        )
        / expected_pose_comparison_count
        if expected_pose_comparison_count
        else 1.0
    )
    pose_quality = _quality_component_mean(
        [pose_comparison_coverage, pose_rotation_quality, pose_translation_quality],
        floor=config.quality_floor,
    )
    grpfk_pose_quality, grpfk_pose_comparison_count = _continuous_pose_quality(
        assignment=assignment,
        predicted_by_id=predicted_by_id,
        truth_by_id=truth_by_id,
        predicted_transforms=predicted_transforms,
        truth_transforms=truth_transforms,
        assigned_pairs=assigned_pairs,
        assembly_diagonal=scale,
    )
    pose_pass = (
        len(assignment) == len(truth_occurrences)
        and len(pose_rotations) == expected_pose_comparison_count
        and (max_rotation is None or max_rotation <= config.pose_rotation_degrees)
        and (max_translation is None or max_translation <= config.pose_translation_normalized)
    )
    axis_angle_quality = (
        sum(
            _error_quality(value, config.axis_rotation_degrees, name="axis angle error")
            for value in axis_angles
        )
        / len(axis_angles)
        if axis_angles
        else 1.0
    )
    axis_distance_quality = (
        sum(
            _error_quality(
                value,
                config.axis_line_distance_normalized,
                name="axis line distance",
            )
            for value in axis_distances
        )
        / len(axis_distances)
        if axis_distances
        else 1.0
    )
    relation_quality = _quality_component_mean(
        [
            graph_f1,
            type_accuracy,
            connector_accuracy,
            axis_angle_quality,
            axis_distance_quality,
        ],
        floor=config.quality_floor,
    )
    relation_pass = (
        graph_f1 == 1.0
        and type_accuracy == 1.0
        and connector_accuracy == 1.0
        and all(value <= config.axis_rotation_degrees for value in axis_angles)
        and all(value <= config.axis_line_distance_normalized for value in axis_distances)
    )
    hierarchy_pass = hierarchy_f1 == 1.0
    collision_pass, collision_metrics = _collision_pass(evidence, config)
    collision_quality = _collision_quality(evidence, config)
    dof_counts = _internal_dof_counts(
        evidence,
        predicted_grounded=bool(validated["grounded_occurrence_ids"]),
        expected_grounded=bool(truth_grounded),
    )
    (
        grpfk_physical_quality,
        penetration_material_fraction,
        physical_residual,
        physical_dof_error,
    ) = _continuous_physical_quality(
        evidence,
        include_constraints=(evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE),
        dof_counts=dof_counts,
    )
    trajectory_metrics = None
    if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE:
        physical_pass, physical_metrics = _physical_pass(evidence, config, dof_counts=dof_counts)
        physical_quality = _physical_quality(evidence, config)
        kinematic_payload = evidence.get("kinematic")
        if isinstance(kinematic_payload, Mapping):
            from .full_assembly_oracle import build_full_assembly_oracle_program

            expected_truth_program_sha256 = build_full_assembly_oracle_program(truth)["program"][
                "sha256"
            ]
            if kinematic_payload.get("truth_program_sha256") != expected_truth_program_sha256:
                raise ValueError("organizer kinematic evidence truth-program binding mismatch")
            if kinematic_payload.get("applicable") is True:
                trajectory_metrics = _trajectory_pose_metrics(
                    kinematic_payload,
                    config=config,
                    assignment=assignment,
                    predicted_occurrences=predicted_occurrences,
                    truth_occurrences=truth_occurrences,
                    geometry_pairs=pair_table,
                    matched_joint_pairs=matched_joint_pairs,
                    truth_joints=truth.get("joints", []),
                    scale=scale,
                    candidate_uniform_scale=candidate_uniform_scale,
                )
        kinematic_pass, kinematic_metrics = _kinematic_pass(
            evidence, config, trajectory_metrics=trajectory_metrics
        )
        kinematic_pass = kinematic_pass and joint_limit_accuracy == 1.0
        kinematic_quality = _kinematic_quality(
            evidence,
            config,
            trajectory_metrics=trajectory_metrics,
            joint_limit_quality=joint_limit_quality,
        )
        grpfk_local_kinematic_quality, grpfk_kinematic_joint_count = _continuous_kinematic_quality(
            validated["joints"],
            truth.get("joints", []),
            truth_constraint_joints,
            assignment=assignment,
            predicted_by_id=predicted_by_id,
            truth_by_id=truth_by_id,
            assigned_pairs=assigned_pairs,
            uniform_scale=candidate_uniform_scale,
            assembly_diagonal=scale,
        )
        grpfk_trajectory_quality = (
            _continuous_trajectory_quality(trajectory_metrics)
            if isinstance(kinematic_payload, Mapping)
            and kinematic_payload.get("applicable") is True
            else None
        )
        grpfk_kinematic_quality = grpfk_local_kinematic_quality
        if grpfk_trajectory_quality is not None:
            local_error = 1.0 - grpfk_local_kinematic_quality
            trajectory_error = 1.0 - grpfk_trajectory_quality
            grpfk_kinematic_quality = 1.0 - math.sqrt(
                (local_error * local_error + trajectory_error * trajectory_error) / 2.0
            )
    else:
        physical_pass = False
        kinematic_pass = False
        physical_quality = None
        kinematic_quality = None
        physical_metrics = {
            "available": False,
            "reason": "not required by geometry-assembly profile",
        }
        kinematic_metrics = {
            "available": False,
            "reason": "not required by geometry-assembly profile",
        }
        grpfk_kinematic_quality = None
        grpfk_local_kinematic_quality = None
        grpfk_trajectory_quality = None
        grpfk_kinematic_joint_count = 0
    protocol_pass = evidence.get("protocol_pass") is True
    geometry_pass = all((protocol_pass, inventory_pass, pose_pass, collision_pass))
    strict_pass = all(
        (protocol_pass, inventory_pass, relation_pass, pose_pass, physical_pass, kinematic_pass)
    )
    profile_pass = (
        geometry_pass if evaluation_profile == FULL_ASSEMBLY_GEOMETRY_PROFILE else strict_pass
    )
    legacy_quality_dimensions: dict[str, float | None] = {
        "geometry_inventory": legacy_geometry_inventory_quality,
        "hierarchy": hierarchy_f1,
        "relation": (
            relation_quality if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE else None
        ),
        "pose": pose_quality,
        "collision": collision_quality,
        "physical": physical_quality,
        "kinematic": kinematic_quality,
    }
    legacy_geometry_aqs = _legacy_aggregate_aqs(
        [
            float(legacy_quality_dimensions[name])
            for name in ("geometry_inventory", "pose", "collision")
        ],
        floor=config.quality_floor,
    )
    legacy_structured_aqs = (
        _legacy_aggregate_aqs(
            [
                float(legacy_quality_dimensions[name])
                for name in (
                    "geometry_inventory",
                    "relation",
                    "pose",
                    "physical",
                    "kinematic",
                )
            ],
            floor=config.quality_floor,
        )
        if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE
        else None
    )
    quality_dimensions: dict[str, float | None] = {
        "geometry": geometry_inventory_quality,
        "relation": (graph_f1 if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE else None),
        "pose": grpfk_pose_quality,
        "physical": grpfk_physical_quality,
        "kinematic": grpfk_kinematic_quality,
    }
    geometry_aqs = _aggregate_aqs(
        [float(quality_dimensions[name]) for name in FULL_ASSEMBLY_GEOMETRY_AQS_DIMENSIONS],
        floor=config.quality_floor,
    )
    structured_aqs = (
        _aggregate_aqs(
            [float(quality_dimensions[name]) for name in FULL_ASSEMBLY_STRUCTURED_AQS_DIMENSIONS],
            floor=config.quality_floor,
        )
        if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE
        else None
    )
    if not protocol_pass:
        geometry_aqs = 0.0
        if structured_aqs is not None:
            structured_aqs = 0.0
        legacy_geometry_aqs = 0.0
        if legacy_structured_aqs is not None:
            legacy_structured_aqs = 0.0
    profile_aqs = (
        geometry_aqs
        if evaluation_profile == FULL_ASSEMBLY_GEOMETRY_PROFILE
        else float(structured_aqs)
    )
    metrics: dict[str, Any] = {
        "predicted_occurrence_count": len(predicted_occurrences),
        "truth_occurrence_count": len(truth_occurrences),
        "predicted_unique_part_count": len(predicted_parts),
        "truth_unique_part_count": len(truth_parts),
        "matched_occurrence_count": len(assignment),
        "occurrence_coverage": occurrence_coverage,
        "valid_brep_part_fraction": valid_brep_part_fraction,
        "all_predicted_parts_valid_brep": valid_brep_part_fraction == 1.0,
        "bom_precision": bom_precision,
        "bom_recall": bom_recall,
        "bom_f1": bom_f1,
        "occurrence_geometry_quality": geometry_inventory_quality,
        "part_aware_iou": geometry_inventory_quality,
        "matched_part_iou_mean": matched_part_iou_mean,
        "part_chamfer_distance_normalized": (
            sum(assigned_chamfer) / len(assigned_chamfer) if assigned_chamfer else None
        ),
        "part_hd95_distance_normalized": (
            sum(assigned_hd95) / len(assigned_hd95) if assigned_hd95 else None
        ),
        "part_hausdorff_distance_normalized": (
            sum(assigned_hausdorff) / len(assigned_hausdorff) if assigned_hausdorff else None
        ),
        "topology_match_rate_diagnostic": topology_match_rate,
        "geometry_inventory_quality": geometry_inventory_quality,
        "part_definition_bijection_pass": part_definition_bijection_pass,
        "assembly_graph_precision": graph_precision,
        "assembly_graph_recall": graph_recall,
        "assembly_graph_f1": graph_f1,
        "joint_type_accuracy": type_accuracy,
        "joint_limit_applicable_count": limit_applicable_count,
        "joint_limit_accuracy": joint_limit_accuracy,
        "joint_limit_quality": joint_limit_quality,
        "maximum_joint_limit_relative_error": max(limit_errors, default=0.0),
        "connector_entity_accuracy": connector_accuracy,
        "grounding_precision": grounding_precision,
        "grounding_recall": grounding_recall,
        "grounding_f1": grounding_f1,
        "maximum_axis_angle_degrees": max(axis_angles, default=0.0),
        "maximum_axis_line_distance_normalized": max(axis_distances, default=0.0),
        "maximum_pose_rotation_degrees": max_rotation,
        "maximum_pose_translation_normalized": max_translation,
        "pose_comparison_count": len(pose_rotations),
        "expected_pose_comparison_count": expected_pose_comparison_count,
        "pose_comparison_coverage": pose_comparison_coverage,
        "grpfk_pose_comparison_count": grpfk_pose_comparison_count,
        "penetration_material_fraction": penetration_material_fraction,
        "physical_constraint_residual_natural_normalization": physical_residual,
        "physical_internal_dof_error": physical_dof_error,
        "grpfk_kinematic_matched_joint_count": grpfk_kinematic_joint_count,
        "grpfk_local_kinematic_quality": grpfk_local_kinematic_quality,
        "grpfk_trajectory_quality": grpfk_trajectory_quality,
        "reference_assembly_diagonal": scale,
        "hierarchy_precision": hierarchy_precision,
        "hierarchy_recall": hierarchy_recall,
        "hierarchy_f1": hierarchy_f1,
        "scale_alignment": {
            key: value
            for key, value in evidence["scale_alignment"].items()
            if key != "part_material_volumes"
        },
        "collision": collision_metrics,
        "physical": physical_metrics,
        "kinematic": kinematic_metrics,
        "legacy_aqs_1_3": {
            "quality_dimensions": legacy_quality_dimensions,
            "geometry_aqs": legacy_geometry_aqs,
            "structured_aqs": legacy_structured_aqs,
        },
    }
    body = {
        "schema": FULL_ASSEMBLY_SCORE_SCHEMA,
        "case_id": str(validated["case_id"]),
        "track": track,
        "evaluation_profile": evaluation_profile,
        "quality_score_version": full_assembly_quality_version(evaluation_profile),
        "submission_sha256": str(validated["sha256"]),
        "attempt_receipt_sha256": attempt_receipt_sha256,
        "failure_code": None,
        "failure_owner": None,
        "ground_truth_sha256": str(truth["sha256"]),
        "protocol_pass": protocol_pass,
        "geometry_inventory_pass": inventory_pass,
        "hierarchy_pass": hierarchy_pass,
        "collision_pass": collision_pass,
        "relation_pass": relation_pass,
        "pose_pass": pose_pass,
        "physical_pass": physical_pass,
        "kinematic_pass": kinematic_pass,
        "geometry_asr_pass": geometry_pass,
        "strict_asr_pass": strict_pass,
        "profile_asr_pass": profile_pass,
        "geometry_aqs": geometry_aqs,
        "structured_aqs": structured_aqs,
        "profile_aqs": profile_aqs,
        "quality_dimensions": quality_dimensions,
        "metrics": metrics,
        "occurrence_assignment": dict(sorted(assignment.items())),
    }
    return FullAssemblyCaseScore(**body, sha256=_sha(body))


def failed_full_assembly_case_score(
    *,
    case_id: str,
    track: str,
    evaluation_profile: str,
    ground_truth_sha256: str,
    attempt_receipt_sha256: str,
    failure_code: str,
    failure_owner: str,
) -> FullAssemblyCaseScore:
    """Create the deterministic all-zero score for one recorded failed attempt."""

    if track not in {"full-assembly", "given-parts"}:
        raise ValueError("unknown Full-Assembly track")
    if evaluation_profile not in FULL_ASSEMBLY_EVALUATION_PROFILES:
        raise ValueError("unknown Full-Assembly evaluation profile")
    if not _valid_sha(ground_truth_sha256) or not _valid_sha(attempt_receipt_sha256):
        raise ValueError("failed Full-Assembly score hash binding is invalid")
    if (
        not isinstance(case_id, str)
        or not case_id
        or not isinstance(failure_code, str)
        or not failure_code
        or failure_owner not in {"candidate", "adapter", "candidate-or-adapter", "infrastructure"}
    ):
        raise ValueError("failed Full-Assembly score identifiers must be non-empty")
    metrics = {
        "failure": {
            "recorded": True,
            "code": failure_code,
            "owner": failure_owner,
            "reason": "adapter attempt did not produce a valid canonical bundle",
        }
    }
    quality_dimensions: dict[str, float | None] = {
        "geometry": 0.0,
        "relation": (0.0 if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE else None),
        "pose": 0.0,
        "physical": 0.0,
        "kinematic": (0.0 if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE else None),
    }
    structured_aqs = 0.0 if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE else None
    body = {
        "schema": FULL_ASSEMBLY_SCORE_SCHEMA,
        "case_id": case_id,
        "track": track,
        "evaluation_profile": evaluation_profile,
        "quality_score_version": full_assembly_quality_version(evaluation_profile),
        "submission_sha256": None,
        "attempt_receipt_sha256": attempt_receipt_sha256,
        "failure_code": failure_code,
        "failure_owner": failure_owner,
        "ground_truth_sha256": ground_truth_sha256,
        "protocol_pass": False,
        "geometry_inventory_pass": False,
        "hierarchy_pass": False,
        "collision_pass": False,
        "relation_pass": False,
        "pose_pass": False,
        "physical_pass": False,
        "kinematic_pass": False,
        "geometry_asr_pass": False,
        "strict_asr_pass": False,
        "profile_asr_pass": False,
        "geometry_aqs": 0.0,
        "structured_aqs": structured_aqs,
        "profile_aqs": 0.0,
        "quality_dimensions": quality_dimensions,
        "metrics": metrics,
        "occurrence_assignment": {},
    }
    return FullAssemblyCaseScore(**body, sha256=_sha(body))


def _mean_confidence_interval(values: Sequence[float]) -> dict[str, float]:
    bounded = [
        _bounded_quality(value, name=f"aggregate quality {index}")
        for index, value in enumerate(values)
    ]
    mean = sum(bounded) / len(bounded)
    if len(bounded) == 1:
        return {"confidence": 0.95, "lower": mean, "upper": mean}
    sample_variance = sum((value - mean) ** 2 for value in bounded) / (len(bounded) - 1)
    margin = 1.96 * math.sqrt(sample_variance / len(bounded))
    return {
        "confidence": 0.95,
        "lower": max(0.0, mean - margin),
        "upper": min(1.0, mean + margin),
    }


def aggregate_full_assembly_scores(
    scores: Sequence[FullAssemblyCaseScore],
    *,
    case_difficulties: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Aggregate one modality/track without pooling unlike tracks."""

    if not scores:
        raise ValueError("at least one Full-Assembly score is required")
    tracks = {score.track for score in scores}
    if len(tracks) != 1:
        raise ValueError("Full-Assembly tracks/modalities must not be pooled")
    profiles = {score.evaluation_profile for score in scores}
    if len(profiles) != 1:
        raise ValueError("Full-Assembly evaluation profiles must not be pooled")
    quality_version = full_assembly_quality_version(scores[0].evaluation_profile)
    for score in scores:
        if score.schema != FULL_ASSEMBLY_SCORE_SCHEMA:
            raise ValueError("Full-Assembly aggregate contains an unsupported case-score schema")
        if score.quality_score_version != quality_version:
            raise ValueError("Full-Assembly aggregate contains an unsupported AQS version")
        if set(score.quality_dimensions) != set(FULL_ASSEMBLY_QUALITY_DIMENSIONS):
            raise ValueError("Full-Assembly case score has an invalid AQS dimension set")
        _bounded_quality(score.geometry_aqs, name="geometry_aqs")
        _bounded_quality(score.profile_aqs, name="profile_aqs")
        if score.structured_aqs is not None:
            _bounded_quality(score.structured_aqs, name="structured_aqs")
        for dimension, value in score.quality_dimensions.items():
            if value is not None:
                _bounded_quality(value, name=f"quality_dimensions.{dimension}")
        if score.evaluation_profile == FULL_ASSEMBLY_GEOMETRY_PROFILE:
            if score.structured_aqs is not None or any(
                score.quality_dimensions[name] is not None for name in ("relation", "kinematic")
            ):
                raise ValueError("Geometry-profile AQS contains structured values")
            if score.profile_aqs != score.geometry_aqs:
                raise ValueError("Geometry-profile AQS fields disagree")
        elif score.structured_aqs is None or score.profile_aqs != score.structured_aqs:
            raise ValueError("Structured-profile AQS fields disagree")
    case_ids = [score.case_id for score in scores]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Full-Assembly aggregate contains duplicate cases")
    count = len(scores)
    executed_scores = [score for score in scores if score.failure_code is None]
    successful_scores = [score for score in scores if assembly_generation_succeeded(score)]
    successful_count = len(successful_scores)
    rates = {
        field: sum(bool(getattr(score, field)) for score in scores) / count
        for field in (
            "protocol_pass",
            "geometry_inventory_pass",
            "hierarchy_pass",
            "collision_pass",
            "relation_pass",
            "pose_pass",
            "physical_pass",
            "kinematic_pass",
            "geometry_asr_pass",
            "strict_asr_pass",
            "profile_asr_pass",
        )
    }
    rates["execution_success"] = len(executed_scores) / count
    rates["suc"] = successful_count / count
    rates["valid_brep_case_pass"] = (
        sum(score.metrics.get("all_predicted_parts_valid_brep") is True for score in scores) / count
    )
    dimension_means: dict[str, float | None] = {}
    for dimension in FULL_ASSEMBLY_QUALITY_DIMENSIONS:
        values = [
            float(score.quality_dimensions[dimension])
            for score in successful_scores
            if score.quality_dimensions[dimension] is not None
        ]
        dimension_means[dimension] = sum(values) / len(values) if values else None
    mean_geometry_aqs = (
        sum(score.geometry_aqs for score in successful_scores) / successful_count
        if successful_scores
        else None
    )
    structured_values = [
        float(score.structured_aqs)
        for score in successful_scores
        if score.structured_aqs is not None
    ]
    mean_structured_aqs = (
        sum(structured_values) / len(structured_values) if structured_values else None
    )
    mean_profile_aqs = (
        sum(score.profile_aqs for score in successful_scores) / successful_count
        if successful_scores
        else None
    )
    distance_metric_names = (
        "part_chamfer_distance_normalized",
        "part_hd95_distance_normalized",
        "part_hausdorff_distance_normalized",
    )
    measured_geometry_scores = [
        score
        for score in successful_scores
        if score.metrics.get("all_predicted_parts_valid_brep") is True
        and all(
            isinstance(score.metrics.get(name), (int, float))
            and not isinstance(score.metrics.get(name), bool)
            and math.isfinite(float(score.metrics[name]))
            and float(score.metrics[name]) < 1e29
            for name in distance_metric_names
        )
    ]
    standard_geometry = {
        "mean_part_aware_iou": sum(
            float(score.metrics.get("part_aware_iou", 0.0)) for score in successful_scores
        )
        / successful_count
        if successful_scores
        else None,
        "mean_occurrence_coverage": sum(
            float(score.metrics.get("occurrence_coverage", 0.0)) for score in successful_scores
        )
        / successful_count
        if successful_scores
        else None,
        "distance_measured_case_count": len(measured_geometry_scores),
        **{
            f"mean_{name}": (
                sum(float(score.metrics[name]) for score in measured_geometry_scores)
                / len(measured_geometry_scores)
                if measured_geometry_scores
                else None
            )
            for name in distance_metric_names
        },
    }
    difficulty_summary = None
    difficulty_macro_profile_aqs = None
    if case_difficulties is not None:
        if set(case_difficulties) != set(case_ids):
            raise ValueError("difficulty mapping must contain exactly the aggregated case IDs")
        unknown = set(case_difficulties.values()) - set(FULL_ASSEMBLY_DIFFICULTIES)
        if unknown:
            raise ValueError("difficulty mapping contains an unknown Full-Assembly band")
        difficulty_summary = {}
        nonempty_means = []
        for difficulty in FULL_ASSEMBLY_DIFFICULTIES:
            values = [
                score.profile_aqs
                for score in successful_scores
                if case_difficulties[score.case_id] == difficulty
            ]
            mean = sum(values) / len(values) if values else None
            difficulty_summary[difficulty] = {
                "case_count": sum(
                    case_difficulties[score.case_id] == difficulty for score in scores
                ),
                "successful_case_count": len(values),
                "mean_profile_aqs": mean,
            }
            if mean is not None:
                nonempty_means.append(mean)
        difficulty_macro_profile_aqs = (
            sum(nonempty_means) / len(nonempty_means) if nonempty_means else None
        )
    quality = {
        "version": quality_version,
        "mean_geometry_aqs": mean_geometry_aqs,
        "mean_structured_aqs": mean_structured_aqs,
        "mean_profile_aqs": mean_profile_aqs,
        "profile_aqs_confidence_interval": (
            _mean_confidence_interval([score.profile_aqs for score in successful_scores])
            if successful_scores
            else None
        ),
        "dimension_means": dimension_means,
        "standard_geometry": standard_geometry,
        "difficulty": difficulty_summary,
        "difficulty_macro_profile_aqs": difficulty_macro_profile_aqs,
    }
    body = {
        "schema": FULL_ASSEMBLY_AGGREGATE_SCORE_SCHEMA,
        "track": next(iter(tracks)),
        "evaluation_profile": next(iter(profiles)),
        "case_count": count,
        "successful_case_count": successful_count,
        "rates": rates,
        "quality": quality,
        "case_score_sha256": [
            score.sha256 for score in sorted(scores, key=lambda item: item.case_id)
        ],
    }
    return {**body, "sha256": _sha(body)}
