"""Deterministic generated-geometry evaluation for Pairwise Text-to-Assembly.

The licensed pairwise source admits more than one valid Joint record for some
body pairs.  This module converts every distinct source-supported alternative
to the same private representation used by Complete Assemblies, measures a
generated two-part submission with OCCT, and chooses the best alternative by a
fixed ordering. Source STEP bodies may be downloaded as reference assets but
remain scorer-only during an evaluated text-generation run.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from simplecadapi.inspect.brep import load_step_rshape

from .full_assembly_evaluation import (
    FULL_ASSEMBLY_EVALUATION_PROFILES,
    FULL_ASSEMBLY_EVIDENCE_SCHEMA,
    FULL_ASSEMBLY_GEOMETRY_PROFILE,
    FULL_ASSEMBLY_SCORE_SCHEMA,
    FULL_ASSEMBLY_STRUCTURED_PROFILE,
    FullAssemblyCaseScore,
    FullAssemblyScoreConfig,
    _aggregate_aqs,
    assembly_generation_succeeded,
    failed_full_assembly_case_score,
    score_full_assembly_case,
    validate_full_assembly_submission_payload,
)
from .full_assembly_evidence import (
    assembly_scale_alignment,
    build_full_assembly_geometry_pair_evidence,
    measure_part_material_volumes,
)
from .full_assembly_oracle import build_full_assembly_oracle_program
from .full_assembly_replay import (
    reference_assembly_diagonal,
    replay_full_assembly_payload_shapes,
    replay_geometry_collision_report,
)
from .geometry_registration import GEOMETRY_METRIC_VERSION
from .pairwise_generation_protocol import (
    PAIRWISE_DATASET_ID,
    PAIRWISE_TEXT_TASK_ID,
    validate_pairwise_generated_submission,
)
from .pairwise_reference_schema import FINAL_SELECTION_SCHEMA, GOLD_SCHEMA, ORGANIZER_SCHEMA, PUBLIC_SCHEMA

PAIRWISE_GENERATION_EVIDENCE_SCHEMA = "mate-cad-pairwise-generation-evidence-1.2"
PAIRWISE_GENERATION_SCORE_SCHEMA = "mate-cad-pairwise-generation-score-1.4"
PAIRWISE_GENERATION_AGGREGATE_SCHEMA = "mate-cad-pairwise-generation-aggregate-1.4"
PAIRWISE_GENERATION_QUALITY_VERSION = "mate-cad-pairwise-aqs-reference-volume-and-length"
PAIRWISE_GENERATION_QUALITY_DIMENSIONS = (
    "geometry",
    "relation",
    "pose",
    "physical",
    "kinematic",
)
PAIRWISE_GENERATION_GEOMETRY_QUALITY_VERSION = (
    "mate-cad-pairwise-geometry-aqs-reference-volume-and-length"
)
PAIRWISE_GENERATION_GEOMETRY_QUALITY_DIMENSIONS = (
    "geometry",
    "pose",
    "physical",
)


def _quality_contract(evaluation_profile: str) -> tuple[str, tuple[str, ...]]:
    if evaluation_profile == FULL_ASSEMBLY_GEOMETRY_PROFILE:
        return (
            PAIRWISE_GENERATION_GEOMETRY_QUALITY_VERSION,
            PAIRWISE_GENERATION_GEOMETRY_QUALITY_DIMENSIONS,
        )
    if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE:
        return PAIRWISE_GENERATION_QUALITY_VERSION, PAIRWISE_GENERATION_QUALITY_DIMENSIONS
    raise ValueError("unknown Pairwise evaluation profile")


_IDENTITY = {
    "origin": [0.0, 0.0, 0.0],
    "x_axis": [1.0, 0.0, 0.0],
    "y_axis": [0.0, 1.0, 0.0],
    "z_axis": [0.0, 0.0, 1.0],
}
_BODY_ROLES = ("body_one", "body_two")


@dataclass(frozen=True)
class PairwiseGenerationReference:
    root: Path
    case_id: str
    source_case_id: str
    difficulty: str
    selection_sha256: str
    public_manifest_sha256: str
    organizer_manifest_sha256: str
    gold_sha256: str
    body_paths: Mapping[str, Path]
    body_sha256: Mapping[str, str]
    gold: Mapping[str, Any]


@dataclass(frozen=True)
class PairwiseGenerationCaseScore:
    schema: str
    task_id: str
    dataset_id: str
    case_id: str
    difficulty: str
    submission_sha256: str | None
    evidence_sha256: str | None
    reference_selection_sha256: str
    reference_public_sha256: str
    reference_organizer_sha256: str
    reference_gold_sha256: str
    reference_joint_candidate_count: int
    distinct_scoring_alternative_count: int
    matched_ground_truth_indices: tuple[int, ...]
    matched_grounding_role: str | None
    failure_code: str | None
    failure_owner: str | None
    quality_score_version: str
    pairwise_asr_pass: bool
    pairwise_aqs: float
    quality_dimensions: Mapping[str, float]
    full_assembly_score: Mapping[str, Any]
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["matched_ground_truth_indices"] = list(self.matched_ground_truth_indices)
        return result


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_sha(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _read(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {label}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return value


def _verify_hash(value: Mapping[str, Any], *, label: str) -> None:
    body = dict(value)
    expected = body.pop("sha256", None)
    if not _valid_sha(expected) or _sha(body) != expected:
        raise ValueError(f"{label} SHA-256 binding is invalid")


def _safe_relative(value: Any, *, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty relative path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or (path.parts and ":" in path.parts[0])
        or path.as_posix() != value
        or "\\" in value
    ):
        raise ValueError(f"{label} must be a canonical contained POSIX path")
    return path


def _contained(root: Path, relative: PurePosixPath) -> Path:
    candidate = root.joinpath(*relative.parts).resolve(strict=True)
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError("pairwise reference path escapes its declared root") from error
    return candidate


def _manifest_entry(manifest: Mapping[str, Any], case_id: str, *, label: str) -> Mapping[str, Any]:
    cases = manifest.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"{label} cases must be an array")
    matches = [row for row in cases if isinstance(row, Mapping) and row.get("case_id") == case_id]
    if len(matches) != 1:
        raise ValueError(f"{label} must contain exactly one entry for {case_id}")
    return matches[0]


def load_pairwise_generation_reference(
    reference_pack: str | Path,
    case_id: str,
    *,
    selection_manifest: str | Path,
) -> PairwiseGenerationReference:
    """Load and independently verify one hidden pairwise generation reference."""

    root = Path(reference_pack).expanduser().resolve(strict=True)
    public_root = root / "public"
    organizer_root = root / "organizer"
    public = _read(public_root / "manifest.json", label="pairwise public manifest")
    organizer = _read(organizer_root / "manifest.json", label="pairwise organizer manifest")
    _verify_hash(public, label="pairwise public manifest")
    _verify_hash(organizer, label="pairwise organizer manifest")
    if public.get("schema") != PUBLIC_SCHEMA or organizer.get("schema") != ORGANIZER_SCHEMA:
        raise ValueError("unsupported pairwise reference schema")
    if organizer.get("public_manifest_sha256") != public["sha256"]:
        raise ValueError("pairwise public and organizer manifests are not bound")

    selection = _read(
        Path(selection_manifest).expanduser().resolve(strict=True),
        label="pairwise generation selection",
    )
    _verify_hash(selection, label="pairwise generation selection")
    if (
        selection.get("schema") != FINAL_SELECTION_SCHEMA
        or selection.get("public_source_pack_manifest_sha256") != public["sha256"]
        or selection.get("organizer_source_pack_manifest_sha256") != organizer["sha256"]
    ):
        raise ValueError("pairwise generation selection/source binding mismatch")
    selection_entry = _manifest_entry(
        {"cases": selection.get("entries")},
        case_id,
        label="pairwise generation selection",
    )
    source_case_id = str(selection_entry.get("source_case_id", ""))
    selected_difficulty = str(selection_entry.get("difficulty", ""))
    if not source_case_id or not selected_difficulty:
        raise ValueError("pairwise generation selection entry is incomplete")

    public_entry = _manifest_entry(public, source_case_id, label="pairwise public manifest")
    organizer_entry = _manifest_entry(
        organizer, source_case_id, label="pairwise organizer manifest"
    )
    task_path = _contained(
        public_root,
        _safe_relative(public_entry.get("task"), label="pairwise task path"),
    )
    task = _read(task_path, label=f"pairwise task {source_case_id}")
    _verify_hash(task, label=f"pairwise task {source_case_id}")
    if task.get("case_id") != source_case_id or public_entry.get("task_sha256") != task["sha256"]:
        raise ValueError("pairwise task identity/hash binding mismatch")
    if task.get("difficulty") != public_entry.get("difficulty"):
        raise ValueError("pairwise task difficulty binding mismatch")
    if selected_difficulty != public_entry.get("difficulty"):
        raise ValueError("pairwise generation selection difficulty binding mismatch")

    bodies = public_entry.get("bodies")
    if not isinstance(bodies, Mapping) or set(bodies) != {"body_one.step", "body_two.step"}:
        raise ValueError("pairwise reference must contain exactly two body bindings")
    body_paths: dict[str, Path] = {}
    body_hashes: dict[str, str] = {}
    for role in _BODY_ROLES:
        filename = f"{role}.step"
        binding = bodies.get(filename)
        if not isinstance(binding, Mapping):
            raise ValueError(f"pairwise {role} binding is invalid")
        path = _contained(
            public_root,
            _safe_relative(binding.get("path"), label=f"pairwise {role} path"),
        )
        actual = _file_sha(path)
        if binding.get("sha256") != actual:
            raise ValueError(f"pairwise {role} STEP hash mismatch")
        body_paths[role] = path
        body_hashes[filename] = actual

    gold_path = _contained(
        organizer_root,
        _safe_relative(organizer_entry.get("gold"), label="pairwise gold path"),
    )
    gold = _read(gold_path, label=f"pairwise gold {source_case_id}")
    _verify_hash(gold, label=f"pairwise gold {source_case_id}")
    if (
        gold.get("schema") != GOLD_SCHEMA
        or gold.get("case_id") != source_case_id
        or organizer_entry.get("gold_sha256") != gold["sha256"]
        or gold.get("task_sha256") != task["sha256"]
        or gold.get("body_sha256") != body_hashes
    ):
        raise ValueError("pairwise gold identity/input binding mismatch")
    joints = gold.get("joints")
    if not isinstance(joints, list) or not joints:
        raise ValueError("pairwise generation reference must contain a joint alternative")
    return PairwiseGenerationReference(
        root=root,
        case_id=case_id,
        source_case_id=source_case_id,
        difficulty=selected_difficulty,
        selection_sha256=str(selection["sha256"]),
        public_manifest_sha256=str(public["sha256"]),
        organizer_manifest_sha256=str(organizer["sha256"]),
        gold_sha256=str(gold["sha256"]),
        body_paths=body_paths,
        body_sha256=body_hashes,
        gold=gold,
    )


def _transform(value: Any, *, label: str) -> dict[str, list[float]]:
    if not isinstance(value, Mapping) or set(value) != {
        "origin",
        "x_axis",
        "y_axis",
        "z_axis",
    }:
        raise ValueError(f"{label} is not a canonical rigid transform")
    result = {}
    for field in ("origin", "x_axis", "y_axis", "z_axis"):
        vector = value[field]
        if not isinstance(vector, list) or len(vector) != 3:
            raise ValueError(f"{label}.{field} must contain three values")
        converted = [float(item) for item in vector]
        if not all(math.isfinite(item) for item in converted):
            raise ValueError(f"{label}.{field} must be finite")
        result[field] = converted
    # Reuse the strict submission transform validator, including orthogonality.
    probe_body = {
        "schema": "mate-cad-full-assembly-assembly-submission-1.1",
        "case_id": "transform-probe",
        "units": {"angle": "radian", "length": "centimeter"},
        "parts": [{"part_id": "a", "geometry_file": "a.step", "geometry_sha256": "0" * 64}],
        "assemblies": [
            {
                "assembly_id": "root",
                "parent_assembly_id": None,
                "local_transform": result,
                "world_transform": result,
            }
        ],
        "occurrences": [
            {
                "occurrence_id": "one",
                "part_id": "a",
                "parent_assembly_id": "root",
                "local_transform": _IDENTITY,
                "world_transform": result,
            },
            {
                "occurrence_id": "two",
                "part_id": "a",
                "parent_assembly_id": "root",
                "local_transform": _IDENTITY,
                "world_transform": result,
            },
        ],
        "joints": [],
        "grounded_occurrence_ids": [],
        "replay_file": "replay.py",
    }
    probe_body["sha256"] = _sha(probe_body)
    validate_full_assembly_submission_payload(probe_body)
    return result


def _truth_connector(side: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(side, Mapping):
        raise ValueError(f"{label} must be an object")
    axis = side.get("axis")
    entities = side.get("accepted_entities")
    if not isinstance(axis, Mapping) or set(axis) != {"origin", "direction"}:
        raise ValueError(f"{label}.axis is invalid")
    if not isinstance(entities, list) or not entities:
        raise ValueError(f"{label}.accepted_entities must be non-empty")
    accepted = []
    for entity in entities:
        if (
            not isinstance(entity, Mapping)
            or set(entity) != {"entity_type", "index"}
            or entity.get("entity_type") not in {"BRepFace", "BRepEdge"}
            or isinstance(entity.get("index"), bool)
            or not isinstance(entity.get("index"), int)
            or int(entity["index"]) < 0
        ):
            raise ValueError(f"{label}.accepted_entities contains an invalid entity")
        accepted.append({"entity_type": str(entity["entity_type"]), "index": int(entity["index"])})
    origin = [float(item) for item in axis["origin"]]
    direction = [float(item) for item in axis["direction"]]
    if (
        len(origin) != 3
        or len(direction) != 3
        or not all(math.isfinite(item) for item in (*origin, *direction))
        or abs(math.sqrt(sum(item * item for item in direction)) - 1.0) > 1e-6
    ):
        raise ValueError(f"{label}.axis must contain a finite origin and unit direction")
    generated_families = [
        {"entity_type": entity_type, "index": None}
        for entity_type in sorted({item["entity_type"] for item in accepted})
    ]
    return {
        "entity_one": generated_families[0],
        # Generated-code backends commonly expose an explicit construction
        # axis rather than a stable B-Rep face/edge number.  Its world-space
        # locus is still checked below, so accepting the abstract axis family
        # does not turn connector localization into a free pass.
        "equivalent_entities": [
            *generated_families,
            {"entity_type": "axis", "index": None},
        ],
        "origin": origin,
        "primary_axis_vector": direction,
    }


def _truth_for_joint(
    reference: PairwiseGenerationReference,
    joint: Mapping[str, Any],
    *,
    grounded_role: str,
) -> dict[str, Any]:
    if grounded_role not in _BODY_ROLES:
        raise ValueError("pairwise grounding role is invalid")
    side_one = joint.get("side_one")
    side_two = joint.get("side_two")
    if not isinstance(side_one, Mapping) or not isinstance(side_two, Mapping):
        raise ValueError("pairwise gold joint sides are invalid")
    transforms = {
        "body_one": _transform(
            side_one.get("assembled_transform"), label="pairwise side_one transform"
        ),
        "body_two": _transform(
            side_two.get("assembled_transform"), label="pairwise side_two transform"
        ),
    }
    kind = joint.get("joint_type")
    if kind not in {
        "fixed",
        "revolute",
        "prismatic",
        "cylindrical",
        "pin_slot",
        "planar",
        "ball",
    }:
        raise ValueError("pairwise gold joint type is unsupported")
    body = {
        "case_id": reference.case_id,
        "parts": [
            {
                "part_id": role,
                "geometry": {"step": {"sha256": reference.body_sha256[f"{role}.step"]}},
            }
            for role in _BODY_ROLES
        ],
        "instances": [
            {
                "instance_id": role,
                "occurrence_id": role,
                "part_id": role,
                "grounded": role == grounded_role,
                "world_transform": transforms[role],
            }
            for role in _BODY_ROLES
        ],
        "hierarchy_edges": [{"parent": "root", "child": role} for role in _BODY_ROLES],
        "joints": [
            {
                "joint_id": "joint",
                "instance_one": "body_one",
                "instance_two": "body_two",
                "motion": {"joint_type": kind},
                "side_one": _truth_connector(side_one, label="pairwise side_one"),
                "side_two": _truth_connector(side_two, label="pairwise side_two"),
            }
        ],
    }
    return {**body, "sha256": _sha(body)}


def pairwise_generation_truth_alternatives(
    reference: PairwiseGenerationReference,
) -> tuple[dict[str, Any], ...]:
    """Collapse duplicate source joints while retaining their original indices."""

    by_signature: dict[bytes, dict[str, Any]] = {}
    joints = reference.gold.get("joints")
    if not isinstance(joints, list):
        raise ValueError("pairwise gold joints must be an array")
    for joint_index, joint in enumerate(joints):
        if not isinstance(joint, Mapping):
            raise ValueError("pairwise gold joint alternative must be an object")
        for grounded_role in _BODY_ROLES:
            truth = _truth_for_joint(reference, joint, grounded_role=grounded_role)
            signature_body = dict(truth)
            signature_body.pop("sha256")
            signature = _canonical(signature_body)
            previous = by_signature.get(signature)
            if previous is None:
                by_signature[signature] = {
                    "alternative_id": "",
                    "ground_truth_indices": [joint_index],
                    "grounded_role": grounded_role,
                    "truth": truth,
                }
            else:
                previous["ground_truth_indices"].append(joint_index)
    result = sorted(
        by_signature.values(),
        key=lambda row: (min(row["ground_truth_indices"]), row["grounded_role"]),
    )
    for index, row in enumerate(result, start=1):
        row["alternative_id"] = f"alternative-{index:06d}"
    return tuple(result)


def _reference_penetration(
    truth: Mapping[str, Any],
    reference_shapes: Mapping[str, Any],
) -> tuple[float, int, Mapping[str, Any]]:
    oracle = build_full_assembly_oracle_program(truth)
    expected_dof = int(oracle["constraint_report"]["degrees_of_freedom"])
    replay = replay_full_assembly_payload_shapes(
        oracle["program"],
        reference_shapes,
        expected_dof=expected_dof,
        trajectory_steps=2,
        evaluate_trajectory=False,
    )
    collision = replay["collision"]
    pairs = collision.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != 1:
        raise ValueError("pairwise reference collision evidence must contain one body pair")
    allowed = float(pairs[0]["normalized_intersection_volume"])
    if not math.isfinite(allowed) or allowed < 0.0:
        raise ValueError("pairwise reference penetration allowance is invalid")
    return allowed, expected_dof, oracle


def _candidate_replay(
    case_dir: Path,
    submission: Mapping[str, Any],
    candidate_shapes: Mapping[str, Any],
    *,
    expected_dof: int,
    allowed_penetration: float,
) -> Mapping[str, Any]:
    occurrence_ids = [str(row["occurrence_id"]) for row in submission["occurrences"]]
    allowed = {frozenset(occurrence_ids): allowed_penetration}
    try:
        return replay_full_assembly_payload_shapes(
            submission,
            candidate_shapes,
            expected_dof=expected_dof,
            trajectory_steps=2,
            evaluate_trajectory=False,
            allowed_penetration_by_pair=allowed,
        )
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        # A malformed semantic constraint is a candidate failure, not an
        # organizer crash. Geometry collision remains independently measured.
        collision = replay_geometry_collision_report(
            case_dir,
            allowed_penetration_by_pair=allowed,
        )["collision"]
        return {
            "schema": "mate-cad-full-assembly-replay-report-1.0",
            "backend": "mate-cad-se3-rank-plus-occt",
            "case_id": submission["case_id"],
            "submission_sha256": submission["sha256"],
            "geometry_load_pass": True,
            "editable_replay_pass": True,
            "constraint_solved": False,
            "maximum_constraint_residual": 1e30,
            "predicted_nominal_dof": -1,
            "expected_dof": expected_dof,
            "dof_match": False,
            "rank_certification": "candidate constraint evaluation failed",
            "collision": collision,
            "trajectory_applicable": False,
            "trajectory_unavailable_reason": "source pairwise GT has no finite motion limits",
            "trajectory_state_count": 0,
            "trajectory_pass": False,
            "trajectory_states": [],
            "topology_stable": True,
            "failure": {"type": type(error).__name__, "message": str(error)[:500]},
        }


def _full_evidence(
    submission: Mapping[str, Any],
    truth: Mapping[str, Any],
    geometry_pairs: Sequence[Mapping[str, Any]],
    replay: Mapping[str, Any],
    oracle: Mapping[str, Any],
    scale_alignment: Mapping[str, Any],
    *,
    evaluation_profile: str,
    reference_diagonal: float,
) -> dict[str, Any]:
    collision = replay["collision"]
    diagonal = float(collision["assembly_diagonal_kernel_units"])
    if not math.isfinite(diagonal) or diagonal <= 0.0:
        raise ValueError("pairwise generated assembly has a degenerate diagonal")
    physical = {
        "organizer_measured": True,
        "unintended_penetration_normalized_volume": float(
            collision["maximum_excess_normalized_volume"]
        ),
        "initial_contact_policy_pass": bool(collision["passed"]),
    }
    if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE:
        solved = replay.get("constraint_solved") is True
        predicted_dof = replay.get("predicted_nominal_dof")
        expected_dof = int(replay["expected_dof"])
        dof_is_int = isinstance(predicted_dof, int) and not isinstance(predicted_dof, bool)
        residual = float(replay.get("maximum_constraint_residual", 1e30))
        physical.update(
            {
                "constraint_solved": solved,
                "constraint_residual_normalized": residual,
                "predicted_nominal_dof": (int(predicted_dof) if dof_is_int else None),
                "expected_dof": expected_dof,
                "dof_match": dof_is_int and predicted_dof == expected_dof,
                "overconstrained": (not solved) or (dof_is_int and predicted_dof < expected_dof),
                "underconstrained": (not dof_is_int) or predicted_dof > expected_dof,
                "rank_certification": replay.get("rank_certification"),
            }
        )
    body = {
        "schema": FULL_ASSEMBLY_EVIDENCE_SCHEMA,
        "geometry_metric_version": GEOMETRY_METRIC_VERSION,
        "case_id": submission["case_id"],
        "evaluation_profile": evaluation_profile,
        "submission_sha256": submission["sha256"],
        "ground_truth_sha256": truth["sha256"],
        "protocol_pass": True,
        "given_parts_input_preservation_pass": None,
        "assembly_diagonal": diagonal / 10.0 * float(scale_alignment["candidate_to_truth"]),
        "reference_assembly_diagonal": reference_diagonal,
        "scale_alignment": dict(scale_alignment),
        "geometry_pairs": [dict(row) for row in geometry_pairs],
        "physical": physical,
        "backend_report": dict(replay),
    }
    if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE:
        body["kinematic"] = {
            "organizer_measured": True,
            "applicable": False,
            "joint_limits_pass": True,
            "motion_range_pass": True,
            "collision_free_trajectory": True,
            "topology_stable": True,
            "loop_closure_error_normalized": 0.0,
            "trajectory_state_count": 0,
            "trajectory_step_count": 2,
            "candidate_trajectory_states": [],
            "truth_program_sha256": oracle["program"]["sha256"],
            "truth_trajectory_states": [],
        }
    return {**body, "sha256": _sha(body)}


def build_pairwise_generation_evidence(
    case_dir: str | Path,
    reference_pack: str | Path,
    case_id: str,
    *,
    selection_manifest: str | Path,
    max_surface_samples: int = 600,
    evaluation_profile: str = FULL_ASSEMBLY_STRUCTURED_PROFILE,
) -> dict[str, Any]:
    """Measure one generated pair against all distinct hidden GT alternatives."""

    if (
        isinstance(max_surface_samples, bool)
        or not isinstance(max_surface_samples, int)
        or max_surface_samples <= 0
    ):
        raise ValueError("max_surface_samples must be a positive integer")
    if evaluation_profile not in FULL_ASSEMBLY_EVALUATION_PROFILES:
        raise ValueError("unknown Pairwise evaluation profile")
    root = Path(case_dir).expanduser().resolve(strict=True)
    validation = validate_pairwise_generated_submission(
        root,
        expected_case_id=case_id,
        evaluation_profile=evaluation_profile,
        # Preserve continuous geometry/pose evidence for an otherwise valid
        # two-part prediction with no joint. Strict Pairwise ASR still fails
        # because its relation checks cannot pass without a joint.
        require_joint=False,
    )
    submission = validate_full_assembly_submission_payload(
        _read(root / "assembly.json", label="pairwise generated assembly"),
        expected_case_id=case_id,
    )
    # Execute and verify the immutable replay hook once before organizer
    # measurements. The unallowed collision result is intentionally discarded.
    replay_geometry_collision_report(root)
    reference = load_pairwise_generation_reference(
        reference_pack,
        case_id,
        selection_manifest=selection_manifest,
    )
    alternatives = pairwise_generation_truth_alternatives(reference)

    predicted_paths = {
        str(part["part_id"]): (root / str(part["geometry_file"])).resolve(strict=True)
        for part in submission["parts"]
    }
    scale_alignment = assembly_scale_alignment(
        predicted_paths,
        submission["occurrences"],
        reference.body_paths,
        alternatives[0]["truth"]["instances"],
        allow_uniform_scale=True,
    )
    candidate_uniform_scale = float(scale_alignment["candidate_to_truth"])
    geometry_pairs = [
        build_full_assembly_geometry_pair_evidence(
            predicted_id,
            predicted_path,
            truth_role,
            reference.body_paths[truth_role],
            max_surface_samples=max_surface_samples,
            candidate_uniform_scale=candidate_uniform_scale,
        )
        for predicted_id, predicted_path in sorted(predicted_paths.items())
        for truth_role in _BODY_ROLES
    ]
    candidate_shapes = {
        str(part["part_id"]): load_step_rshape(predicted_paths[str(part["part_id"])])
        for part in submission["parts"]
    }
    reference_shapes = {role: load_step_rshape(reference.body_paths[role]) for role in _BODY_ROLES}
    measured = []
    replay_cache: dict[tuple[int, float], Mapping[str, Any]] = {}
    for alternative in alternatives:
        truth = alternative["truth"]
        allowed, expected_dof, oracle = _reference_penetration(truth, reference_shapes)
        cache_key = (expected_dof, round(allowed, 15))
        replay_key = (
            cache_key
            if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE
            else (0, round(allowed, 15))
        )
        replay = replay_cache.get(replay_key)
        if replay is None:
            if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE:
                replay = _candidate_replay(
                    root,
                    submission,
                    candidate_shapes,
                    expected_dof=expected_dof,
                    allowed_penetration=allowed,
                )
            else:
                occurrence_ids = [str(row["occurrence_id"]) for row in submission["occurrences"]]
                replay = replay_geometry_collision_report(
                    root,
                    allowed_penetration_by_pair={frozenset(occurrence_ids): allowed},
                )
            replay_cache[replay_key] = replay
        full_evidence = _full_evidence(
            submission,
            truth,
            geometry_pairs,
            replay,
            oracle,
            scale_alignment,
            evaluation_profile=evaluation_profile,
            reference_diagonal=reference_assembly_diagonal(truth["instances"], reference_shapes),
        )
        measured.append(
            {
                "alternative_id": alternative["alternative_id"],
                "ground_truth_indices": alternative["ground_truth_indices"],
                "grounded_role": alternative["grounded_role"],
                "ground_truth_sha256": truth["sha256"],
                "expected_dof": expected_dof,
                "reference_allowed_penetration_normalized_volume": allowed,
                "full_evidence": full_evidence,
            }
        )
    body = {
        "schema": PAIRWISE_GENERATION_EVIDENCE_SCHEMA,
        "geometry_metric_version": GEOMETRY_METRIC_VERSION,
        "task_id": PAIRWISE_TEXT_TASK_ID,
        "dataset_id": PAIRWISE_DATASET_ID,
        "case_id": case_id,
        "difficulty": reference.difficulty,
        "evaluation_profile": evaluation_profile,
        "submission_sha256": validation["submission_sha256"],
        "reference_selection_sha256": reference.selection_sha256,
        "reference_public_sha256": reference.public_manifest_sha256,
        "reference_organizer_sha256": reference.organizer_manifest_sha256,
        "reference_gold_sha256": reference.gold_sha256,
        "reference_joint_candidate_count": len(reference.gold["joints"]),
        "distinct_scoring_alternative_count": len(measured),
        "max_surface_samples": max_surface_samples,
        "alternatives": measured,
    }
    return {**body, "sha256": _sha(body)}


def _score_order(
    score: FullAssemblyCaseScore,
    alternative: Mapping[str, Any],
) -> tuple[Any, ...]:
    indices = alternative["ground_truth_indices"]
    return (
        int(score.profile_asr_pass),
        score.profile_aqs,
        score.geometry_aqs,
        float(score.quality_dimensions["relation"] or 0.0),
        float(score.quality_dimensions["pose"] or 0.0),
        -min(indices),
        int(alternative["grounded_role"] == "body_one"),
    )


def _pairwise_relation_pass(metrics: Mapping[str, Any], *, config: FullAssemblyScoreConfig) -> bool:
    required = {
        "assembly_graph_f1",
        "joint_type_accuracy",
        "connector_entity_accuracy",
        "maximum_axis_angle_degrees",
        "maximum_axis_line_distance_normalized",
    }
    if not required.issubset(metrics):
        raise ValueError("pairwise generation relation metrics are incomplete")
    values = {name: metrics[name] for name in required}
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in values.values()
    ):
        raise ValueError("pairwise generation relation metrics are invalid")
    return all(
        (
            float(values["assembly_graph_f1"]) == 1.0,
            float(values["joint_type_accuracy"]) == 1.0,
            float(values["connector_entity_accuracy"]) == 1.0,
            float(values["maximum_axis_angle_degrees"]) <= config.axis_rotation_degrees,
            float(values["maximum_axis_line_distance_normalized"])
            <= config.axis_line_distance_normalized,
        )
    )


def _pairwise_quality(
    score: FullAssemblyCaseScore,
    *,
    config: FullAssemblyScoreConfig,
) -> tuple[dict[str, float], float, bool]:
    evaluation_profile = score.evaluation_profile
    _version, quality_dimensions = _quality_contract(evaluation_profile)
    dimensions = {name: float(score.quality_dimensions[name]) for name in quality_dimensions}
    quality = _aggregate_aqs(
        list(dimensions.values()),
        floor=config.quality_floor,
    )
    if evaluation_profile == FULL_ASSEMBLY_GEOMETRY_PROFILE:
        passed = all(
            (
                score.protocol_pass,
                score.geometry_inventory_pass,
                score.pose_pass,
                score.collision_pass,
            )
        )
    else:
        relation_pass = _pairwise_relation_pass(score.metrics, config=config)
        passed = all(
            (
                score.protocol_pass,
                score.geometry_inventory_pass,
                relation_pass,
                score.pose_pass,
                score.collision_pass,
                score.physical_pass,
                score.kinematic_pass,
            )
        )
    return dimensions, quality, passed


def score_pairwise_generation_case(
    case_dir: str | Path,
    reference_pack: str | Path,
    organizer_evidence: Mapping[str, Any] | str | Path,
    *,
    selection_manifest: str | Path,
    evaluation_profile: str | None = None,
) -> PairwiseGenerationCaseScore:
    """Recompute private alternatives and score one immutable evidence bundle."""

    root = Path(case_dir).expanduser().resolve(strict=True)
    submission = validate_full_assembly_submission_payload(
        _read(root / "assembly.json", label="pairwise generated assembly")
    )
    evidence = (
        dict(organizer_evidence)
        if isinstance(organizer_evidence, Mapping)
        else _read(Path(organizer_evidence).expanduser().resolve(strict=True), label="evidence")
    )
    _verify_hash(evidence, label="pairwise generation evidence")
    if evidence.get("schema") != PAIRWISE_GENERATION_EVIDENCE_SCHEMA:
        raise ValueError("unsupported pairwise generation evidence schema")
    observed_profile = str(evidence.get("evaluation_profile", FULL_ASSEMBLY_STRUCTURED_PROFILE))
    if evaluation_profile is not None and observed_profile != evaluation_profile:
        raise ValueError("pairwise generation evidence profile binding mismatch")
    if observed_profile not in FULL_ASSEMBLY_EVALUATION_PROFILES:
        raise ValueError("unknown Pairwise evaluation profile")
    case_id = str(submission["case_id"])
    reference = load_pairwise_generation_reference(
        reference_pack,
        case_id,
        selection_manifest=selection_manifest,
    )
    expected_bindings = {
        "task_id": PAIRWISE_TEXT_TASK_ID,
        "dataset_id": PAIRWISE_DATASET_ID,
        "case_id": case_id,
        "difficulty": reference.difficulty,
        "submission_sha256": submission["sha256"],
        "reference_selection_sha256": reference.selection_sha256,
        "reference_public_sha256": reference.public_manifest_sha256,
        "reference_organizer_sha256": reference.organizer_manifest_sha256,
        "reference_gold_sha256": reference.gold_sha256,
        "reference_joint_candidate_count": len(reference.gold["joints"]),
    }
    if any(evidence.get(field) != value for field, value in expected_bindings.items()):
        raise ValueError("pairwise generation evidence binding mismatch")
    alternatives = pairwise_generation_truth_alternatives(reference)
    rows = evidence.get("alternatives")
    if (
        not isinstance(rows, list)
        or evidence.get("distinct_scoring_alternative_count") != len(rows)
        or len(rows) != len(alternatives)
    ):
        raise ValueError("pairwise generation evidence alternative coverage mismatch")
    scored: list[tuple[FullAssemblyCaseScore, Mapping[str, Any]]] = []
    legacy_part_volumes = None
    legacy_reference_shapes = None
    for row, alternative in zip(rows, alternatives, strict=True):
        if not isinstance(row, Mapping):
            raise ValueError("pairwise generation evidence alternative must be an object")
        expected = {
            "alternative_id": alternative["alternative_id"],
            "ground_truth_indices": alternative["ground_truth_indices"],
            "grounded_role": alternative["grounded_role"],
            "ground_truth_sha256": alternative["truth"]["sha256"],
        }
        if any(row.get(field) != value for field, value in expected.items()):
            raise ValueError("pairwise generation evidence alternative binding mismatch")
        full_evidence = row.get("full_evidence")
        if not isinstance(full_evidence, Mapping):
            raise ValueError("pairwise generation full evidence must be an object")
        legacy_reference_diagonal = None
        if "reference_assembly_diagonal" not in full_evidence:
            if legacy_reference_shapes is None:
                legacy_reference_shapes = {
                    part_id: load_step_rshape(path)
                    for part_id, path in reference.body_paths.items()
                }
            legacy_reference_diagonal = reference_assembly_diagonal(
                alternative["truth"]["instances"], legacy_reference_shapes
            )
        if (
            "part_material_volumes" not in full_evidence.get("scale_alignment", {})
            and legacy_part_volumes is None
        ):
            legacy_part_volumes = {
                "predicted": measure_part_material_volumes(
                    {
                        str(part["part_id"]): root / str(part["geometry_file"])
                        for part in submission["parts"]
                    }
                ),
                "truth": measure_part_material_volumes(reference.body_paths),
            }
        score = score_full_assembly_case(
            submission,
            alternative["truth"],
            full_evidence,
            track="full-assembly",
            evaluation_profile=observed_profile,
            _legacy_part_volumes=legacy_part_volumes,
            _legacy_reference_diagonal=legacy_reference_diagonal,
        )
        scored.append((score, alternative))
    if not scored:
        raise ValueError("pairwise generation evidence contains no scoring alternative")
    best, matched = max(scored, key=lambda item: _score_order(item[0], item[1]))
    score_config = FullAssemblyScoreConfig()
    pairwise_dimensions, pairwise_aqs, pairwise_pass = _pairwise_quality(
        best,
        config=score_config,
    )
    quality_version, _quality_dimensions = _quality_contract(observed_profile)
    body = {
        "schema": PAIRWISE_GENERATION_SCORE_SCHEMA,
        "task_id": PAIRWISE_TEXT_TASK_ID,
        "dataset_id": PAIRWISE_DATASET_ID,
        "case_id": case_id,
        "difficulty": reference.difficulty,
        "submission_sha256": submission["sha256"],
        "evidence_sha256": evidence["sha256"],
        "reference_selection_sha256": reference.selection_sha256,
        "reference_public_sha256": reference.public_manifest_sha256,
        "reference_organizer_sha256": reference.organizer_manifest_sha256,
        "reference_gold_sha256": reference.gold_sha256,
        "reference_joint_candidate_count": len(reference.gold["joints"]),
        "distinct_scoring_alternative_count": len(alternatives),
        "matched_ground_truth_indices": tuple(matched["ground_truth_indices"]),
        "matched_grounding_role": matched["grounded_role"],
        "failure_code": None,
        "failure_owner": None,
        "quality_score_version": quality_version,
        "pairwise_asr_pass": pairwise_pass,
        "pairwise_aqs": pairwise_aqs,
        "quality_dimensions": pairwise_dimensions,
        "full_assembly_score": best.to_dict(),
    }
    return PairwiseGenerationCaseScore(**body, sha256=_sha(body))


def failed_pairwise_generation_case_score(
    reference_pack: str | Path,
    case_id: str,
    *,
    selection_manifest: str | Path,
    attempt_receipt_sha256: str,
    failure_code: str,
    failure_owner: str,
    evaluation_profile: str = FULL_ASSEMBLY_STRUCTURED_PROFILE,
) -> PairwiseGenerationCaseScore:
    """Create an all-zero score for a receipted adapter/candidate failure."""

    reference = load_pairwise_generation_reference(
        reference_pack,
        case_id,
        selection_manifest=selection_manifest,
    )
    failed = failed_full_assembly_case_score(
        case_id=case_id,
        track="full-assembly",
        evaluation_profile=evaluation_profile,
        ground_truth_sha256=reference.gold_sha256,
        attempt_receipt_sha256=attempt_receipt_sha256,
        failure_code=failure_code,
        failure_owner=failure_owner,
    )
    quality_version, quality_dimensions = _quality_contract(evaluation_profile)
    body = {
        "schema": PAIRWISE_GENERATION_SCORE_SCHEMA,
        "task_id": PAIRWISE_TEXT_TASK_ID,
        "dataset_id": PAIRWISE_DATASET_ID,
        "case_id": case_id,
        "difficulty": reference.difficulty,
        "submission_sha256": None,
        "evidence_sha256": None,
        "reference_selection_sha256": reference.selection_sha256,
        "reference_public_sha256": reference.public_manifest_sha256,
        "reference_organizer_sha256": reference.organizer_manifest_sha256,
        "reference_gold_sha256": reference.gold_sha256,
        "reference_joint_candidate_count": len(reference.gold["joints"]),
        "distinct_scoring_alternative_count": 0,
        "matched_ground_truth_indices": (),
        "matched_grounding_role": None,
        "failure_code": failure_code,
        "failure_owner": failure_owner,
        "quality_score_version": quality_version,
        "pairwise_asr_pass": False,
        "pairwise_aqs": 0.0,
        "quality_dimensions": {name: 0.0 for name in quality_dimensions},
        "full_assembly_score": failed.to_dict(),
    }
    return PairwiseGenerationCaseScore(**body, sha256=_sha(body))


def _confidence_interval(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ValueError("pairwise confidence interval requires at least one value")
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("pairwise aggregate quality values must be in [0, 1]")
    mean = sum(values) / len(values)
    if len(values) == 1:
        return {"confidence": 0.95, "lower": mean, "upper": mean}
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    margin = 1.96 * math.sqrt(variance / len(values))
    return {
        "confidence": 0.95,
        "lower": max(0.0, mean - margin),
        "upper": min(1.0, mean + margin),
    }


def load_pairwise_generation_case_score(
    score: Mapping[str, Any] | str | Path,
) -> PairwiseGenerationCaseScore:
    """Load and structurally validate one hash-bound pairwise case score."""

    payload = (
        dict(score)
        if isinstance(score, Mapping)
        else _read(Path(score).expanduser().resolve(strict=True), label="pairwise score")
    )
    expected_fields = {
        "schema",
        "task_id",
        "dataset_id",
        "case_id",
        "difficulty",
        "submission_sha256",
        "evidence_sha256",
        "reference_selection_sha256",
        "reference_public_sha256",
        "reference_organizer_sha256",
        "reference_gold_sha256",
        "reference_joint_candidate_count",
        "distinct_scoring_alternative_count",
        "matched_ground_truth_indices",
        "matched_grounding_role",
        "failure_code",
        "failure_owner",
        "quality_score_version",
        "pairwise_asr_pass",
        "pairwise_aqs",
        "quality_dimensions",
        "full_assembly_score",
        "sha256",
    }
    if set(payload) != expected_fields:
        raise ValueError("pairwise generation score fields are invalid")
    _verify_hash(payload, label="pairwise generation score")
    joint_count = payload.get("reference_joint_candidate_count")
    alternative_count = payload.get("distinct_scoring_alternative_count")
    if (
        payload.get("schema") != PAIRWISE_GENERATION_SCORE_SCHEMA
        or payload.get("task_id") != PAIRWISE_TEXT_TASK_ID
        or payload.get("dataset_id") != PAIRWISE_DATASET_ID
        or payload.get("difficulty") not in {"easy", "medium", "hard"}
        or not isinstance(payload.get("case_id"), str)
        or not payload["case_id"]
        or isinstance(joint_count, bool)
        or not isinstance(joint_count, int)
        or joint_count <= 0
        or isinstance(alternative_count, bool)
        or not isinstance(alternative_count, int)
        or alternative_count < 0
    ):
        raise ValueError("pairwise generation score identity/count fields are invalid")
    indices = payload.get("matched_ground_truth_indices")
    if (
        not isinstance(indices, (list, tuple))
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in indices)
        or list(indices) != sorted(set(indices))
        or any(item >= joint_count for item in indices)
    ):
        raise ValueError("pairwise matched ground-truth indices are invalid")
    full = payload.get("full_assembly_score")
    if not isinstance(full, Mapping) or full.get("schema") != FULL_ASSEMBLY_SCORE_SCHEMA:
        raise ValueError("pairwise nested Full-Assembly score is invalid")
    _verify_hash(full, label="pairwise nested Full-Assembly score")
    for field in (
        "reference_selection_sha256",
        "reference_public_sha256",
        "reference_organizer_sha256",
        "reference_gold_sha256",
    ):
        if not _valid_sha(payload.get(field)):
            raise ValueError(f"pairwise generation score {field} is invalid")
    full_dimensions = full.get("quality_dimensions")
    full_metrics = full.get("metrics")
    evaluation_profile = str(full.get("evaluation_profile"))
    quality_version, quality_dimension_names = _quality_contract(evaluation_profile)
    if (
        full.get("case_id") != payload.get("case_id")
        or full.get("track") != "full-assembly"
        or not isinstance(full_dimensions, Mapping)
        or not set(quality_dimension_names).issubset(full_dimensions)
        or not isinstance(full_metrics, Mapping)
    ):
        raise ValueError("pairwise nested Full-Assembly score binding is invalid")
    dimensions = payload.get("quality_dimensions")
    if (
        payload.get("quality_score_version") != quality_version
        or not isinstance(dimensions, Mapping)
        or set(dimensions) != set(quality_dimension_names)
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
            for value in dimensions.values()
        )
        or isinstance(payload.get("pairwise_aqs"), bool)
        or not isinstance(payload.get("pairwise_aqs"), (int, float))
        or not 0.0 <= float(payload["pairwise_aqs"]) <= 1.0
        or not isinstance(payload.get("pairwise_asr_pass"), bool)
    ):
        raise ValueError("pairwise generation quality fields are invalid")
    failed = payload.get("failure_code") is not None
    if failed:
        if (
            not isinstance(payload.get("failure_code"), str)
            or not payload["failure_code"]
            or payload.get("failure_owner")
            not in {"candidate", "adapter", "candidate-or-adapter", "infrastructure"}
            or payload.get("submission_sha256") is not None
            or payload.get("evidence_sha256") is not None
            or payload.get("matched_grounding_role") is not None
            or indices
            or alternative_count != 0
            or full.get("profile_aqs") != 0.0
            or full.get("profile_asr_pass") is not False
            or payload.get("pairwise_aqs") != 0.0
            or payload.get("pairwise_asr_pass") is not False
            or any(float(value) != 0.0 for value in dimensions.values())
            or full.get("failure_code") != payload.get("failure_code")
            or full.get("failure_owner") != payload.get("failure_owner")
            or not _valid_sha(full.get("attempt_receipt_sha256"))
            or full.get("submission_sha256") is not None
            or full.get("ground_truth_sha256") != payload.get("reference_gold_sha256")
            or full.get("profile_aqs") != 0.0
            or any(
                full.get(field) is not False
                for field in (
                    "protocol_pass",
                    "geometry_inventory_pass",
                    "hierarchy_pass",
                    "collision_pass",
                    "relation_pass",
                    "pose_pass",
                    "physical_pass",
                    "kinematic_pass",
                )
            )
        ):
            raise ValueError("failed pairwise generation score is inconsistent")
        converted = dict(payload)
        converted["matched_ground_truth_indices"] = tuple(indices)
        return PairwiseGenerationCaseScore(**converted)
    if payload.get("failure_owner") is not None or full.get("failure_code") is not None:
        raise ValueError("successful pairwise generation score contains failure metadata")
    expected_dimensions = {name: float(full_dimensions[name]) for name in quality_dimension_names}
    config = FullAssemblyScoreConfig()
    expected_quality = _aggregate_aqs(
        list(expected_dimensions.values()),
        floor=config.quality_floor,
    )
    if evaluation_profile == FULL_ASSEMBLY_GEOMETRY_PROFILE:
        expected_pass = all(
            (
                bool(full["protocol_pass"]),
                bool(full["geometry_inventory_pass"]),
                bool(full["pose_pass"]),
                bool(full["collision_pass"]),
            )
        )
    else:
        expected_relation_pass = _pairwise_relation_pass(full_metrics, config=config)
        expected_pass = all(
            (
                bool(full["protocol_pass"]),
                bool(full["geometry_inventory_pass"]),
                expected_relation_pass,
                bool(full["pose_pass"]),
                bool(full["collision_pass"]),
                bool(full["physical_pass"]),
                bool(full["kinematic_pass"]),
            )
        )
    if (
        dict(dimensions) != expected_dimensions
        or float(payload["pairwise_aqs"]) != expected_quality
        or payload["pairwise_asr_pass"] is not expected_pass
    ):
        raise ValueError("pairwise generation quality differs from its nested metrics")
    if (
        not _valid_sha(payload.get("submission_sha256"))
        or not _valid_sha(payload.get("evidence_sha256"))
        or payload.get("matched_grounding_role") not in _BODY_ROLES
        or not indices
        or alternative_count <= 0
        or full.get("submission_sha256") != payload.get("submission_sha256")
    ):
        raise ValueError("successful pairwise generation score is inconsistent")
    converted = dict(payload)
    converted["matched_ground_truth_indices"] = tuple(indices)
    return PairwiseGenerationCaseScore(**converted)


def aggregate_pairwise_generation_scores(
    scores: Sequence[PairwiseGenerationCaseScore],
) -> dict[str, Any]:
    """Aggregate all pairwise cases without pooling them with another task."""

    if not scores:
        raise ValueError("at least one pairwise generation score is required")
    scores = tuple(load_pairwise_generation_case_score(score.to_dict()) for score in scores)
    case_ids = [score.case_id for score in scores]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("pairwise generation aggregate contains duplicate case ids")
    public_hashes = {score.reference_public_sha256 for score in scores}
    organizer_hashes = {score.reference_organizer_sha256 for score in scores}
    selection_hashes = {score.reference_selection_sha256 for score in scores}
    if len(public_hashes) != 1 or len(organizer_hashes) != 1 or len(selection_hashes) != 1:
        raise ValueError("pairwise generation aggregate mixes reference releases")
    difficulties = ("easy", "medium", "hard")
    if any(score.difficulty not in difficulties for score in scores):
        raise ValueError("pairwise generation aggregate contains an unknown difficulty")
    for score in scores:
        body = score.to_dict()
        embedded = body.pop("sha256")
        if score.schema != PAIRWISE_GENERATION_SCORE_SCHEMA or embedded != _sha(body):
            raise ValueError("pairwise generation aggregate contains an invalid case score")
        if score.task_id != PAIRWISE_TEXT_TASK_ID or score.dataset_id != PAIRWISE_DATASET_ID:
            raise ValueError("pairwise generation aggregate contains another task")
    full_scores = [score.full_assembly_score for score in scores]
    profiles = {str(row["evaluation_profile"]) for row in full_scores}
    if len(profiles) != 1:
        raise ValueError("pairwise generation aggregate mixes evaluation profiles")
    evaluation_profile = next(iter(profiles))
    quality_version, dimensions = _quality_contract(evaluation_profile)
    pass_fields = (
        (
            "protocol_pass",
            "geometry_inventory_pass",
            "collision_pass",
            "pose_pass",
        )
        if evaluation_profile == FULL_ASSEMBLY_GEOMETRY_PROFILE
        else (
            "protocol_pass",
            "geometry_inventory_pass",
            "collision_pass",
            "pose_pass",
            "physical_pass",
        )
    )
    rates = {
        field: sum(bool(row[field]) for row in full_scores) / len(full_scores)
        for field in pass_fields
    }
    rates["valid_brep_case_pass"] = sum(
        isinstance(row.get("metrics"), Mapping)
        and row["metrics"].get("all_predicted_parts_valid_brep") is True
        for row in full_scores
    ) / len(full_scores)
    if evaluation_profile == FULL_ASSEMBLY_STRUCTURED_PROFILE:
        config = FullAssemblyScoreConfig()
        rates["pairwise_relation_pass"] = sum(
            score.failure_code is None and _pairwise_relation_pass(row["metrics"], config=config)
            for score, row in zip(scores, full_scores, strict=True)
        ) / len(scores)
    rates["pairwise_asr_pass"] = sum(score.pairwise_asr_pass for score in scores) / len(scores)
    executed_scores = [score for score in scores if score.failure_code is None]
    successful_scores = [
        score
        for score in executed_scores
        if assembly_generation_succeeded(score.full_assembly_score)
    ]
    successful_full_scores = [score.full_assembly_score for score in successful_scores]
    rates["execution_success"] = len(executed_scores) / len(scores)
    rates["suc"] = len(successful_scores) / len(scores)
    values = [score.pairwise_aqs for score in successful_scores]
    dimension_means = {
        dimension: (
            sum(float(score.quality_dimensions[dimension]) for score in successful_scores)
            / len(successful_scores)
            if successful_scores
            else None
        )
        for dimension in dimensions
    }
    difficulty_summary = {}
    nonempty_means = []
    for difficulty in difficulties:
        band = [score.pairwise_aqs for score in successful_scores if score.difficulty == difficulty]
        mean = sum(band) / len(band) if band else None
        difficulty_summary[difficulty] = {
            "case_count": sum(score.difficulty == difficulty for score in scores),
            "successful_case_count": len(band),
            "mean_profile_aqs": mean,
        }
        if mean is not None:
            nonempty_means.append(mean)
    distance_metric_names = (
        "part_chamfer_distance_normalized",
        "part_hd95_distance_normalized",
        "part_hausdorff_distance_normalized",
    )
    measured_geometry_rows = [
        row["metrics"]
        for row in successful_full_scores
        if isinstance(row.get("metrics"), Mapping)
        and row["metrics"].get("all_predicted_parts_valid_brep") is True
        and all(
            isinstance(row["metrics"].get(name), (int, float))
            and not isinstance(row["metrics"].get(name), bool)
            and math.isfinite(float(row["metrics"][name]))
            and float(row["metrics"][name]) < 1e29
            for name in distance_metric_names
        )
    ]
    standard_geometry = {
        "mean_part_aware_iou": sum(
            float(row.get("metrics", {}).get("part_aware_iou", 0.0))
            for row in successful_full_scores
        )
        / len(successful_full_scores)
        if successful_full_scores
        else None,
        "mean_occurrence_coverage": sum(
            float(row.get("metrics", {}).get("occurrence_coverage", 0.0))
            for row in successful_full_scores
        )
        / len(successful_full_scores)
        if successful_full_scores
        else None,
        "distance_measured_case_count": len(measured_geometry_rows),
        **{
            f"mean_{name}": (
                sum(float(row[name]) for row in measured_geometry_rows)
                / len(measured_geometry_rows)
                if measured_geometry_rows
                else None
            )
            for name in distance_metric_names
        },
    }
    body = {
        "schema": PAIRWISE_GENERATION_AGGREGATE_SCHEMA,
        "task_id": PAIRWISE_TEXT_TASK_ID,
        "dataset_id": PAIRWISE_DATASET_ID,
        "evaluation_profile": evaluation_profile,
        "reference_selection_sha256": next(iter(selection_hashes)),
        "reference_public_sha256": next(iter(public_hashes)),
        "reference_organizer_sha256": next(iter(organizer_hashes)),
        "case_count": len(scores),
        "successful_case_count": len(successful_scores),
        "failed_case_count": sum(score.failure_code is not None for score in scores),
        "rates": rates,
        "quality": {
            "version": quality_version,
            "mean_pairwise_aqs": sum(values) / len(values) if values else None,
            "pairwise_aqs_confidence_interval": (_confidence_interval(values) if values else None),
            "dimension_means": dimension_means,
            "standard_geometry": standard_geometry,
            "difficulty": difficulty_summary,
            "difficulty_macro_pairwise_aqs": (
                sum(nonempty_means) / len(nonempty_means) if nonempty_means else None
            ),
        },
        "case_score_sha256": [
            score.sha256 for score in sorted(scores, key=lambda item: item.case_id)
        ],
    }
    return {**body, "sha256": _sha(body)}


def validate_pairwise_generation_score(
    score: Mapping[str, Any] | str | Path,
    *,
    case_dir: str | Path,
    reference_pack: str | Path,
    organizer_evidence: Mapping[str, Any] | str | Path,
    selection_manifest: str | Path,
) -> dict[str, Any]:
    """Require byte-equivalent deterministic recomputation of one case score."""

    observed = (
        dict(score)
        if isinstance(score, Mapping)
        else _read(Path(score).expanduser().resolve(strict=True), label="pairwise score")
    )
    expected = score_pairwise_generation_case(
        case_dir,
        reference_pack,
        organizer_evidence,
        selection_manifest=selection_manifest,
    ).to_dict()
    if observed != expected:
        raise ValueError("pairwise generation score differs from deterministic recomputation")
    return observed


__all__ = [
    "PAIRWISE_GENERATION_AGGREGATE_SCHEMA",
    "PAIRWISE_GENERATION_EVIDENCE_SCHEMA",
    "PAIRWISE_GENERATION_GEOMETRY_QUALITY_DIMENSIONS",
    "PAIRWISE_GENERATION_GEOMETRY_QUALITY_VERSION",
    "PAIRWISE_GENERATION_QUALITY_DIMENSIONS",
    "PAIRWISE_GENERATION_QUALITY_VERSION",
    "PAIRWISE_GENERATION_SCORE_SCHEMA",
    "PairwiseGenerationCaseScore",
    "PairwiseGenerationReference",
    "aggregate_pairwise_generation_scores",
    "build_pairwise_generation_evidence",
    "failed_pairwise_generation_case_score",
    "load_pairwise_generation_reference",
    "load_pairwise_generation_case_score",
    "pairwise_generation_truth_alternatives",
    "score_pairwise_generation_case",
    "validate_pairwise_generation_score",
]
