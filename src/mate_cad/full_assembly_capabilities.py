"""Organizer-owned capability policies for Full-Assembly code adapters."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FULL_ASSEMBLY_BACKEND_CAPABILITY_SCHEMA = "mate-cad-full-assembly-backend-capabilities-1.0"
FULL_ASSEMBLY_CAPABILITY_STATES = frozenset({"certified", "unsupported", "uncertified"})
FULL_ASSEMBLY_CAPABILITY_FIELDS = (
    "code_execution",
    "part_brep_export",
    "occurrence_hierarchy_export",
    "joint_semantics_export",
    "drive_limit_export",
    "canonical_trajectory_replay",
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


def _identifier(value: Any, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or any(
            not (character.isascii() and (character.isalnum() or character in "-_."))
            for character in value
        )
    ):
        raise ValueError(f"{name} must be a portable identifier")
    return value


def validate_full_assembly_backend_capabilities(
    payload: Mapping[str, Any],
    *,
    expected_backend_id: str | None = None,
) -> dict[str, Any]:
    """Validate a policy supplied by the organizer, never by candidate code."""

    if not isinstance(payload, Mapping):
        raise ValueError("Full-Assembly backend capability policy must be an object")
    expected_fields = {
        "schema",
        "backend_id",
        "adapter_version",
        "authority",
        "capabilities",
        "supported_joint_types",
        "supported_drive_joint_types",
        "notes",
        "sha256",
    }
    if set(payload) != expected_fields:
        raise ValueError("Full-Assembly backend capability policy has missing or unknown fields")
    if payload.get("schema") != FULL_ASSEMBLY_BACKEND_CAPABILITY_SCHEMA:
        raise ValueError("unsupported Full-Assembly backend capability schema")
    backend_id = _identifier(payload.get("backend_id"), name="backend_id")
    adapter_version = _identifier(payload.get("adapter_version"), name="adapter_version")
    if expected_backend_id is not None and backend_id != expected_backend_id:
        raise ValueError("Full-Assembly backend capability policy backend binding mismatch")
    if payload.get("authority") != "organizer-certified":
        raise ValueError("Full-Assembly backend capability policy is not organizer-certified")
    capabilities = payload.get("capabilities")
    if not isinstance(capabilities, Mapping) or set(capabilities) != set(
        FULL_ASSEMBLY_CAPABILITY_FIELDS
    ):
        raise ValueError("Full-Assembly backend capability vector is incomplete or unordered")
    if any(value not in FULL_ASSEMBLY_CAPABILITY_STATES for value in capabilities.values()):
        raise ValueError("Full-Assembly backend capability vector contains an unknown state")
    normalized_lists: dict[str, list[str]] = {}
    for field in ("supported_joint_types", "supported_drive_joint_types"):
        values = payload.get(field)
        if (
            not isinstance(values, list)
            or any(not isinstance(value, str) or not value for value in values)
            or values != sorted(set(values))
        ):
            raise ValueError(f"Full-Assembly backend capability {field} must be sorted and unique")
        normalized_lists[field] = values
    if not set(normalized_lists["supported_drive_joint_types"]) <= set(
        normalized_lists["supported_joint_types"]
    ):
        raise ValueError("Full-Assembly drive joint types must be a subset of supported joints")
    notes = payload.get("notes")
    if not isinstance(notes, list) or not all(isinstance(note, str) for note in notes):
        raise ValueError("Full-Assembly backend capability notes must be a string array")
    unhashed = dict(payload)
    observed_sha = unhashed.pop("sha256", None)
    if not isinstance(observed_sha, str) or observed_sha != _sha(unhashed):
        raise ValueError("Full-Assembly backend capability policy SHA-256 mismatch")
    return {
        **dict(payload),
        "backend_id": backend_id,
        "adapter_version": adapter_version,
        "capabilities": {field: capabilities[field] for field in FULL_ASSEMBLY_CAPABILITY_FIELDS},
    }


def load_full_assembly_backend_capabilities(
    path: str | Path,
    *,
    expected_backend_id: str | None = None,
) -> dict[str, Any]:
    source = Path(path).expanduser().resolve(strict=True)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("cannot read Full-Assembly backend capability policy") from error
    return validate_full_assembly_backend_capabilities(
        payload,
        expected_backend_id=expected_backend_id,
    )


def simplecadapi_full_assembly_capabilities() -> dict[str, Any]:
    """Bundled organizer policy for the reference exporter."""

    body = {
        "schema": FULL_ASSEMBLY_BACKEND_CAPABILITY_SCHEMA,
        "backend_id": "simplecadapi",
        "adapter_version": "1.0.0",
        "authority": "organizer-certified",
        "capabilities": {
            "code_execution": "certified",
            "part_brep_export": "certified",
            "occurrence_hierarchy_export": "certified",
            "joint_semantics_export": "certified",
            "drive_limit_export": "certified",
            "canonical_trajectory_replay": "certified",
        },
        "supported_joint_types": ["fixed", "prismatic", "revolute"],
        "supported_drive_joint_types": ["prismatic", "revolute"],
        "notes": [
            "Certified against official SimpleCADAPI 2.0.4b1 commit "
            "a126f1c28e434890e1df9a4f98815e414d7317c7.",
            "Gear, belt, and rack-pinion couplings remain Functional-Synthesis semantics.",
            "Unsupported native constructs are rejected instead of approximated.",
        ],
    }
    return validate_full_assembly_backend_capabilities(
        {**body, "sha256": _sha(body)},
        expected_backend_id="simplecadapi",
    )


def step_artifact_full_assembly_capabilities() -> dict[str, Any]:
    """Bundled organizer policy for direct assembly STEP ingestion."""

    body = {
        "schema": FULL_ASSEMBLY_BACKEND_CAPABILITY_SCHEMA,
        "backend_id": "step",
        "adapter_version": "1.0.0",
        "authority": "organizer-certified",
        "capabilities": {
            "code_execution": "unsupported",
            "part_brep_export": "certified",
            "occurrence_hierarchy_export": "certified",
            "joint_semantics_export": "unsupported",
            "drive_limit_export": "unsupported",
            "canonical_trajectory_replay": "unsupported",
        },
        "supported_joint_types": [],
        "supported_drive_joint_types": [],
        "notes": [
            "Accepts one .step or .stp assembly artifact under Geometry Assembly only.",
            "OCCT XDE product structure, repeated definitions, placements, and material "
            "solids are normalized deterministically; absent structure becomes one flat root.",
            "Joint, mate, grounding, constraint, motion, and functional semantics are never "
            "inferred from static geometry.",
        ],
    }
    return validate_full_assembly_backend_capabilities(
        {**body, "sha256": _sha(body)},
        expected_backend_id="step",
    )


def freecad_full_assembly_capabilities() -> dict[str, Any]:
    """Bundled organizer policy for the FreeCAD 1.0 reverse exporter."""

    body = {
        "schema": FULL_ASSEMBLY_BACKEND_CAPABILITY_SCHEMA,
        "backend_id": "freecad",
        "adapter_version": "1.0.0",
        "authority": "organizer-certified",
        "capabilities": {
            "code_execution": "certified",
            "part_brep_export": "certified",
            "occurrence_hierarchy_export": "certified",
            "joint_semantics_export": "certified",
            "drive_limit_export": "certified",
            "canonical_trajectory_replay": "certified",
        },
        "supported_joint_types": [
            "ball",
            "cylindrical",
            "fixed",
            "prismatic",
            "revolute",
        ],
        "supported_drive_joint_types": ["cylindrical", "prismatic", "revolute"],
        "notes": [
            "Certified for native FreeCAD 1.0 Assembly objects, links, grounding, and Joints.",
            "Linked subassembly instances and non-kinematic Joint types are rejected explicitly.",
        ],
    }
    return validate_full_assembly_backend_capabilities(
        {**body, "sha256": _sha(body)},
        expected_backend_id="freecad",
    )


def cadquery_full_assembly_capabilities() -> dict[str, Any]:
    """Bundled organizer policy for native CadQuery plus explicit joint metadata."""

    body = {
        "schema": FULL_ASSEMBLY_BACKEND_CAPABILITY_SCHEMA,
        "backend_id": "cadquery",
        "adapter_version": "1.1.0",
        "authority": "organizer-certified",
        "capabilities": {
            "code_execution": "certified",
            "part_brep_export": "certified",
            "occurrence_hierarchy_export": "certified",
            "joint_semantics_export": "certified",
            "drive_limit_export": "certified",
            "canonical_trajectory_replay": "certified",
        },
        "supported_joint_types": ["fixed", "prismatic", "revolute"],
        "supported_drive_joint_types": ["prismatic", "revolute"],
        "notes": [
            "CadQuery 2.8.0 geometry, hierarchy, occurrences, and placements are read natively.",
            "Structured evaluation requires the explicit organizer-owned "
            "mate-cad-cadquery-semantics-1.0 root-metadata record; native solver "
            "constraints are never guessed into mechanical joints.",
            "The protocol supports fixed, revolute, and prismatic joints, world-frame "
            "connectors, and finite revolute/prismatic coordinate limits.",
            "Canonical replay is certified; CadQuery still has no official motion-capable "
            "native assembly file.",
        ],
    }
    return validate_full_assembly_backend_capabilities(
        {**body, "sha256": _sha(body)},
        expected_backend_id="cadquery",
    )


def resolve_full_assembly_backend_capabilities(
    backend_id: str,
    capability_policy: str | Path | Mapping[str, Any] | None,
) -> dict[str, Any]:
    if capability_policy is None:
        bundled = {
            "step": step_artifact_full_assembly_capabilities,
            "simplecadapi": simplecadapi_full_assembly_capabilities,
            "freecad": freecad_full_assembly_capabilities,
            "cadquery": cadquery_full_assembly_capabilities,
        }
        factory = bundled.get(backend_id)
        if factory is None:
            raise ValueError(
                "unbundled Full-Assembly backends require an organizer capability policy"
            )
        return factory()
    if isinstance(capability_policy, Mapping):
        return validate_full_assembly_backend_capabilities(
            capability_policy,
            expected_backend_id=backend_id,
        )
    return load_full_assembly_backend_capabilities(
        capability_policy,
        expected_backend_id=backend_id,
    )


def reference_backend_incompatibilities(
    assembly: Mapping[str, Any],
    policy: Mapping[str, Any],
    *,
    alternatives: bool = False,
    trajectory_required: bool = False,
) -> tuple[str, ...]:
    """Check reference requirements without executing CAD or preserving authoring trees.

    A generated assembly may flatten the reference hierarchy. Native runtime and
    mate-pattern restrictions still have to be checked on the submitted program.
    Pairwise records are alternatives: one expressible complete relation suffices.
    """
    joints = assembly.get("joints")
    if not isinstance(joints, list) or not joints:
        raise ValueError("published assembly has no Joint records")
    supported = set(policy["supported_joint_types"])
    capabilities = policy["capabilities"]
    joint_reasons: list[set[str]] = []
    for joint in joints:
        motion = joint.get("motion")
        motion = motion if isinstance(motion, Mapping) else {}
        kind = joint.get("joint_type") or joint.get("type") or motion.get("joint_type")
        if not isinstance(kind, str) or not kind:
            raise ValueError("published Joint type is missing")
        kind = kind.casefold()
        reasons: set[str] = set()
        if capabilities["joint_semantics_export"] != "certified" or kind not in supported:
            reasons.add("joint-type")
        # Rest positions and disabled default values are not motion limits.
        has_limits = bool(motion.get("coordinate_limits")) or any(
            isinstance(value, Mapping)
            and (
                value.get("is_minimum_value_enabled") is True
                or value.get("is_maximum_value_enabled") is True
            )
            for key, value in motion.items()
            if key.endswith("_limits")
        )
        if kind != "fixed" and has_limits and capabilities["drive_limit_export"] != "certified":
            reasons.add("motion-limits")
        if trajectory_required and kind != "fixed":
            if (
                capabilities["canonical_trajectory_replay"] != "certified"
                or kind not in policy["supported_drive_joint_types"]
            ):
                reasons.add("trajectory-replay")
        joint_reasons.append(reasons)
    if alternatives and any(not reasons for reasons in joint_reasons):
        return ()
    return tuple(sorted(set().union(*joint_reasons)))


def require_backend_joint_compatibility(
    data_root: str | Path,
    dataset_id: str,
    case_ids: Sequence[str],
    policy: Mapping[str, Any],
    evaluation_profile: str,
) -> None:
    """Reject unsupported structured case sets before counting model attempts.

    This checks reference Joint types, enabled limits, and required trajectories;
    none of that reference information is added to participant inputs.
    Geometry scoring does not require Joint support.
    General profile capability failures retain the existing execution policy.
    """
    if evaluation_profile != "structured-full-assembly":
        return
    if policy["capabilities"]["joint_semantics_export"] != "certified":
        return
    if dataset_id not in {"complete-assemblies", "pairwise-assemblies"}:
        raise ValueError("unknown assembly dataset for backend compatibility")
    dataset = (Path(data_root) / dataset_id).resolve(strict=True)
    manifest = json.loads((dataset / "dataset.json").read_text(encoding="utf-8"))
    indexed = {row["case_id"]: row for row in manifest["cases"]}
    incompatible = []
    for case_id in case_ids:
        case_dir = (dataset / indexed[case_id]["path"]).resolve(strict=True)
        if not case_dir.is_relative_to(dataset):
            raise ValueError("case path escapes its dataset")
        case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
        reference = (case_dir / case["references"]["assembly_ground_truth"]).resolve(strict=True)
        if not reference.is_relative_to(case_dir):
            raise ValueError("assembly reference escapes its case")
        assembly = json.loads(reference.read_text(encoding="utf-8"))
        trajectory_required = False
        evaluation_path = case["references"].get("evaluation_reference")
        if dataset_id == "complete-assemblies" and evaluation_path:
            evaluation_file = (case_dir / evaluation_path).resolve(strict=True)
            if not evaluation_file.is_relative_to(case_dir):
                raise ValueError("evaluation reference escapes its case")
            evaluation = json.loads(evaluation_file.read_text(encoding="utf-8"))
            trajectory_required = evaluation.get("trajectory_eligible") is True
        reasons = reference_backend_incompatibilities(
            assembly,
            policy,
            alternatives=dataset_id == "pairwise-assemblies",
            trajectory_required=trajectory_required,
        )
        if reasons:
            incompatible.append(f"{case_id} ({', '.join(reasons)})")
    if incompatible:
        raise ValueError(
            f"unsupported-backend-case: {policy['backend_id']} cannot represent the "
            f"reference Joint requirements for {len(incompatible)} selected cases: "
            + ", ".join(incompatible)
            + ". This is a backend coverage limitation, not a model failure. "
            "Use geometry-assembly or predeclare a compatible --case-id subset."
        )


def summarize_backend_joint_type_coverage(data_root: str | Path) -> dict[str, Any]:
    """Report a deterministic upper bound on structured case compatibility.

    Complete cases require every reference Joint type to be representable.
    Pairwise Joint records are valid alternatives, so one supported alternative
    is sufficient.  This is deliberately only a Joint-type check: native CAD
    restrictions such as nested-assembly support can reduce actual coverage.
    """

    root = Path(data_root).expanduser().resolve(strict=True)
    policies = [
        simplecadapi_full_assembly_capabilities(),
        freecad_full_assembly_capabilities(),
        cadquery_full_assembly_capabilities(),
        step_artifact_full_assembly_capabilities(),
    ]
    dataset_cases: dict[str, list[set[str]]] = {}
    for dataset_id in ("complete-assemblies", "pairwise-assemblies"):
        case_root = root / dataset_id / "cases"
        if not case_root.is_dir() or case_root.is_symlink():
            raise ValueError(f"published dataset case directory is missing: {dataset_id}")
        cases: list[set[str]] = []
        for case_dir in sorted(case_root.iterdir(), key=lambda path: path.name):
            if not case_dir.is_dir() or case_dir.is_symlink():
                continue
            try:
                assembly = json.loads((case_dir / "assembly.json").read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"cannot read published assembly ground truth: {case_dir.name}"
                ) from error
            joints = assembly.get("joints") if isinstance(assembly, Mapping) else None
            if not isinstance(joints, list) or not joints:
                raise ValueError(f"published assembly has no Joint records: {case_dir.name}")
            joint_types: set[str] = set()
            for joint in joints:
                if not isinstance(joint, Mapping):
                    raise ValueError(f"published Joint record is invalid: {case_dir.name}")
                motion = joint.get("motion")
                joint_type = joint.get("joint_type") or joint.get("type")
                if joint_type is None and isinstance(motion, Mapping):
                    joint_type = motion.get("joint_type")
                if not isinstance(joint_type, str) or not joint_type:
                    raise ValueError(f"published Joint type is missing: {case_dir.name}")
                joint_types.add(joint_type.casefold())
            cases.append(joint_types)
        dataset_cases[dataset_id] = cases

    rows: list[dict[str, Any]] = []
    for policy in policies:
        supported = set(policy["supported_joint_types"])
        datasets: dict[str, Any] = {}
        for dataset_id, cases in dataset_cases.items():
            if dataset_id == "complete-assemblies":
                compatible = sum(bool(types) and types <= supported for types in cases)
                rule = "all-reference-joint-types-supported"
            else:
                compatible = sum(bool(types & supported) for types in cases)
                rule = "at-least-one-reference-alternative-supported"
            datasets[dataset_id] = {
                "case_count": len(cases),
                "joint_type_compatible_case_count": compatible,
                "joint_type_incompatible_case_count": len(cases) - compatible,
                "rule": rule,
            }
        rows.append(
            {
                "backend_id": policy["backend_id"],
                "supported_joint_types": policy["supported_joint_types"],
                "datasets": datasets,
            }
        )
    benchmark_path = root / "benchmark.json"
    return {
        "schema": "mate-cad-backend-joint-type-coverage-1.0",
        "benchmark_sha256": hashlib.sha256(benchmark_path.read_bytes()).hexdigest(),
        "scope": (
            "Joint-type compatibility upper bound only; native hierarchy, mate-pattern, "
            "limit, and runtime restrictions may reduce executable coverage"
        ),
        "cross_backend_comparison": (
            "Do not compare raw structured scores across different backends unless the "
            "evaluated case set and required capabilities are identical and predeclared"
        ),
        "backends": rows,
    }


__all__ = [
    "FULL_ASSEMBLY_BACKEND_CAPABILITY_SCHEMA",
    "FULL_ASSEMBLY_CAPABILITY_FIELDS",
    "FULL_ASSEMBLY_CAPABILITY_STATES",
    "cadquery_full_assembly_capabilities",
    "freecad_full_assembly_capabilities",
    "load_full_assembly_backend_capabilities",
    "reference_backend_incompatibilities",
    "require_backend_joint_compatibility",
    "resolve_full_assembly_backend_capabilities",
    "simplecadapi_full_assembly_capabilities",
    "step_artifact_full_assembly_capabilities",
    "summarize_backend_joint_type_coverage",
    "validate_full_assembly_backend_capabilities",
]
