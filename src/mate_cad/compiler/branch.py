"""Compile one-input branched power-flow graphs into executable tasks."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import simplecadapi as scad

from ..contracts import (
    CollisionPolicy,
    DriveSpec,
    FunctionalContract,
    NumericRange,
    ParameterSpec,
    PolynomialAssertion,
    ProductTerm,
    RequiredComponent,
    ValueRef,
)
from ..families.common import part_with_axis
from ..protocol import Candidate
from .serial import CompiledMutation

BranchKind = Literal["gear", "belt", "rack_pinion"]
_BRANCH_KINDS: tuple[BranchKind, ...] = ("belt", "gear", "rack_pinion")
_PITCH_RADIUS_FACTOR = 6.0


@dataclass(frozen=True)
class BranchSpec:
    branch_id: str
    kind: BranchKind
    ratio_parameter: str
    default_ratio: float = 1.6
    ratio_range: NumericRange = NumericRange(1.2, 2.4)

    def __post_init__(self) -> None:
        if self.kind not in _BRANCH_KINDS:
            raise ValueError(f"unsupported branch kind: {self.kind}")
        for field_name in ("branch_id", "ratio_parameter"):
            value = str(getattr(self, field_name)).strip()
            if not value or any(character.isspace() for character in value):
                raise ValueError(f"{field_name} must be a non-empty identifier")
            object.__setattr__(self, field_name, value)
        default_ratio = float(self.default_ratio)
        if not self.ratio_range.contains(default_ratio):
            raise ValueError("default_ratio must lie inside ratio_range")
        object.__setattr__(self, "default_ratio", default_ratio)


@dataclass(frozen=True)
class BranchedMechanismSpec:
    case_id: str
    branches: tuple[BranchSpec, ...]
    layout_scale_default: float = 1.0
    layout_scale_range: NumericRange = NumericRange(0.8, 1.25)

    def __post_init__(self) -> None:
        case_id = str(self.case_id).strip()
        if not case_id or any(character.isspace() for character in case_id):
            raise ValueError("case_id must be a non-empty identifier")
        branches = tuple(self.branches)
        if len(branches) < 2:
            raise ValueError("a branched mechanism requires at least two output branches")
        branch_ids = [branch.branch_id for branch in branches]
        ratio_names = [branch.ratio_parameter for branch in branches]
        if len(branch_ids) != len(set(branch_ids)):
            raise ValueError("branch ids must be unique")
        if len(ratio_names) != len(set(ratio_names)):
            raise ValueError("branch ratio parameters must be unique")
        if not self.layout_scale_range.contains(self.layout_scale_default):
            raise ValueError("layout_scale_default must lie inside layout_scale_range")
        object.__setattr__(self, "case_id", case_id)
        object.__setattr__(self, "branches", branches)

    @property
    def branch_kinds(self) -> tuple[BranchKind, ...]:
        return tuple(branch.kind for branch in self.branches)


@dataclass(frozen=True)
class CompiledBranchedMechanism:
    spec: BranchedMechanismSpec
    contract: FunctionalContract
    candidate: Candidate


class CompiledBranchedCandidate:
    def __init__(
        self,
        spec: BranchedMechanismSpec,
        *,
        drive_scale: float = 1.0,
        frozen_ratio_parameters: frozenset[str] = frozenset(),
        branch_ratio_scales: Mapping[int, float] | None = None,
        freeze_layout_scale: bool = False,
    ) -> None:
        self.spec = spec
        self.drive_scale = float(drive_scale)
        self.frozen_ratio_parameters = frozenset(frozen_ratio_parameters)
        self.branch_ratio_scales = dict(branch_ratio_scales or {})
        self.freeze_layout_scale = bool(freeze_layout_scale)
        if not math.isfinite(self.drive_scale):
            raise ValueError("drive_scale must be finite")
        valid_names = {branch.ratio_parameter for branch in spec.branches}
        if not self.frozen_ratio_parameters <= valid_names:
            raise ValueError("frozen_ratio_parameters contains an unknown parameter")
        for branch_index, ratio_scale in self.branch_ratio_scales.items():
            if branch_index < 1 or branch_index > len(spec.branches):
                raise ValueError("branch_ratio_scales contains an unknown branch")
            if not math.isfinite(float(ratio_scale)) or float(ratio_scale) <= 0.0:
                raise ValueError("branch ratio scales must be finite and positive")

    def build(
        self,
        parameters: Mapping[str, float],
        drives: Mapping[str, float],
    ) -> scad.Assembly:
        scale = (
            self.spec.layout_scale_default
            if self.freeze_layout_scale
            else float(parameters["layout_scale"])
        )
        input_angle = self.drive_scale * float(drives["input_angle"])
        driver_radius = 8.0 * scale
        realized: list[tuple[BranchSpec, float, float, float, float]] = []
        branch_count = len(self.spec.branches)
        for branch_index, branch in enumerate(self.spec.branches, start=1):
            ratio = (
                branch.default_ratio
                if branch.ratio_parameter in self.frozen_ratio_parameters
                else float(parameters[branch.ratio_parameter])
            )
            output_radius = (
                _PITCH_RADIUS_FACTOR * scale * ratio
                if branch.kind == "rack_pinion"
                else driver_radius * ratio
            )
            clearance = 20.0 * scale if branch.kind == "belt" else 8.0 * scale
            center_distance = driver_radius + output_radius + clearance
            direction = 2.0 * math.pi * (branch_index - 1) / branch_count
            x_value = center_distance * math.cos(direction)
            y_value = center_distance * math.sin(direction)
            realized.append((branch, ratio, output_radius, x_value, y_value))

        maximum_extent = max(
            math.hypot(x_value, y_value) + radius for _, _, radius, x_value, y_value in realized
        )
        base_size = 2.0 * (maximum_extent + 15.0 * scale)
        base = scad.make_part_rpart(
            "base_part",
            scad.make_box_rsolid(
                base_size,
                base_size,
                4.0 * scale,
                bottom_face_center=(0.0, 0.0, -4.0 * scale),
            ),
        )
        base = scad.add_connector_rpart(
            base,
            scad.make_placement_connector_rconnector(
                "driver_axis",
                scad.identity_placement_rplacement(),
            ),
        )
        for branch, _, _, x_value, y_value in realized:
            base = scad.add_connector_rpart(
                base,
                scad.make_placement_connector_rconnector(
                    f"{branch.branch_id}_axis",
                    scad.make_placement_rplacement(origin=(x_value, y_value, 0.0)),
                ),
            )

        assembly = scad.make_assembly_rassembly(self.spec.case_id)
        assembly = scad.add_component_rassembly(
            assembly,
            base,
            "base",
            scad.identity_placement_rplacement(),
        )
        driver = part_with_axis(
            "driver_part",
            scad.make_cylinder_rsolid(driver_radius, 6.0 * scale),
        )
        assembly = scad.add_component_rassembly(
            assembly,
            driver,
            "driver",
            scad.identity_placement_rplacement(),
        )
        for branch, _, radius, _, _ in realized:
            if branch.kind == "rack_pinion":
                part = part_with_axis(
                    f"{branch.branch_id}_part",
                    scad.make_box_rsolid(6.0 * scale, 6.0 * scale, 70.0 * scale),
                )
            else:
                part = part_with_axis(
                    f"{branch.branch_id}_part",
                    scad.make_cylinder_rsolid(radius, 6.0 * scale),
                )
            assembly = scad.add_component_rassembly(
                assembly,
                part,
                branch.branch_id,
                scad.identity_placement_rplacement(),
            )
        assembly = scad.ground_component_rassembly(assembly, "base")
        assembly = scad.add_revolute_constraint_rassembly(
            assembly,
            "driver_joint",
            scad.make_connector_ref_rconnectorref("base", "driver_axis"),
            scad.make_connector_ref_rconnectorref("driver", "axis"),
            drive_angle_degrees=input_angle,
            angle_limit=scad.make_scalar_limit_rscalarlimit(-180.0, 180.0),
        )
        for branch_index, (branch, _, radius, _, _) in enumerate(realized, start=1):
            kinematic_ratio_scale = float(self.branch_ratio_scales.get(branch_index, 1.0))
            output_ref = scad.make_connector_ref_rconnectorref(branch.branch_id, "axis")
            if branch.kind == "rack_pinion":
                assembly = scad.add_prismatic_constraint_rassembly(
                    assembly,
                    f"{branch.branch_id}_support",
                    scad.make_connector_ref_rconnectorref("base", f"{branch.branch_id}_axis"),
                    output_ref,
                    distance_limit=scad.make_scalar_limit_rscalarlimit(
                        -80.0 * scale,
                        80.0 * scale,
                    ),
                )
            else:
                assembly = scad.add_revolute_constraint_rassembly(
                    assembly,
                    f"{branch.branch_id}_support",
                    scad.make_connector_ref_rconnectorref("base", f"{branch.branch_id}_axis"),
                    output_ref,
                    angle_limit=scad.make_scalar_limit_rscalarlimit(-180.0, 180.0),
                )
            driver_ref = scad.make_connector_ref_rconnectorref("driver", "axis")
            if branch.kind == "gear":
                assembly = scad.add_gear_constraint_rassembly(
                    assembly,
                    f"{branch.branch_id}_coupling",
                    driver_ref,
                    output_ref,
                    pitch_radius_a=driver_radius,
                    pitch_radius_b=radius * kinematic_ratio_scale,
                    phase_offset=0.0,
                )
            elif branch.kind == "belt":
                assembly = scad.add_belt_constraint_rassembly(
                    assembly,
                    f"{branch.branch_id}_coupling",
                    driver_ref,
                    output_ref,
                    pulley_radius_a=driver_radius,
                    pulley_radius_b=radius * kinematic_ratio_scale,
                    phase_offset=0.0,
                )
            else:
                assembly = scad.add_rack_pinion_constraint_rassembly(
                    assembly,
                    f"{branch.branch_id}_coupling",
                    output_ref,
                    driver_ref,
                    pitch_radius=radius * kinematic_ratio_scale,
                    phase_offset=0.0,
                )
        return scad.solve_assembly_constraints_rassembly(assembly, strict=True)


def _compile_contract(spec: BranchedMechanismSpec) -> FunctionalContract:
    parameters = [
        ParameterSpec(
            "layout_scale",
            spec.layout_scale_default,
            spec.layout_scale_range,
            "ratio",
        )
    ]
    required_components = [
        RequiredComponent("base", "grounded support"),
        RequiredComponent("driver", "shared rotary input"),
    ]
    assertions: list[PolynomialAssertion] = []
    branch_count = len(spec.branches)
    for branch_index, branch in enumerate(spec.branches, start=1):
        parameters.append(
            ParameterSpec(
                branch.ratio_parameter,
                branch.default_ratio,
                branch.ratio_range,
                "ratio",
            )
        )
        if branch.kind == "rack_pinion":
            required_components.append(
                RequiredComponent(branch.branch_id, "independent linear output branch")
            )
            assertions.append(
                PolynomialAssertion(
                    f"{branch.branch_id}_motion",
                    (
                        ProductTerm(
                            (ValueRef.observable(branch.branch_id, "origin_z"),),
                            1.0,
                        ),
                        ProductTerm(
                            (
                                ValueRef.drive("input_angle"),
                                ValueRef.parameter("layout_scale"),
                                ValueRef.parameter(branch.ratio_parameter),
                            ),
                            _PITCH_RADIUS_FACTOR * math.pi / 180.0,
                        ),
                    ),
                    tolerance=1e-6,
                    description="compiled independent rotary-to-linear branch law",
                )
            )
        else:
            required_components.append(
                RequiredComponent(branch.branch_id, "independent rotary output branch")
            )
            sign = -1.0 if branch.kind == "gear" else 1.0
            assertions.append(
                PolynomialAssertion(
                    f"{branch.branch_id}_motion",
                    (
                        ProductTerm(
                            (
                                ValueRef.observable(branch.branch_id, "rotation_z_degrees"),
                                ValueRef.parameter(branch.ratio_parameter),
                            ),
                            1.0,
                        ),
                        ProductTerm((ValueRef.drive("input_angle"),), -sign),
                    ),
                    tolerance=1e-6,
                    description="compiled independent rotary branch law",
                )
            )
        direction = 2.0 * math.pi * (branch_index - 1) / branch_count
        radius_factor = _PITCH_RADIUS_FACTOR if branch.kind == "rack_pinion" else 8.0
        clearance = 20.0 if branch.kind == "belt" else 8.0
        for axis, direction_factor in (
            ("x", math.cos(direction)),
            ("y", math.sin(direction)),
        ):
            assertions.append(
                PolynomialAssertion(
                    f"{branch.branch_id}_layout_{axis}",
                    (
                        ProductTerm(
                            (ValueRef.observable(branch.branch_id, f"origin_{axis}"),),
                            1.0,
                        ),
                        ProductTerm(
                            (ValueRef.parameter("layout_scale"),),
                            -(8.0 + clearance) * direction_factor,
                        ),
                        ProductTerm(
                            (
                                ValueRef.parameter("layout_scale"),
                                ValueRef.parameter(branch.ratio_parameter),
                            ),
                            -radius_factor * direction_factor,
                        ),
                    ),
                    tolerance=1e-6,
                    description=("branch centerline preserves radial pitch layout and scale"),
                )
            )
    kinds = {"revolute", *(branch.kind for branch in spec.branches)}
    if any(branch.kind == "rack_pinion" for branch in spec.branches):
        kinds.add("prismatic")
    return FunctionalContract(
        case_id=spec.case_id,
        description=(
            "Generate one shared rotary input with independently parameterized "
            f"{', '.join(spec.branch_kinds)} output branches. Preserve every branch "
            "law under hidden drive, ratio, and layout changes."
        ),
        parameters=tuple(parameters),
        drives=(DriveSpec("input_angle", 0.0, NumericRange(-45.0, 45.0), "degree"),),
        required_components=tuple(required_components),
        required_constraint_kinds=tuple(sorted(kinds)),
        assertions=tuple(assertions),
        collision=CollisionPolicy(
            required=True,
            excluded_pairs=tuple(
                ("base", component.component_id)
                for component in required_components
                if component.component_id != "base"
            ),
        ),
        metadata={
            "track": "functional-synthesis",
            "generator": "branched-mechanism-grammar-v1",
            "topology": "branch",
            "branch_kinds": list(spec.branch_kinds),
            "branch_count": len(spec.branches),
            "motion_domain_changes": sum(branch.kind == "rack_pinion" for branch in spec.branches),
            "sign_reversals": sum(branch.kind == "gear" for branch in spec.branches),
        },
    )


def compile_branched_mechanism(spec: BranchedMechanismSpec) -> CompiledBranchedMechanism:
    return CompiledBranchedMechanism(
        spec=spec,
        contract=_compile_contract(spec),
        candidate=CompiledBranchedCandidate(spec),
    )


def enumerate_branched_mutations(spec: BranchedMechanismSpec) -> tuple[CompiledMutation, ...]:
    mutations = [
        CompiledMutation(
            "reversed_drive",
            "wrong_direction",
            None,
            CompiledBranchedCandidate(spec, drive_scale=-1.0),
        ),
        CompiledMutation(
            "half_rate_drive",
            "wrong_global_ratio",
            None,
            CompiledBranchedCandidate(spec, drive_scale=0.5),
        ),
    ]
    for branch_index, branch in enumerate(spec.branches, start=1):
        mutations.extend(
            (
                CompiledMutation(
                    f"branch_{branch_index}_frozen_ratio",
                    "ignored_parameter",
                    branch_index,
                    CompiledBranchedCandidate(
                        spec,
                        frozen_ratio_parameters=frozenset({branch.ratio_parameter}),
                    ),
                ),
                CompiledMutation(
                    f"branch_{branch_index}_ratio_perturbed",
                    "wrong_local_ratio",
                    branch_index,
                    CompiledBranchedCandidate(
                        spec,
                        branch_ratio_scales={branch_index: 1.25},
                    ),
                ),
            )
        )
    mutations.append(
        CompiledMutation(
            "frozen_layout_scale",
            "ignored_parameter",
            None,
            CompiledBranchedCandidate(spec, freeze_layout_scale=True),
        )
    )
    return tuple(mutations)


def enumerate_branched_specs(
    branch_counts: tuple[int, ...] = (2, 3),
) -> tuple[BranchedMechanismSpec, ...]:
    specs: list[BranchedMechanismSpec] = []
    for branch_count in branch_counts:
        if branch_count < 2:
            raise ValueError("branch counts must be at least two")
        for kinds in itertools.combinations_with_replacement(_BRANCH_KINDS, branch_count):
            case_id = f"compiled_split_{branch_count}_" + "_".join(kinds)
            branches = tuple(
                BranchSpec(
                    branch_id=f"output_{index}",
                    kind=kind,
                    ratio_parameter=f"ratio_{index}",
                    default_ratio=1.5 + 0.1 * (index % 3),
                )
                for index, kind in enumerate(kinds, start=1)
            )
            specs.append(BranchedMechanismSpec(case_id, branches))
    return tuple(specs)
